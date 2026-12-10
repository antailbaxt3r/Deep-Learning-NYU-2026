
import argparse
import csv
import hashlib
import json
import math
import os
import random
import re

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"  # pinned base-model commit
MAX_NEW_TOKENS = 128
PARAM_CAP = 1_000_000
INVALID_ANSWER = -999999  # convention from sample_submission.csv
LORA = dict(r=14, lora_alpha=28, target_modules=["q_proj", "v_proj"], lora_dropout=0.0, bias="none",
            task_type="CAUSAL_LM")
LORA_PARAMS = 946_176  # 24 layers * 14 * ((896 + 896) + (896 + 128))

# Fixed prompt: identical for every question; the worked example is not a dataset row.
PROMPT = ("Evaluate the expression. Do multiplication before addition or subtraction. To multiply two "
          "2-digit numbers, multiply by the tens and by the ones separately, then add. Show each step on "
          "its own line and end with a line FINAL: followed by the integer. Example:\n"
          "47 * 36 - 25\n47 * 30 = 1410\n47 * 6 = 282\n1410 + 282 = 1692\n1692 - 25 = 1667\nFINAL: 1667"
          "\n\nExpression:\n{expr}")

# Fixed parser: the last line of the form `FINAL: <integer>`; anything else is invalid.
FINAL_RE = re.compile(r"^[ \t]*FINAL:[ \t]*(-?\d+)[ \t]*$", re.M)


def parse_final(text):
    m = FINAL_RE.findall(text)
    return int(m[-1]) if m else None


# ---------------------------------------------------------------- data
def read_csv(path, header, n):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        assert next(reader) == header, f"{path}: header must be {header}"
        rows = [dict(zip(header, r)) for r in reader]
    assert len(rows) == n and len({r["id"] for r in rows}) == n, f"{path}: expected {n} unique ids"
    for r in rows:
        if "answer" in r:
            r["answer"] = int(r["answer"])
    return rows


def family(expr):
    return re.sub(r"\d+", "N", expr)


def labeled(data, split):
    """split: fit (training rows), dev (30 per difficulty x family, held out of train), or validation."""
    if split == "validation":
        return read_csv(f"{data}/validation.csv", ["id", "expression", "difficulty", "answer"], 300)
    train = read_csv(f"{data}/train.csv", ["id", "expression", "difficulty", "answer"], 1800)
    rng, groups = random.Random(1234), {}
    for r in sorted(train, key=lambda r: r["id"]):
        groups.setdefault((r["difficulty"], family(r["expression"])), []).append(r)
    dev, fit = [], []
    for g in groups.values():
        rng.shuffle(g)
        dev += g[:30]
        fit += g[30:]
    return sorted({"dev": dev, "fit": fit}[split], key=lambda r: r["id"])


_PROD2 = re.compile(r"\b(\d{2}) \* (\d{2})\b")


def split_product(expr):
    """(a, b) digit strings if expr multiplies two 2-digit numbers (only the N * N - N family), else None."""
    m = _PROD2.search(expr)
    return m.groups() if m else None


def uses_split(expr, text):
    """Text-only: the completion writes P4's lines `a * B0 = n` and `a * b = n` (ones line optional if b = 0)."""
    a, b = split_product(expr)
    need = [rf"{a} \* {b[0]}0 = -?\d+"] + ([rf"{a} \* {b[1]} = -?\d+"] if b[1] != "0" else [])
    return all(re.search(rf"^{p}$", text, re.M) for p in need)


def make_reward(wrong_penalty):
    """Correct = 1; correct 2-digit x 2-digit product without the P4 split = 0.5; wrong or missing = -penalty."""
    def reward_split(completions, answer, expression, **_):
        out = []
        for c, a, e in zip(completions, answer, expression):
            text = c[0]["content"]
            if parse_final(text) != a:
                out.append(-wrong_penalty)
            else:
                out.append(0.5 if split_product(e) and not uses_split(e, text) else 1.0)
        return out
    return reward_split


# ---------------------------------------------------------------- model
def compute_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    tok.padding_side = "left"
    assert tok.eos_token == "<|im_end|>", tok.eos_token
    return tok


def load_base():
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, torch_dtype=compute_dtype())
    # Drop Qwen's sampling defaults (top_k/top_p/repetition penalty): every decoding setting is set explicitly.
    gc = model.generation_config
    model.generation_config = GenerationConfig(bos_token_id=gc.bos_token_id, eos_token_id=gc.eos_token_id,
                                               pad_token_id=gc.pad_token_id)
    for p in model.parameters():
        p.requires_grad_(False)  # base weights are never trained or modified
    return model.to("cuda" if torch.cuda.is_available() else "cpu")


def lora_params(model, trainable):
    return sum(p.numel() for n, p in model.named_parameters() if "lora_" in n and (p.requires_grad or not trainable))


def policy(init=None):
    """Fresh LoRA on the frozen base, or continue training a saved adapter (never merged)."""
    base = load_base()
    model = PeftModel.from_pretrained(base, init, is_trainable=True) if init else get_peft_model(base, LoraConfig(**LORA))
    assert all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)
    n = lora_params(model, trainable=True)
    assert n == LORA_PARAMS <= PARAM_CAP, n
    print(f"trainable LoRA params: {n:,}")
    return model


def load_adapter(adapter):
    model = PeftModel.from_pretrained(load_base(), adapter).eval()
    n = lora_params(model, trainable=False)
    assert 0 < n <= PARAM_CAP, n
    return model, n


def render(tok, expr):
    return tok.apply_chat_template([{"role": "user", "content": PROMPT.format(expr=expr)}], tokenize=False,
                                   add_generation_prompt=True)


@torch.inference_mode()
def generate(model, tok, exprs, batch_size=64, n=1, temperature=None):
    """Greedy (one completion per row) unless temperature is given. Returns n completions per row, in order."""
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    kw = (dict(do_sample=True, top_k=0, temperature=temperature, num_return_sequences=n) if temperature
          else dict(do_sample=False, num_beams=1))
    out = []
    for i in range(0, len(exprs), batch_size):
        enc = tok([render(tok, e) for e in exprs[i:i + batch_size]], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        seqs = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, **kw)
        for row in seqs[:, enc["input_ids"].shape[1]:].tolist():  # completion only, never the prompt
            stop = next((j for j, t in enumerate(row) if t in eos), None)
            out.append(tok.decode(row if stop is None else row[:stop], skip_special_tokens=True))
    return out


# ---------------------------------------------------------------- stages
def grpo(rows, out, init, seed, G, prompts_per_step, grad_accum, temperature, wrong_penalty, passes,
         stop_half_passes=None):
    """TRL GRPO (bnpo loss, KL beta 0.01 to the frozen base, which TRL gets by disabling the adapter)."""
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    set_seed(seed)
    tok, model = load_tokenizer(), policy(init)
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": PROMPT.format(expr=r["expression"])}],
                             "answer": r["answer"], "expression": r["expression"]} for r in rows])
    full = math.ceil(passes * len(rows) / prompts_per_step)
    steps = min(full, stop_half_passes * math.ceil(0.5 * len(rows) / prompts_per_step)) if stop_half_passes else full
    cfg = GRPOConfig(
        output_dir=out, seed=seed, report_to="none", logging_steps=1, save_strategy="no",
        bf16=compute_dtype() == torch.bfloat16, fp16=compute_dtype() == torch.float16,
        # one optimizer step = prompts_per_step * G completions, backpropagated in grad_accum chunks
        per_device_train_batch_size=prompts_per_step * G // grad_accum, gradient_accumulation_steps=grad_accum,
        num_generations=G, max_completion_length=MAX_NEW_TOKENS, temperature=temperature, top_p=1.0, top_k=0,
        learning_rate=1e-5, lr_scheduler_type="constant_with_warmup", warmup_steps=math.ceil(0.05 * full),
        max_grad_norm=1.0, beta=0.01, epsilon=0.2, num_iterations=1, scale_rewards=True, loss_type="bnpo",
        max_steps=steps)
    trainer = GRPOTrainer(model=model, reward_funcs=[make_reward(wrong_penalty)], args=cfg, train_dataset=ds,
                          processing_class=tok)
    trainer.train()
    trainer.save_model(out)  # adapter only
    with open(f"{out}/log_history.json", "w") as f:  # rewards / KL per step, for the report plots
        json.dump(trainer.state.log_history, f, indent=1)
    print(f"{out}: {len(rows)} rows, {steps} steps")


def stage1(a):
    fit = labeled(a.data, "fit")
    rows = fit + [r for r in fit if split_product(r["expression"])] * 2  # 2-digit x 2-digit family x3
    grpo(rows, f"{a.workdir}/stage1", None, seed=0, G=4, prompts_per_step=8, grad_accum=4, temperature=0.5,
         wrong_penalty=0, passes=2)


def mine(a):
    tok, (model, _) = load_tokenizer(), load_adapter(f"{a.workdir}/stage1")
    torch.manual_seed(0)
    fit, keep = labeled(a.data, "fit"), []
    for hard, n, bs in ((True, 16, 16), (False, 4, 64)):
        part = [r for r in fit if bool(split_product(r["expression"])) == hard]
        gens = generate(model, tok, [r["expression"] for r in part], bs, n=n, temperature=0.7)
        keep += [r["id"] for i, r in enumerate(part)
                 if sum(parse_final(g) == r["answer"] for g in gens[i * n:(i + 1) * n]) < n]
    os.makedirs(f"{a.workdir}/mine", exist_ok=True)
    with open(f"{a.workdir}/mine/ids.txt", "w") as f:
        f.write("\n".join(keep) + "\n")
    print(f"mined {len(keep)} of {len(fit)} fit rows")


def stage2(a):
    keep = set(open(f"{a.workdir}/mine/ids.txt").read().split())
    rows = [r for r in labeled(a.data, "fit") if r["id"] in keep]
    grpo(rows, f"{a.workdir}/stage2", f"{a.workdir}/stage1", seed=1, G=16, prompts_per_step=4, grad_accum=8,
         temperature=0.7, wrong_penalty=1, passes=4, stop_half_passes=4)


def evaluate(a):
    rows = labeled(a.data, a.split)
    tok, (model, _) = load_tokenizer(), load_adapter(a.adapter or f"{a.workdir}/stage2")
    ok = sum(parse_final(c) == r["answer"] for r, c in zip(rows, generate(model, tok, [r["expression"] for r in rows])))
    print(f"{a.split}: {ok}/{len(rows)} correct")


def predict(a):
    adapter = a.adapter or f"{a.workdir}/stage2"
    rows = read_csv(f"{a.data}/test.csv", ["id", "expression", "difficulty"], 600)  # no answers in test
    tok, (model, n_lora) = load_tokenizer(), load_adapter(adapter)
    completions = generate(model, tok, [r["expression"] for r in rows])  # only the expression enters the prompt
    answers = [parse_final(c) for c in completions]
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        w.writerows([r["id"], INVALID_ANSWER if p is None else p] for r, p in zip(rows, answers, strict=True))
    if a.raw:
        with open(a.raw, "w") as f:
            f.writelines(json.dumps({"id": r["id"], "expression": r["expression"], "completion": c, "parsed": p})
                         + "\n" for r, c, p in zip(rows, completions, answers))
    sha = hashlib.sha256(open(f"{adapter}/adapter_model.safetensors", "rb").read()).hexdigest()
    print(f"adapter {adapter} sha256 {sha[:16]}  LoRA params {n_lora:,}  dtype {compute_dtype()}")
    print(f"wrote {a.out}: {len(rows)} rows, {sum(p is None for p in answers)} invalid parses")
    if a.check:
        old = {r["id"]: r["answer"] for r in csv.DictReader(open(a.check))}
        new = {r["id"]: r["answer"] for r in csv.DictReader(open(a.out))}
        diff = [i for i in new if new[i] != old.get(i)]
        print(f"check vs {a.check}: {'identical' if not diff else f'{len(diff)} rows differ: {diff[:10]}'}")


STAGES = {"stage1": stage1, "mine": mine, "stage2": stage2, "predict": predict, "eval": evaluate}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["all", *STAGES])
    ap.add_argument("--data", default="data", help="folder with train.csv, validation.csv, test.csv")
    ap.add_argument("--workdir", default="runs/final")
    ap.add_argument("--adapter", help="predict/eval: adapter dir (default: WORKDIR/stage2)")
    ap.add_argument("--split", default="validation", choices=["dev", "validation"], help="eval only")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--raw", help="predict: optional jsonl of raw completions")
    ap.add_argument("--check", help="predict: earlier submission.csv to compare against")
    a = ap.parse_args()
    for s in ["stage1", "mine", "stage2", "predict"] if a.stage == "all" else [a.stage]:
        print(f"==== {s}")
        STAGES[s](a)


if __name__ == "__main__":
    main()
