"""Fine-tune Qwen2.5-0.5B (base) on GSM8K with each method, merge, evaluate (GPU).

    python -m peft_fs.train --arm lora_r16 --out results/arms
    python -m peft_fs.train --arm base --out results/arms      # no training

Every arm sees the same 600 steps of 16 GSM8K training examples, in the same order,
with targets reformatted to end in a boxed answer. LoRA-family adapters wrap every
attention and MLP projection (q, k, v, o, gate, up, down). After training, the adapters
are merged into the weights. vLLM evaluates greedy accuracy on the full GSM8K test set
(1,319 problems) with the same zero-shot prompt.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time

import torch

from .adapters import count_trainable, inject, merge_all, param_groups
from .answers import extract, gold_answer

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
# arm: (method, rank, alpha, lr, LoRA+ ratio)
ARMS = {
    "base": (None, 0, 0, 0, None),
    "full": ("full", 0, 0, 1e-5, None),
    "lora_r16": ("lora", 16, 32, 2e-4, None),
    "lora_r256": ("lora", 256, 32, 2e-4, None),
    "rslora_r256": ("rslora", 256, 32, 2e-4, None),
    "loraplus_r16": ("lora", 16, 32, 2e-4, 16.0),
    "dora_r16": ("dora", 16, 32, 2e-4, None),
    "pissa_r16": ("pissa", 16, 32, 2e-5, None),
    "vera_r256": ("vera", 256, 0, 4e-3, None),
}


def prompt(q):
    return f"Question: {q}\nAnswer:"


def target(solution):
    body, _, ans = solution.partition("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return f" {body}\nThe answer is \\boxed{{{ans.strip().replace(',', '')}}}."


def batch(tok, qs, sols, max_len=512):
    rows = []
    for q, s in zip(qs, sols, strict=True):
        p = tok(prompt(q), add_special_tokens=False).input_ids
        t = tok(target(s) + tok.eos_token, add_special_tokens=False).input_ids
        rows.append(((p + t)[:max_len], ([-100] * len(p) + t)[:max_len]))
    L = max(len(x) for x, _ in rows)
    ids = torch.full((len(rows), L), tok.pad_token_id)
    lab = torch.full((len(rows), L), -100)
    att = torch.zeros(len(rows), L, dtype=torch.long)
    for i, (x, y) in enumerate(rows):
        ids[i, : len(x)], lab[i, : len(y)], att[i, : len(x)] = torch.tensor(x), torch.tensor(y), 1
    return ids, lab, att


def evaluate(model_dir, out, limit=0):
    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    data = load_dataset("openai/gsm8k", "main", split="test")
    if limit:
        data = data.select(range(limit))
    llm = LLM(model_dir, dtype="bfloat16", max_model_len=1024, gpu_memory_utilization=0.85)
    sp = SamplingParams(temperature=0.0, max_tokens=400, stop=["\nQuestion:"])
    outs = llm.generate([prompt(q) for q in data["question"]], sp)
    rows = [{"pred": extract(o.outputs[0].text), "gold": gold_answer(ex["answer"]),
             "tokens": len(o.outputs[0].token_ids)}
            for ex, o in zip(data, outs, strict=True)]  # fmt: skip
    acc = sum(r["pred"] == r["gold"] for r in rows) / len(rows)
    with open(os.path.join(out, "eval_samples.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return {"accuracy": acc, "n": len(rows),
            "mean_tokens": sum(r["tokens"] for r in rows) / len(rows)}  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--out", default="results/arms")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--eval-limit", type=int, default=0)
    a = ap.parse_args(argv)
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    method, r, alpha, lr, ratio = ARMS[a.arm]
    out = os.path.join(a.out, a.arm)
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0)
    random.seed(0)
    tok = AutoTokenizer.from_pretrained(a.model)
    res = {"arm": a.arm, "method": method, "rank": r, "alpha": alpha, "lr": lr, "ratio": ratio}
    model_dir = a.model
    if method is not None:
        dtype = torch.float32 if method == "full" else torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).cuda()
        if method != "full":
            inject(model, TARGETS, method, r=r, alpha=alpha)
        res["trainable"] = count_trainable(model)
        res["total"] = sum(p.numel() for p in model.parameters()) + sum(
            b.numel() for b in model.buffers()
        )
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model.config.use_cache = False
        opt = torch.optim.AdamW(param_groups(model, lr, ratio), betas=(0.9, 0.999))
        base_lrs = [g["lr"] for g in opt.param_groups]
        data = load_dataset("openai/gsm8k", "main", split="train")
        order = random.sample(range(len(data)), len(data))
        log, t0 = [], time.time()
        torch.cuda.reset_peak_memory_stats()
        for step in range(a.steps):
            idx = [order[(step * a.batch + j) % len(order)] for j in range(a.batch)]
            ids, lab, att = batch(tok, [data[i]["question"] for i in idx],
                                  [data[i]["answer"] for i in idx])  # fmt: skip
            f = min(1, (step + 1) / 30) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
            for g, b0 in zip(opt.param_groups, base_lrs, strict=True):
                g["lr"] = b0 * f
            # micro-batches weighted by their target-token counts: the full-batch gradient
            n_tok = int((lab[:, 1:] != -100).sum())
            loss = 0.0
            for m in range(0, a.batch, a.micro):
                sl = slice(m, m + a.micro)
                k = int((lab[sl, 1:] != -100).sum())
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(input_ids=ids[sl].cuda(), attention_mask=att[sl].cuda(),
                                labels=lab[sl].cuda())  # fmt: skip
                part = out.loss * k / n_tok
                part.backward()
                loss = loss + part.detach()
            gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                1.0)  # fmt: skip
            opt.step()
            opt.zero_grad(set_to_none=True)
            log.append({"step": step, "loss": float(loss.detach()), "grad_norm": float(gn)})
            if step % 50 == 0 or step == a.steps - 1:
                print(json.dumps(log[-1]), flush=True)
        res["train_s"] = time.time() - t0
        res["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        res["final_loss_avg50"] = sum(x["loss"] for x in log[-50:]) / 50
        with open(os.path.join(out, "log.jsonl"), "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in log)
        if method != "full":
            merge_all(model)
        model_dir = os.path.join(out, "model")
        model.to(torch.bfloat16).save_pretrained(model_dir)
        tok.save_pretrained(model_dir)
        del model, opt
        torch.cuda.empty_cache()
    res |= evaluate(model_dir, out, a.eval_limit)
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
