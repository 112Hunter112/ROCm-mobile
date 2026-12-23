#!/usr/bin/env python3
"""
lora.py: a hand-rolled LoRA fine-tune of a small LLM, measured end to end.

What fine-tuning is, in one line: run the model on (prompt, answer) pairs,
measure how wrong its next-token predictions are on the ANSWER tokens
(cross-entropy loss), and nudge weights to make them less wrong.

What LoRA changes: instead of updating every weight matrix W (d_out x d_in),
freeze W and learn a low-rank correction  W' = W + (alpha/r) * B @ A,
with A: r x d_in and B: d_out x r, r = 8. B starts at zero, so the model starts
exactly where it was. Only A and B get gradients and Adam state.

Task (synthetic, seeded): "privilege triage" of made-up email snippets.
Rule: mentions counsel / attorney / legal advice / privileged -> PRIVILEGED.
Two templates per class are held out of training, to check whether the model
learned the rule or memorized templates.

Run:  python lora.py            (writes lora_results.json)
"""
import json
import math
import os
import random
import threading
import time

import torch
import torch.nn as nn
from rocm_guard import check_gpu
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
HERE = os.path.dirname(os.path.abspath(__file__))
R, ALPHA, LR, BATCH, EPOCHS, SEED = 8, 16, 2e-4, 8, 2, 0
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# ------------------------------------------------------------ thermal guard
PEAK = {"c": 0.0, "abort": None}


def watch():
    while True:
        try:
            t = check_gpu()
        except RuntimeError as exc:
            PEAK["abort"] = str(exc)
            return
        PEAK["c"] = max(PEAK["c"], t)
        time.sleep(0.5)


def check_thermal():
    if PEAK["abort"]:
        raise SystemExit(PEAK["abort"])


# ------------------------------------------------------------ data
NAMES = ["Dana", "Priya", "Marcus", "Elena", "Tom", "Wei", "Fatima", "Jorge", "Hannah", "Kofi",
         "Sofia", "Raj", "Lena", "Omar", "Grace", "Ivan", "Mei", "Carlos", "Aisha", "Ben"]
TOPICS = ["Henderson", "Atlas merger", "warehouse lease", "patent renewal", "Delta supply",
          "vendor audit", "Q3 pricing", "Riverside plant", "employee handbook", "Orion launch"]
DOCS = ["master services agreement", "NDA", "board deck", "term sheet", "invoice batch",
        "purchase order", "offer letter", "vendor contract"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "next week", "the 15th"]
FIRMS = ["Baker & Lane", "Whitmore LLP", "Castillo Partners", "Reed Hale"]

PRIV = [
    "{a}, per outside counsel's review, we should not sign the {doc} until {day}.",
    "Forwarding the attorney's notes on the {topic} dispute. Keep internal. - {b}",
    "{a} asked our attorney whether the {doc} exposes us on {topic}.",
    "We are seeking legal advice from {firm} on the {topic} claim before we respond.",
    "PRIVILEGED & CONFIDENTIAL: draft reply to the {topic} subpoena, reviewed by {b}.",
    "Counsel recommends we hold the {doc} pending the {topic} investigation.",
    "{b} sent the attorney-client memo on {topic}; please do not forward.",
    "Per {b} (in-house counsel), the {topic} files need a litigation hold.",
    "Notes from our call with the attorneys re: {topic} settlement strategy.",
    "{a}: legal advice from {firm} says the {doc} indemnity clause is weak.",
    # held out (eval only)
    "Quick q for counsel before {day}: can we terminate the {doc} early? - {a}",
    "This thread is privileged. {b} is coordinating with {firm} on {topic}.",
]
NOTPRIV = [
    "{a}, the {topic} shipment is delayed until {day}. Please update the customer.",
    "Lunch with the legal team moved to {day}; bring the sign-up sheet. - {b}",
    "Please send the {doc} to accounting by {day}.",
    "{b} needs a new legal pad and printer toner for the {topic} kickoff.",
    "Reminder: {topic} quarterly numbers are due {day}.",
    "Can you review the slides for the {topic} pitch before {day}? - {a}",
    "The {doc} template is on the shared drive; rename it for {topic}.",
    "{a} is out {day}; route {topic} questions to {b}.",
    "Congrats to {b} on closing the {topic} deal!",
    "The {firm} holiday party is {day}; RSVP to {a}.",
    # held out (eval only)
    "{a}, can you book the large conference room {day} for the {topic} review?",
    "Signed copy of the {doc} is attached for the {topic} file. Thanks, {b}",
]
N_HELD = 2
INSTR = ("Classify this email snippet for attorney-client privilege. Reply with exactly one line: "
         "'Label: PRIVILEGED' or 'Label: NOT PRIVILEGED'.\n\nSnippet: ")


def fill(t, rng):
    a, b = rng.sample(NAMES, 2)
    return t.format(a=a, b=b, topic=rng.choice(TOPICS), doc=rng.choice(DOCS),
                    day=rng.choice(DAYS), firm=rng.choice(FIRMS))


def make_data(rng):
    seen_p, held_p = PRIV[:-N_HELD], PRIV[-N_HELD:]
    seen_n, held_n = NOTPRIV[:-N_HELD], NOTPRIV[-N_HELD:]
    train, used = [], set()
    while len(train) < 240:
        priv = len(train) % 2 == 0
        s = fill(rng.choice(seen_p if priv else seen_n), rng)
        if s not in used:
            used.add(s); train.append((s, priv))
    ev = []
    for pool, priv, kind, n in ((seen_p, True, "seen", 15), (seen_n, False, "seen", 15),
                                (held_p, True, "held", 15), (held_n, False, "held", 15)):
        k = 0
        while k < n:
            s = fill(rng.choice(pool), rng)
            if s not in used:
                used.add(s); ev.append((s, priv, kind)); k += 1
    rng.shuffle(train)
    return train, ev


def label(priv):
    return "Label: PRIVILEGED" if priv else "Label: NOT PRIVILEGED"


def prompt_text(tok, s):
    # Qwen's chat format (ChatML), written out by hand: the cached tokenizer has no
    # chat_template. The model was instruction-tuned on exactly these markers.
    return ("<|im_start|>system\nYou are a legal document review assistant.<|im_end|>\n"
            f"<|im_start|>user\n{INSTR}{s}<|im_end|>\n"
            "<|im_start|>assistant\n")


# ------------------------------------------------------------ LoRA
class LoRALinear(nn.Module):
    """y = W x + (alpha/r) * B(A(x)).  W frozen; only A, B train."""

    def __init__(self, base: nn.Linear, r: int, alpha: int):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))   # small random
        nn.init.zeros_(self.B.weight)                             # start as a no-op
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.B(self.A(x)) * self.scale


def add_lora(model):
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name in TARGETS:
                if hasattr(parent, name):
                    lin = getattr(parent, name)
                    setattr(parent, name, LoRALinear(lin, R, ALPHA).to(lin.weight.device, lin.weight.dtype))


# ------------------------------------------------------------ batching
def encode_train(tok, s, priv):
    p = tok(prompt_text(tok, s), add_special_tokens=False)["input_ids"]
    a = tok(label(priv) + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return p + a, [-100] * len(p) + a          # loss only on the answer tokens


def collate(tok, items, dev):
    enc = [encode_train(tok, s, p) for s, p in items]
    L = max(len(i) for i, _ in enc)
    pad = tok.pad_token_id
    ids = torch.full((len(enc), L), pad); lab = torch.full((len(enc), L), -100)
    att = torch.zeros((len(enc), L), dtype=torch.long)
    for k, (i, l) in enumerate(enc):                      # right padding for training
        ids[k, :len(i)] = torch.tensor(i); lab[k, :len(l)] = torch.tensor(l); att[k, :len(i)] = 1
    return ids.to(dev), att.to(dev), lab.to(dev)


@torch.no_grad()
def evaluate(model, tok, ev, dev):
    model.eval()
    tok.padding_side = "left"                             # left pad so generation continues each row
    texts = [prompt_text(tok, s) for s, _, _ in ev]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    out = model.generate(**enc, max_new_tokens=10, do_sample=False, pad_token_id=tok.pad_token_id)
    gens = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    tok.padding_side = "right"
    hits = {"seen": [0, 0], "held": [0, 0]}
    rows = []
    for (s, priv, kind), g in zip(ev, gens):
        first = g.strip().splitlines()[0].strip() if g.strip() else ""
        ok = first == label(priv)
        hits[kind][0] += ok; hits[kind][1] += 1
        rows.append({"snippet": s, "target": label(priv), "output": g.strip(), "ok": ok, "kind": kind})
    acc = sum(h[0] for h in hits.values()) / len(ev)
    model.train()
    return acc, {k: v[0] / v[1] for k, v in hits.items()}, rows


def sync():
    torch.cuda.synchronize()


# ------------------------------------------------------------ main
def main():
    check_gpu()
    threading.Thread(target=watch, daemon=True).start()
    random.seed(SEED); torch.manual_seed(SEED)
    dev = "cuda"
    rng = random.Random(SEED)

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "right"
    # fp32 base: slower than fp16, but no loss scaling needed and stable on this GPU.
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev)
    n_total_base = sum(p.numel() for p in model.parameters())
    train, ev = make_data(rng)

    acc0, acc0_kind, rows0 = evaluate(model, tok, ev, dev)
    print(f"baseline exact-match: {acc0:.1%}  {acc0_kind}")
    check_thermal()

    for p in model.parameters():
        p.requires_grad_(False)                           # freeze every base weight
    add_lora(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"trainable LoRA params: {n_train:,} = {100 * n_train / n_total_base:.2f}% of {n_total_base:,}")
    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.0)
    model.train()
    torch.cuda.reset_peak_memory_stats()

    losses, times, prof_info = [], [], None
    step, PROF_STEP = 0, 3
    for ep in range(EPOCHS):
        order = list(range(len(train)))
        rng.shuffle(order)
        for i in range(0, len(order), BATCH):
            check_thermal()
            ids, att, lab = collate(tok, [train[j] for j in order[i:i + BATCH]], dev)
            ntok = int(att.sum())

            def one_step():
                sync(); t0 = time.perf_counter()
                out = model(input_ids=ids, attention_mask=att, labels=lab)   # forward + loss
                sync(); t1 = time.perf_counter()
                out.loss.backward()                                          # backward
                sync(); t2 = time.perf_counter()
                opt.step(); opt.zero_grad(set_to_none=True)                  # optimizer
                sync(); t3 = time.perf_counter()
                return out.loss.item(), (t1 - t0, t2 - t1, t3 - t2)

            if step == PROF_STEP:                                            # profile one step
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
                    loss, _ = one_step()
                kern = [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]
                dur = lambda e: getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0)
                tot = sum(dur(e) for e in kern)
                by = {}
                for e in kern:
                    by[e.name] = by.get(e.name, 0) + dur(e)
                gemm = sum(v for k, v in by.items() if k.startswith("Cijk") or "gemm" in k.lower())
                top = sorted(by.items(), key=lambda kv: -kv[1])[:5]
                prof_info = {"kernels_per_step": len(kern), "gpu_ms": tot / 1e3,
                             "gemm_share": gemm / tot if tot else None,
                             "top": [(k[:90], round(v / 1e3, 1)) for k, v in top]}
            else:
                loss, t = one_step()
                times.append({"fwd": t[0], "bwd": t[1], "opt": t[2], "tokens": ntok})
            losses.append(round(loss, 4))
            print(f"step {step:3d}  loss {loss:.4f}  junction {check_gpu():.0f} C")
            step += 1

    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    acc1, acc1_kind, rows1 = evaluate(model, tok, ev, dev)
    print(f"after LoRA exact-match: {acc1:.1%}  {acc1_kind}")

    med = lambda k: sorted(t[k] for t in times)[len(times) // 2]
    step_s = med("fwd") + med("bwd") + med("opt")
    tps = sorted(t["tokens"] / (t["fwd"] + t["bwd"] + t["opt"]) for t in times)[len(times) // 2]
    examples = []
    for kind in ("held", "seen"):
        k = next(i for i, r in enumerate(rows0) if r["kind"] == kind and not r["ok"]) \
            if any(r["kind"] == kind and not r["ok"] for r in rows0) else \
            next(i for i, r in enumerate(rows0) if r["kind"] == kind)
        examples.append({"snippet": rows0[k]["snippet"], "target": rows0[k]["target"],
                         "before": rows0[k]["output"], "after": rows1[k]["output"]})
    res = {
        "model": MODEL, "precision": "fp32 base (frozen) + fp32 LoRA adapters, no autocast",
        "lora": {"r": R, "alpha": ALPHA, "targets": TARGETS, "trainable_params": n_train,
                 "total_base_params": n_total_base, "trainable_pct": 100 * n_train / n_total_base},
        "data": {"train": len(train), "eval": len(ev), "eval_heldout_templates": 30},
        "optim": {"AdamW_lr": LR, "batch": BATCH, "epochs": EPOCHS, "steps": step},
        "baseline_acc": acc0, "baseline_acc_by_kind": acc0_kind,
        "after_acc": acc1, "after_acc_by_kind": acc1_kind,
        "median_step_s": step_s, "median_fwd_s": med("fwd"), "median_bwd_s": med("bwd"),
        "median_opt_s": med("opt"), "median_tokens_per_s": tps,
        "mean_tokens_per_step": sum(t["tokens"] for t in times) / len(times),
        "peak_vram_gib_lora": peak_gib,
        "full_ft_estimate_gib": {"mixed_precision_16B_per_param": 16 * n_total_base / 2**30,
                                 "fp32_w4_g4_adam8": 16 * n_total_base / 2**30,
                                 "note": "weights+grads+Adam only; activations extra"},
        "profile_one_step": prof_info, "losses": losses, "examples": examples,
        "peak_junction_c": PEAK["c"],
    }
    json.dump(res, open(os.path.join(HERE, "lora_results.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("losses",)}, indent=1))
    print("losses:", losses)


if __name__ == "__main__":
    main()
