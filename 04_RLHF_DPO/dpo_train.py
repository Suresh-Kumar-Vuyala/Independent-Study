"""Improve the SFT translation model with DPO (direct preference optimisation).

Loss for one pair (see Material/Day3_DPO.md):
  margin = beta * [ (log pi(chosen) - log ref(chosen)) - (log pi(rejected) - log ref(rejected)) ]
  loss   = -log sigmoid(margin)
Optional --sft_weight adds the normal training loss on the chosen translation (as CPO does),
which stops DPO from lowering the probability of good translations too.

Usage:  python dpo_train.py --ckpt ../02_Small_MT_Model/checkpoints/baseline.pt
Writes: checkpoints/dpo.pt and checkpoints/dpo_log.csv
"""
import argparse
import copy
import csv
import json
import os
import random
import sys
import time

import sacrebleu
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02_Small_MT_Model"))
from model import PAD, sequence_logprob  # noqa: E402
from utils import (encode, load_checkpoint, load_tokenizer, pad_batch, read_lines, save_checkpoint,  # noqa: E402
                   translate)


def batch_logprobs(model, sp, srcs, tgts, device):
    src = pad_batch(encode(sp, srcs), device)
    tgt = pad_batch(encode(sp, tgts, add_bos=True), device)
    return sequence_logprob(model, src, tgt), (tgt[:, 1:] != PAD).sum(1)


def validate(model, sp, v_src, v_ref):
    hyp = translate(model, sp, v_src)
    chrf = sacrebleu.corpus_chrf(hyp, [v_ref]).score
    bleu = sacrebleu.corpus_bleu(hyp, [v_ref]).score
    len_ratio = sum(len(h.split()) for h in hyp) / max(1, sum(len(r.split()) for r in v_ref))
    return chrf, bleu, len_ratio


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="the SFT model to start from")
    p.add_argument("--prefs", default="prefs/preferences.jsonl")
    p.add_argument("--data", default=os.path.join("..", "02_Small_MT_Model", "data"))
    p.add_argument("--out", default="checkpoints/dpo.pt")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--sft_weight", type=float, default=0.0, help="0 = pure DPO; e.g. 0.5 adds likelihood on chosen")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--valid_n", type=int, default=500)
    p.add_argument("--eval_every", type=int, default=200, help="steps between validation checks")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    policy, ck = load_checkpoint(args.ckpt)
    device = next(policy.parameters()).device
    sp = load_tokenizer(ck["spm"])
    reference = copy.deepcopy(policy).eval()          # frozen copy of the SFT model
    for prm in reference.parameters():
        prm.requires_grad_(False)
    policy.eval()                                     # no dropout: log-probs must be comparable with the reference

    with open(args.prefs, encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f]
    v_src = read_lines(os.path.join(args.data, "valid.te"))[: args.valid_n]
    v_ref = read_lines(os.path.join(args.data, "valid.en"))[: args.valid_n]
    print(f"{len(pairs):,} preference pairs | beta {args.beta} | sft_weight {args.sft_weight} | device {device}")

    # Reference log-probabilities never change: compute them once
    with torch.no_grad():
        for start in range(0, len(pairs), 128):
            chunk = pairs[start: start + 128]
            srcs = [r["src"] for r in chunk]
            rc, _ = batch_logprobs(reference, sp, srcs, [r["chosen"] for r in chunk], device)
            rr, _ = batch_logprobs(reference, sp, srcs, [r["rejected"] for r in chunk], device)
            for r, a, b in zip(chunk, rc.tolist(), rr.tolist()):
                r["ref_c"], r["ref_r"] = a, b

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.0)
    log_path = os.path.splitext(args.out)[0] + "_log.csv"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fields = ["step", "loss", "pair_accuracy", "chosen_logratio", "rejected_logratio", "valid_chrF", "valid_BLEU",
              "length_ratio"]
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    chrf0, bleu0, lr0 = validate(policy, sp, v_src, v_ref)
    print(f"before DPO: valid chrF {chrf0:.2f} | BLEU {bleu0:.2f} | length ratio {lr0:.2f}")
    with open(log_path, "a", newline="") as f:
        csv.writer(f).writerow([0, "", "", "", "", round(chrf0, 2), round(bleu0, 2), round(lr0, 3)])
    best = chrf0
    save_checkpoint(args.out, policy, {**{k: v for k, v in ck.items() if k not in ("config", "state_dict")},
                                       "dpo_args": vars(args), "valid_chrF": chrf0, "dpo_step": 0})

    step, t0, run = 0, time.time(), {"loss": 0.0, "acc": 0.0, "c": 0.0, "r": 0.0, "n": 0}
    for epoch in range(args.epochs):
        random.shuffle(pairs)
        for start in range(0, len(pairs), args.batch_size):
            chunk = pairs[start: start + args.batch_size]
            srcs = [r["src"] for r in chunk]
            pc, n_c = batch_logprobs(policy, sp, srcs, [r["chosen"] for r in chunk], device)
            pr, _ = batch_logprobs(policy, sp, srcs, [r["rejected"] for r in chunk], device)
            rc = torch.tensor([r["ref_c"] for r in chunk], device=device)
            rr = torch.tensor([r["ref_r"] for r in chunk], device=device)

            chosen_lr, rejected_lr = pc - rc, pr - rr
            margin = args.beta * (chosen_lr - rejected_lr)
            loss = -F.logsigmoid(margin).mean()
            if args.sft_weight > 0:
                loss = loss + args.sft_weight * (-(pc / n_c).mean())

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            step += 1
            run["loss"] += loss.item(); run["acc"] += (margin > 0).float().mean().item()
            run["c"] += chosen_lr.mean().item(); run["r"] += rejected_lr.mean().item(); run["n"] += 1

            if step % args.eval_every == 0:
                n = run["n"]
                chrf, bleu, lratio = validate(policy, sp, v_src, v_ref)
                row = [step, run["loss"] / n, run["acc"] / n, run["c"] / n, run["r"] / n, chrf, bleu, lratio]
                print(f"step {step:>5} | loss {row[1]:.3f} | pair acc {row[2]:.2f} | chosen {row[3]:+.2f} | "
                      f"rejected {row[4]:+.2f} | valid chrF {chrf:.2f} | len ratio {lratio:.2f} | "
                      f"{(time.time() - t0) / 60:.1f} min")
                with open(log_path, "a", newline="") as f:
                    csv.writer(f).writerow([round(x, 4) if isinstance(x, float) else x for x in row])
                run = {"loss": 0.0, "acc": 0.0, "c": 0.0, "r": 0.0, "n": 0}
                if chrf > best:
                    best = chrf
                    save_checkpoint(args.out, policy, {**{k: v for k, v in ck.items() if k not in ("config", "state_dict")},
                                                       "dpo_args": vars(args), "valid_chrF": chrf, "dpo_step": step})

    print(f"\nvalid chrF: before DPO {chrf0:.2f} -> best after DPO {best:.2f}  (saved: {args.out}, log: {log_path})")
    if best <= chrf0:
        print("DPO did not beat the SFT model on validation; the saved checkpoint is the SFT model itself.")


if __name__ == "__main__":
    main()
