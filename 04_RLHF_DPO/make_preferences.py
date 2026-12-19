"""Build preference pairs (chosen, rejected) from our own model's translations.

For each Telugu sentence:
  1. the SFT model writes K different translations (random sampling + 1 greedy),
  2. each one is scored with chrF against the reference translation,
  3. best = "chosen", worst = "rejected".

Step 2 is SIMULATED human feedback. In the real Gondi project, a Gondi speaker would pick the
better translation instead. Everything else in the pipeline stays the same.

Usage:  python make_preferences.py --ckpt ../02_Small_MT_Model/checkpoints/baseline.pt
Writes: prefs/preferences.jsonl  (one JSON object per line)
"""
import argparse
import json
import os
import random
import sys
import time

import sacrebleu

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02_Small_MT_Model"))
from utils import load_checkpoint, load_tokenizer, read_lines, translate  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--data", default=os.path.join("..", "02_Small_MT_Model", "data"))
p.add_argument("--n", type=int, default=20000, help="number of training sentences to use")
p.add_argument("--k", type=int, default=6, help="sampled candidates per sentence (plus 1 greedy)")
p.add_argument("--temperature", type=float, default=0.8)
p.add_argument("--top_k", type=int, default=20)
p.add_argument("--min_gap", type=float, default=5.0, help="skip pairs whose chrF scores differ by less")
p.add_argument("--out", default="prefs/preferences.jsonl")
p.add_argument("--seed", type=int, default=1)
args = p.parse_args()

import torch  # noqa: E402
torch.manual_seed(args.seed)
model, ck = load_checkpoint(args.ckpt)
sp = load_tokenizer(ck["spm"])

src = read_lines(os.path.join(args.data, "train.te"))
ref = read_lines(os.path.join(args.data, "train.en"))
idx = random.Random(args.seed).sample(range(len(src)), min(args.n, len(src)))
src, ref = [src[i] for i in idx], [ref[i] for i in idx]

t0 = time.time()
candidates = [translate(model, sp, src)]                                   # greedy
for k in range(args.k):
    candidates.append(translate(model, sp, src, sample=True, temperature=args.temperature, top_k=args.top_k))
    print(f"  sampled round {k + 1}/{args.k} ({(time.time() - t0) / 60:.1f} min)")

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
kept, gaps = 0, []
with open(args.out, "w", encoding="utf-8") as f:
    for i in range(len(src)):
        cands = {c[i] for c in candidates if c[i].strip()}                  # unique, non-empty
        if len(cands) < 2:
            continue
        scored = sorted((sacrebleu.sentence_chrf(c, [ref[i]]).score, c) for c in cands)
        (lo, rejected), (hi, chosen) = scored[0], scored[-1]
        if hi - lo < args.min_gap:
            continue
        f.write(json.dumps({"src": src[i], "chosen": chosen, "rejected": rejected, "ref": ref[i],
                            "chosen_chrF": round(hi, 1), "rejected_chrF": round(lo, 1)}, ensure_ascii=False) + "\n")
        kept += 1
        gaps.append(hi - lo)

print(f"\n{kept:,} preference pairs from {len(src):,} sentences -> {args.out}")
if gaps:
    print(f"average chrF gap between chosen and rejected: {sum(gaps) / len(gaps):.1f}")
with open(args.out, encoding="utf-8") as f:
    for line in list(f)[:3]:
        r = json.loads(line)
        print(f"\nsource:   {r['src']}\nchosen:   {r['chosen']}  (chrF {r['chosen_chrF']})\n"
              f"rejected: {r['rejected']}  (chrF {r['rejected_chrF']})")
