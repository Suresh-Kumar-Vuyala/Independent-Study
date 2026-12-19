"""Method 2: back-translation.

We have extra English sentences but no Telugu for them (here: the English side of data/mono,
kept aside in step 2). A reverse model (English -> Telugu) translates them into Telugu.
The machine-made Telugu becomes the SOURCE and the real English the TARGET of new training pairs.

Why it works: the target side, which the model learns to write, is real human text. The noisy
machine-made side is only the input.

For Gondi: monolingual Gondi text (stories, radio transcripts) + a Gondi -> Telugu model
would give new Telugu -> Gondi pairs in exactly this way.

Usage:
  1. Train the reverse model (in 02_Small_MT_Model):
       python train.py --reverse --out checkpoints/reverse.pt
  2. python back_translate.py --ckpt ../02_Small_MT_Model/checkpoints/reverse.pt
Writes: synthetic/bt.te (machine-made Telugu) and synthetic/bt.en (the real English)
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02_Small_MT_Model"))
from utils import load_checkpoint, load_tokenizer, read_lines, translate, write_lines  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True, help="an English -> Telugu model (trained with --reverse)")
p.add_argument("--mono", default=os.path.join("..", "02_Small_MT_Model", "data", "mono.en"))
p.add_argument("--out", default="synthetic/bt")
p.add_argument("--max", type=int, default=0, help="only the first N sentences")
p.add_argument("--sample", action="store_true", help="sample instead of greedy (more varied Telugu)")
args = p.parse_args()

model, ck = load_checkpoint(args.ckpt)
assert ck.get("reverse"), "this checkpoint is Telugu -> English; train one with --reverse"
sp = load_tokenizer(ck["spm"])

english = read_lines(args.mono)
if args.max:
    english = english[: args.max]
t0 = time.time()
telugu = translate(model, sp, english, batch_size=128, sample=args.sample, top_k=10 if args.sample else 0)
write_lines(args.out + ".te", telugu)
write_lines(args.out + ".en", english)
print(f"back-translated {len(english):,} sentences in {(time.time() - t0) / 60:.1f} min -> {args.out}.te/.en")
for en, te in list(zip(english, telugu))[:5]:
    print(f"  {en}\n    -> {te}")
