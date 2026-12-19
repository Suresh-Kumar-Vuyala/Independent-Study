"""Translate your own sentences with a trained model.

Usage:  python translate.py --ckpt checkpoints/baseline.pt "నేను బడికి వెళ్తున్నాను."
        python translate.py --ckpt checkpoints/baseline.pt          (then type sentences; empty line to quit)
"""
import argparse

from utils import load_checkpoint, load_tokenizer, translate

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("sentences", nargs="*")
args = p.parse_args()

model, ck = load_checkpoint(args.ckpt)
sp = load_tokenizer(ck["spm"])

if args.sentences:
    for s, t in zip(args.sentences, translate(model, sp, args.sentences)):
        print(f"{s}  ->  {t}")
else:
    while True:
        s = input("> ").strip()
        if not s:
            break
        print(translate(model, sp, [s])[0])
