"""Score a trained model on the test set (BLEU and chrF), save its translations, and print examples.

Usage:  python evaluate.py --ckpt checkpoints/baseline.pt --name baseline
Writes: results/<name>.json (scores) and results/<name>.hyp (one translation per line)
"""
import argparse
import os

import sacrebleu

from model import count_parameters
from utils import load_checkpoint, load_tokenizer, read_lines, save_json, translate, write_lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--name", required=True, help="a short name for this system, e.g. baseline")
    p.add_argument("--data", default="data")
    p.add_argument("--split", default="test")
    p.add_argument("--results", default="results")
    p.add_argument("--examples", type=int, default=10)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    model, ck = load_checkpoint(args.ckpt, args.device)
    sp = load_tokenizer(ck["spm"])
    src_lang, tgt_lang = ("en", "te") if ck.get("reverse") else ("te", "en")
    src = read_lines(os.path.join(args.data, f"{args.split}.{src_lang}"))
    ref = read_lines(os.path.join(args.data, f"{args.split}.{tgt_lang}"))

    hyp = translate(model, sp, src)
    bleu = sacrebleu.corpus_bleu(hyp, [ref])
    chrf = sacrebleu.corpus_chrf(hyp, [ref])
    write_lines(os.path.join(args.results, f"{args.name}.hyp"), hyp)
    scores = {"name": args.name, "split": args.split, "sentences": len(src),
              "BLEU": round(bleu.score, 2), "chrF": round(chrf.score, 2),
              "parameters": count_parameters(model), "checkpoint": args.ckpt,
              "data_dir": os.path.abspath(args.data), "src_lang": src_lang, "tgt_lang": tgt_lang}
    save_json(os.path.join(args.results, f"{args.name}.json"), scores)

    print(f"{args.name}: BLEU {bleu.score:.1f} | chrF {chrf.score:.1f} | {len(src)} {args.split} sentences | "
          f"{scores['parameters']:,} parameters")
    for i in range(min(args.examples, len(src))):
        print(f"\nsource:     {src[i]}\nreference:  {ref[i]}\nmodel:      {hyp[i]}")


if __name__ == "__main__":
    main()
