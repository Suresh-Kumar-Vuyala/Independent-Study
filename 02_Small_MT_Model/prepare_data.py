"""Download Telugu-English sentence pairs, clean them, split them, and train the tokenizer.

Data: Samanantar (AI4Bharat), Telugu-English. Only the first --n_stream pairs are streamed,
so nothing large is downloaded.

Writes to data/:
  train.te / train.en    training pairs
  valid.te / valid.en    used during training to pick the best model
  test.te  / test.en     used once at the end for the final scores
  mono.te  / mono.en     extra pairs kept aside. Step 3 uses only their English side,
                         as if it were monolingual text, for back-translation.
  spm.model / spm.vocab  SentencePiece tokenizer shared by both languages

To switch to Telugu-Gondi later: write your own train/valid/test files in the same format
(one sentence per line, line N of .te matches line N of the other file) and rerun with --skip_download.

Usage:  python prepare_data.py               (full size, for Colab)
        python prepare_data.py --train 5000  (small, for a quick test)
"""
import argparse
import os
import random
import re

import sentencepiece as spm

from utils import read_lines, write_lines

TELUGU = re.compile(r"[ఀ-౿]")
LATIN = re.compile(r"[A-Za-z]")
URL = re.compile(r"https?://|www\.")


def good_pair(te, en):
    te_words, en_words = te.split(), en.split()
    if not (3 <= len(en_words) <= 40 and 2 <= len(te_words) <= 35):
        return False
    if not (0.4 <= len(te_words) / len(en_words) <= 1.6):         # very different lengths = likely misaligned
        return False
    if URL.search(te) or URL.search(en):
        return False
    te_letters = [c for c in te if c.isalpha()]
    if not te_letters or sum(bool(TELUGU.match(c)) for c in te_letters) / len(te_letters) < 0.7:
        return False                                              # Telugu side must be mostly Telugu script
    if TELUGU.search(en) or not LATIN.search(en):
        return False
    return True


def download(args):
    from datasets import load_dataset
    need = args.train + args.valid + args.test + args.mono
    stream = load_dataset("ai4bharat/samanantar", "te", split="train", streaming=True)
    pairs, seen, read = [], set(), 0
    for row in stream:
        read += 1
        en, te = " ".join(row["src"].split()), " ".join(row["tgt"].split())
        if te in seen or not good_pair(te, en):
            continue
        seen.add(te)
        pairs.append((te, en))
        if len(pairs) >= args.n_stream_keep or read >= args.n_stream:
            break
    print(f"read {read:,} pairs, kept {len(pairs):,} after cleaning")
    random.Random(args.seed).shuffle(pairs)
    if len(pairs) < need:
        raise SystemExit(f"only {len(pairs):,} clean pairs, need {need:,}: increase --n_stream")
    splits, start = {}, 0
    for name, n in [("valid", args.valid), ("test", args.test), ("mono", args.mono), ("train", args.train)]:
        splits[name] = pairs[start: start + n]
        start += n
    for name, rows in splits.items():
        write_lines(os.path.join(args.out, f"{name}.te"), [te for te, _ in rows])
        write_lines(os.path.join(args.out, f"{name}.en"), [en for _, en in rows])
        print(f"  {name:<5} {len(rows):>7,} pairs")


def train_tokenizer(args):
    tmp = os.path.join(args.out, "spm_input.txt")
    lines = read_lines(os.path.join(args.out, "train.te")) + read_lines(os.path.join(args.out, "train.en"))
    write_lines(tmp, lines)
    spm.SentencePieceTrainer.train(
        input=tmp, model_prefix=os.path.join(args.out, "spm"), vocab_size=args.vocab,
        model_type="unigram", character_coverage=1.0,
        pad_id=0, unk_id=1, bos_id=2, eos_id=3, input_sentence_size=400000, shuffle_input_sentence=True,
        minloglevel=2)
    os.remove(tmp)
    sp = spm.SentencePieceProcessor(model_file=os.path.join(args.out, "spm.model"))
    print(f"tokenizer: {sp.get_piece_size():,} tokens")
    print("  example:", sp.encode(lines[0], out_type=str)[:12])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data")
    p.add_argument("--train", type=int, default=100000)
    p.add_argument("--valid", type=int, default=2000)
    p.add_argument("--test", type=int, default=2000)
    p.add_argument("--mono", type=int, default=30000)
    p.add_argument("--n_stream", type=int, default=600000, help="max pairs to read from the stream")
    p.add_argument("--vocab", type=int, default=8000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--skip_download", action="store_true", help="files already in --out; only train the tokenizer")
    args = p.parse_args()
    args.n_stream_keep = int((args.train + args.valid + args.test + args.mono) * 1.05)
    if not args.skip_download:
        download(args)
    train_tokenizer(args)
