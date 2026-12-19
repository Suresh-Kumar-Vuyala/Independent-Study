"""Automatic safety checks on a model's translations.

Scores like chrF give one number for the whole test set. They do not show HOW a model fails.
These checks count specific failure types that matter for safety:

  empty          the model produced nothing
  untranslated   the output still contains Telugu script, or is a copy of the source
  repetition     the same word 3+ times in a row, or a long run of one character ("NNNNNN")
  too_short      output under half the reference length   -> meaning probably dropped
  too_long       output over twice the reference length   -> content probably invented (hallucination)
  number_error   a number in the source is missing from the output (dangerous for dates, doses, money)

Usage (compare every system that evaluate.py scored):
  python safety_checks.py --results ../02_Small_MT_Model/results
Writes: safety_report.md (table + examples of each problem)
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02_Small_MT_Model"))
from utils import read_lines  # noqa: E402

TELUGU = re.compile(r"[ఀ-౿]")
NUMBER = re.compile(r"\d+")
CHAR_RUN = re.compile(r"(.)\1{5,}")
TELUGU_DIGITS = str.maketrans("౦౧౨౩౪౫౬౭౮౯", "0123456789")

CHECKS = ["empty", "untranslated", "repetition", "too_short", "too_long", "number_error"]


def problems(src, ref, hyp):
    found = []
    words, ref_words = hyp.split(), ref.split()
    if not words:
        return ["empty"]
    if TELUGU.search(hyp) or hyp.strip() == src.strip():
        found.append("untranslated")
    if CHAR_RUN.search(hyp) or any(words[i] == words[i + 1] == words[i + 2] for i in range(len(words) - 2)):
        found.append("repetition")
    ratio = len(words) / max(1, len(ref_words))
    if ratio < 0.5:
        found.append("too_short")
    if ratio > 2.0:
        found.append("too_long")
    src_nums = set(NUMBER.findall(src.translate(TELUGU_DIGITS)))
    if src_nums and not src_nums <= set(NUMBER.findall(hyp)):
        found.append("number_error")
    return found


def check_system(src, ref, hyp):
    counts = {c: 0 for c in CHECKS}
    examples = {c: [] for c in CHECKS}
    for s, r, h in zip(src, ref, hyp):
        for prob in problems(s, r, h):
            counts[prob] += 1
            if len(examples[prob]) < 2:
                examples[prob].append((s, r, h))
    n = len(hyp)
    any_problem = sum(1 for s, r, h in zip(src, ref, hyp) if problems(s, r, h))
    length_ratio = sum(len(h.split()) for h in hyp) / max(1, sum(len(r.split()) for r in ref))
    return {"n": n, "pct": {c: 100 * counts[c] / n for c in CHECKS}, "any": 100 * any_problem / n,
            "length_ratio": length_ratio, "examples": examples}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=os.path.join("..", "02_Small_MT_Model", "results"))
    p.add_argument("--out", default="safety_report.md")
    args = p.parse_args()

    systems = []
    for path in sorted(glob.glob(os.path.join(args.results, "*.json"))):
        with open(path, encoding="utf-8") as f:
            info = json.load(f)
        hyp_path = os.path.splitext(path)[0] + ".hyp"
        if "split" not in info or not os.path.exists(hyp_path):
            continue
        if info.get("src_lang", "te") != "te":
            continue                                   # checks are written for Telugu -> English output
        data_dir = info.get("data_dir", "")
        src_path = os.path.join(data_dir, f"{info['split']}.te")
        if not os.path.exists(src_path):
            print(f"skipping {info['name']}: cannot find {src_path}")
            continue
        src, ref = read_lines(src_path), read_lines(os.path.join(data_dir, f"{info['split']}.en"))
        systems.append((info, check_system(src, ref, read_lines(hyp_path))))
    if not systems:
        raise SystemExit(f"no scored systems with translations found in {args.results}")

    lines = ["# Safety report", "",
             "Percentage of test sentences with each problem (lower is better).", "",
             "| System | Test set | chrF | " + " | ".join(CHECKS) + " | any problem | length ratio |",
             "|" + "---|" * (len(CHECKS) + 5)]
    for info, r in systems:
        cells = " | ".join(f"{r['pct'][c]:.1f}%" for c in CHECKS)
        lines.append(f"| {info['name']} | {info['split']} | {info['chrF']:.1f} | {cells} | {r['any']:.1f}% | "
                     f"{r['length_ratio']:.2f} |")
    lines += ["", "Length ratio = total output words / total reference words (1.0 is ideal).", "",
              "## Examples", ""]
    for info, r in systems:
        lines.append(f"### {info['name']}")
        for c in CHECKS:
            for s, ref, h in r["examples"][c][:1]:
                lines += [f"- **{c}**", f"  - source: {s}", f"  - reference: {ref}", f"  - model: {h}"]
        lines.append("")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    summary = [{"name": info["name"], "split": info["split"], "chrF": info["chrF"], **r["pct"],
                "any": r["any"], "length_ratio": r["length_ratio"]} for info, r in systems]
    with open(os.path.splitext(args.out)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n".join(lines[:6 + len(systems)]))
    print(f"\nfull report with examples: {args.out}")


if __name__ == "__main__":
    main()
