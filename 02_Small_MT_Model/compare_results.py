"""Print a table of all scored systems in a results folder (written by evaluate.py).

Usage:  python compare_results.py                    (reads results/)
        python compare_results.py --results results --markdown
"""
import argparse
import glob
import json
import os

p = argparse.ArgumentParser()
p.add_argument("--results", default="results")
p.add_argument("--markdown", action="store_true")
args = p.parse_args()

rows = []
for path in sorted(glob.glob(os.path.join(args.results, "*.json"))):
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    if "chrF" in r:
        rows.append(r)
if not rows:
    raise SystemExit(f"no results in {args.results}/")

if args.markdown:
    print("| System | Test set | Sentences | BLEU | chrF |\n|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['name']} | {r['split']} | {r['sentences']} | {r['BLEU']:.1f} | {r['chrF']:.1f} |")
else:
    print(f"{'System':<28}{'Test set':<16}{'BLEU':>7}{'chrF':>7}")
    for r in rows:
        print(f"{r['name']:<28}{r['split']:<16}{r['BLEU']:>7.1f}{r['chrF']:>7.1f}")
