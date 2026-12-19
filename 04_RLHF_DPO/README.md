# Step 4: RLHF with DPO on our own translation model

Background (simple notes and practice notebooks): [../../Material/](../../Material/README.md), Days 1–4.

## What happens here

```
SFT model (step 2)
   │  writes 7 different translations for each of 20,000 Telugu sentences
   ▼
make_preferences.py
   │  scores each translation with chrF   ← stands in for a Gondi speaker choosing
   │  best = chosen, worst = rejected
   ▼
prefs/preferences.jsonl   (about 15,000 pairs)
   │
   ▼
dpo_train.py
   │  DPO: make chosen more likely and rejected less likely, compared with the frozen SFT model
   ▼
checkpoints/dpo.pt  →  evaluate.py (step 2) and safety_checks.py (step 5)
```

## Files

| File | What it does |
|---|---|
| `make_preferences.py` | Generates candidates, ranks them, writes preference pairs |
| `dpo_train.py` | DPO training. Logs pair accuracy, how chosen/rejected log-probabilities move, valid chrF and **output length** |

## Two runs to compare

| Run | Command flag | Idea |
|---|---|---|
| Pure DPO | `--sft_weight 0` | The DPO loss from Day 3 |
| DPO + likelihood | `--sft_weight 0.5` | Also keeps the chosen translation likely (the CPO idea, Day 4) |

## What to watch for

- **valid chrF** should go up a little.
- **Length ratio** (output length ÷ reference length) should stay near 1.0. If it climbs, the model is learning to write longer outputs: a form of **reward hacking**. In the real Colab run it went from 0.94 to 1.41 with plain DPO, but only to 1.07 with `--sft_weight 0.5`.
- That's why the script keeps the checkpoint with the best **validation** chrF, not the last one.

## Honest limitation

chrF is a stand-in for human judgment. Optimising against a metric can teach the model to please the metric. With real Gondi speakers giving the preferences, the same code learns from people instead.
