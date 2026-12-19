# Step 5: AI safety

| File | What it is |
|---|---|
| `AI_Safety_Notes.md` | Simple notes: what can go wrong, why it's worse for Gondi and Kolami, data ethics, a safety checklist |
| `safety_checks.py` | Counts failure types in every model's test translations |
| `safety_report.md` | Created when you run the checks: a table per model plus real examples |

Run, after the models are scored in steps 2–4:

```
python safety_checks.py --results ../02_Small_MT_Model/results
```
