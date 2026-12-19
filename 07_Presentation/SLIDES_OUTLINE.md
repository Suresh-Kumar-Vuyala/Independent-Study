# Presentation outline (15 slides, 15–20 minutes)

The story: **I built a small Telugu translation model → improved it with synthetic data → improved it again with preference training (DPO) → checked it for safety problems → deployed a demo → here's how this becomes the Gondi/Kolami system.**

All numbers below are from the real Colab run (Tesla T4, 18 Dec 2026). Charts come from `figures/` (made by `make_figures.py`).

---

### 1. Title
- "Towards Telugu → Gondi/Kolami translation: a small model, synthetic data, and learning from human feedback"
- Your name, date

### 2. The problem
- Gondi and Kolami: spoken in Telangana (Nalgonda, Nizamabad), very little written data
- No ready-made translation tools; big AI models don't know these languages
- Goal: build the pieces needed for Telugu → Gondi/Kolami, and test each piece on Telugu → English first

**Say:** "I practised the full pipeline on Telugu → English, where data and checks exist, so it's ready when the Gondi data is."

### 3. How machine translation works
- Diagram: tokenizer → encoder → attention → decoder (from `01_MT_Basics/MT_Basics.md`, section 1)
- Subword tokens: బడికి = బడి + కి

### 4. The Transformer and attention
- Attention = the model's eyes: writing "school" looks at బడికి
- Why chrF suits Telugu: it matches characters, so word endings get partial credit

### 5. Our small model
- 7.6M parameters (NLLB: 600M+), trained from scratch
- 100k Samanantar Telugu–English pairs, cleaned; 8,000-token SentencePiece vocabulary
- Training time on a free Colab GPU: **about 14 minutes** (20 epochs)
- Chart: `1_training_curve.png`

### 6. Results of the small model
- Test (2,000 sentences): **BLEU 11.9, chrF 33.2**
- Good: నేను బడికి వెళ్తున్నాను. → "I am going to school." / రూ. 19 ప్లాన్ → "Rs 19 plan"
- Partly right: దీనికి చాలా ఉదాహరణలున్నాయి. → "There are many examples." (reference: "There are many examples of this.")
- Wrong: ఈ రోజు వర్షం పడుతోంది. → "The day is going to rain."; మా అమ్మ ఉదయం టీ తాగుతుంది. → wrong (everyday sentence; the training data is mostly news)

**Say:** "Small model, mixed-quality data: good on short common sentences, weak on long ones. That's the baseline to improve."

### 7. Synthetic data
- Method 1: dictionary + templates (5 subjects × 6 verbs × 34 objects × 2 tenses, correct Telugu verb endings)
- Method 2: back-translation (30k English sentences → reverse model → new pairs)
- Chart: `2_synthetic_data.png`
- Results:

| Model | chrF on news test | chrF on everyday template test |
|---|---|---|
| Baseline | 33.2 | 34.9 |
| + Templates | 32.9 | **100.0** |
| + Back-translation | **33.6** | 38.8 |
| Both | **33.6** | **100.0** |

- Finding: templates fix everyday sentences completely and don't hurt news; back-translation gives a small gain on news (+0.4 chrF). "Both" gets the best of each.
- Live example: మా అమ్మ ఉదయం టీ తాగుతుంది. → baseline wrong, "both" correct.
- Be honest: 100 means the test uses the **same words and patterns in new combinations**. It shows the model learned the patterns, not that it's a perfect translator.

**Say:** "Synthetic data helps most where it matches what you want to translate. For Gondi: build templates from the textbooks for the topics people need."

### 8. RLHF in one picture
- People compare → judge model → practise with PPO, with a leash (KL penalty)
- Diagram from `Material/Day2_RLHF_and_PPO.md`, section 4

### 9. Reward hacking (the toy experiment)
- A biased judge who likes the word "ran": judge score up, real quality down
- Table from Day 2, section 9

**Say:** "This is why feedback quality matters more than the algorithm."

### 10. DPO: the simpler way
- Learn directly from "A is better than B"; 2 models instead of 4
- Why it suits a small team

### 11. DPO on our own model
- 7 candidates per sentence, chrF picks best/worst (standing in for a Gondi speaker), **19,345** pairs from 20,000 sentences
- Chart: `3_dpo_training.png`
- Results:

| Model | Test chrF | Test BLEU | Length ratio | Any safety problem |
|---|---|---|---|---|
| Baseline (before DPO) | 33.2 | 11.9 | 0.92 | 8.8% |
| DPO | **36.1** | 8.9 | 1.41 | 20.3% |
| DPO + SFT (the fix) | 35.1 | **11.7** | 1.07 | 8.2% |

- DPO raised chrF (+2.9) but BLEU fell and outputs got 41% longer: it learned that **longer = higher chrF** (chrF weights recall twice as much as precision). That's reward hacking.
- Live example: నేను రేపు హైదరాబాద్ వెళ్తున్నాను. → DPO: "I am going to Hyderabad Hyderabad..."
- DPO + SFT keeps most of the gain (+1.9 chrF), keeps BLEU, and keeps length normal.

**Say:** "chrF stood in for human judges here. With Gondi speakers, the same code learns from people."

### 12. AI safety: checks on our models
- Chart: `4_safety.png`, plus 1–2 examples from `05_AI_Safety/safety_report.md`
- Key point: a better score is not automatically a safer model ("too long" outputs: 0.7% baseline → **12.1%** DPO → 1.7% DPO+SFT; repetition: 1.0% → **6.2%** → 1.1%)

### 13. AI safety: the bigger picture
- Fluent-but-wrong is the danger; numbers and negation
- Dialects, scripts, community consent and credit
- Checklist from `05_AI_Safety/AI_Safety_Notes.md`, section 6

### 14. Live demo
- Gradio link (step 6): type Telugu, see both models side by side
- Backup: screenshots, in case the internet fails

### 15. Plan for Telugu → Gondi/Kolami, and what I learned
- Pipeline: parallel + textbook templates → small model → speakers compare (2–3 per pair) → DPO/KTO → test per dialect → repeat
- First 2 weeks: 200 preference pairs from speakers, one DPO round, human evaluation
- What I learned: one line each on MT, synthetic data, RLHF, safety

---

## Questions to prepare for

| Likely question | Short answer |
|---|---|
| Why Telugu → English and not Gondi? | No Gondi data yet; the code switches with one folder change (see `02_Small_MT_Model/README.md`) |
| Why train from scratch rather than fine-tune NLLB? | The brief asked for a small model with limited parameters; from-scratch also shows I understand every part |
| Is chrF a good stand-in for humans? | Only partly: it can be gamed (length), which is exactly why the real project needs speakers |
| Why DPO instead of PPO? | Stable, 2 models not 4, few settings; fits a small team |
| How many speakers and pairs do we need? | 2–3 per pair; a few hundred pairs to see an effect (Material Day 4, budget table) |
| What was the hardest part? | Be honest: pick one real difficulty you hit |
