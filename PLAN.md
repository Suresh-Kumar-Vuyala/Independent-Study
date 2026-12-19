# Plan: completing the professor's requirements

## What the professor asked for

1. Understand how machine translation works
2. Build a small working machine translation model with a limited number of parameters
3. Understand RLHF methods
4. Learn how to create synthetic data
5. Study AI safety
6. (If possible) deployment
7. **Final: a good presentation.** The professor decides after hearing it.

The goal is one connected story, not 5 separate topics:

> I built a small Telugu translation model → improved it with synthetic data → improved it again with preference training (DPO) → checked it for safety problems → (deployed a demo).

---

## Folder structure

```
Prof_Requirements/
├── PLAN.md                     ← this file
├── 01_MT_Basics/               notes: how MT works
├── 02_Small_MT_Model/          code + results: our small Transformer
├── 03_Synthetic_Data/          generators + experiment: does it help?
├── 04_RLHF_DPO/                DPO applied to our own MT model
├── 05_AI_Safety/               notes + safety checks on our model
├── 06_Deployment/              (optional) Gradio demo
└── 07_Presentation/            slides + speaker notes
```

---

## Step by step

### Step 1: Machine translation basics (folder 01), about 2 days

**What:** short, simple notes covering:
- How a translation model works: tokenization → encoder → decoder → output
- Attention and the Transformer, in plain words with diagrams
- How the model picks words (greedy vs beam search)
- How we measure quality: BLEU and chrF, and their limits
- Why low-resource languages like Gondi are hard

**How:** write `MT_Basics.md` in the same simple style as the Day 1–4 material.

**Output for the presentation:** 2–3 slides.

### Step 2: Build a small MT model (folder 02), about 4–5 days

**What:** a small Transformer (about 5–10 million parameters) trained from scratch.

**How:**
1. **Data:** use the Telugu–Gondi data if the professor can share it. If not, use a public pair with Telugu (for example English → Telugu), and keep the code ready to switch to Gondi later.
2. **Tokenizer:** train a SentencePiece tokenizer on our data.
3. **Model:** PyTorch `nn.Transformer`, small settings (3 encoder layers, 3 decoder layers, size 256).
4. **Train:** on Google Colab's free GPU, about 1–2 hours.
5. **Evaluate:** chrF and BLEU on a held-out test set (sacreBLEU), plus 10 example translations.
6. Save the parameter count, the training curve, and the scores.

**Output:** a working model, a notebook anyone can rerun, and a results table.

### Step 3: Synthetic data (folder 03), about 3 days

Done before RLHF, because more data comes before fine-tuning.

**What:** create extra training sentences and **measure** whether they help.

**How:** implement 2 methods:
1. **Dictionary + templates:** sentence patterns ("I am going to ___", "The ___ is big") filled with dictionary words, with the correct word forms (noun, verb, tense). This matches what the professor suggested: textbooks and dictionaries.
2. **Back-translation:** train a reverse model (target → Telugu), translate extra target-language sentences, and use them as new pairs.

**Experiment:** train the Step 2 model with and without synthetic data, then compare chrF.

**Output:** a results table comparing chrF with and without synthetic data.

### Step 4: RLHF / DPO on our own model (folder 04), about 3–4 days

**What:** use the RLHF material we already have, and apply DPO to **our** MT model.

**How:**
1. Copy the Day 1–4 notes and notebooks into this folder as background.
2. For each source sentence, let our model write 4–8 candidate translations.
3. **Simulated human feedback:** rank the candidates by chrF against the reference. Best = chosen, worst = rejected. Say clearly in the presentation that real Gondi speakers would do this ranking.
4. Train with DPO, written by hand in PyTorch (it fits our encoder–decoder model better than the TRL library does).
5. Compare chrF before and after DPO, and check for reward hacking (shorter outputs, copied source).

**Output:** "SFT model → + DPO" results, and the reward-hacking check.

### Step 5: AI safety (folder 05), about 2 days

**What:** notes plus real checks on our model.

**How:**
- **Notes:** hallucination, bias, reward hacking, dialect and script issues, high-stakes use (health, legal), community consent and data ownership.
- **Checks on our model:**
  - How often does it copy the source instead of translating?
  - How often is the output much shorter or longer than it should be (dropped or invented content)?
  - Does it repeat words?
  - How does it handle names and numbers?
- **A safety checklist** for the real Gondi project.

**Output:** a safety table with numbers from our model, and 2–3 slides.

### Step 6: Deployment (folder 06), optional, about 1 day

**What:** a simple web demo: type a sentence, get the translation.

**How:** Gradio app, hosted free on Hugging Face Spaces.

**Output:** a live link to show during the presentation.

### Step 7: Presentation (folder 07), about 2 days

About 15 slides, 15–20 minutes:

| # | Slide |
|---|---|
| 1 | Title and goal |
| 2 | The problem: Gondi and Kolami are low-resource |
| 3–4 | How MT works (Step 1) |
| 5–6 | Our small model: size, data, results (Step 2) |
| 7 | Synthetic data: methods and how much it helped (Step 3) |
| 8–10 | RLHF, PPO, DPO in simple words, plus our DPO results (Step 4) |
| 11 | Reward hacking demo (from the Day 2 toy experiment) |
| 12 | AI safety: checks on our model plus the checklist (Step 5) |
| 13 | Live demo (Step 6) |
| 14 | Proposed plan for the real Gondi project (from Day 4) |
| 15 | What I learned and next steps |

**Output:** slides plus speaker notes, then practise twice.

---

## Timeline (about 3 weeks)

| Week | Work |
|---|---|
| Week 1 | Step 1 (MT basics), Step 2 (small model) |
| Week 2 | Step 3 (synthetic data), Step 4 (DPO on our model) |
| Week 3 | Step 5 (safety), Step 6 (demo), Step 7 (presentation) |

---

## Questions to settle before starting

1. **Deadline:** when is the presentation? The timeline above can be squeezed or stretched.
2. **Data:** can the professor share the Telugu–Gondi sentence pairs? If not, which public pair do we use?
3. **Computer:** Google Colab's free GPU, or do you have a GPU of your own?
