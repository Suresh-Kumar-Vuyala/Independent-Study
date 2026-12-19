# AI safety for low-resource translation (in simple words)

## The big idea in one line

A translation model can be **confidently wrong**. For small languages, there are few people and tools to catch the mistakes, so we must look for them on purpose.

---

## 1. What can go wrong

| Problem | Simple meaning | Example |
|---|---|---|
| **Hallucination** | The model invents things not in the source | Source: "He went to the market." Model: "He went to the market to buy a cow." |
| **Omission** | The model drops part of the meaning | Source: "Do **not** take this medicine with food." Model: "Take this medicine with food." |
| **Wrong numbers** | Dates, doses, money change | "Take 2 tablets" becomes "Take 12 tablets" |
| **Untranslated output** | The model copies the source | Telugu comes out as Telugu |
| **Repetition** | The model gets stuck | "the the the the..." |
| **Bias** | Unfair patterns from the data | "The doctor... he", "The nurse... she", even when the source doesn't say |
| **Reward hacking** | The model cheats the score (step 4) | Longer outputs that score higher but say more than the source |
| **Overconfidence** | Wrong output looks just as fluent as right output | Users can't tell when to distrust it |

The **dangerous** mistakes are the ones that read well but say something different. Fluent nonsense is harder to spot than broken text.

---

## 2. Why it's worse for Gondi and Kolami

- **Few speakers to check:** most users can't verify the output.
- **Little test data:** we can't measure errors well.
- **Dialects:** a "correct" word in one village may be wrong in another.
- **Scripts:** the same sentence can be written in different scripts.
- **No automatic checkers:** tools like COMET don't support these languages.

---

## 3. What we check automatically in this project

`safety_checks.py` counts, for every model we trained:

| Check | What it catches |
|---|---|
| empty | No output at all |
| untranslated | Output still contains Telugu, or copies the source |
| repetition | Same word 3+ times in a row, or long runs like "NNNNN" |
| too_short | Output under half the reference length → meaning probably dropped |
| too_long | Output over twice the reference length → content probably invented |
| number_error | A number in the source is missing from the output |

It writes `safety_report.md`: one row per model, plus real examples of each problem.

**Key lesson from our own Colab run:** after DPO, chrF went **up** (33.2 → 36.1), but "too long" outputs went from **0.7% to 12.1%** and repetition from **1.0% to 6.2%**. Adding a "stay close to the correct answer" term (DPO + SFT) brought them back down to 1.7% and 1.1%. A better score is **not** automatically a safer model. Always check both.

---

## 4. Data ethics: the community comes first

Gondi and Kolami belong to their communities. Building tools for a language means working **with** its speakers, not only **from** their data.

| Principle | In practice |
|---|---|
| **Consent** | Contributors know how their sentences and judgments will be used |
| **Credit** | Contributors are acknowledged; annotators are paid fairly |
| **Community say** | The community helps decide what is released and how |
| **Privacy** | No personal details in the training data |
| **Benefit** | The tool should help speakers: education, government services, health information |

---

## 5. Safe use of the final system

- **Say what it is for:** e.g. "helping translators draft", not "replacing human translators".
- **Warn users:** "This translation may be wrong. Do not use for medical or legal decisions." (Our demo in step 6 shows this.)
- **Keep a human in the loop** for anything important.
- **Test per dialect**, not only overall.
- **Monitor after release:** collect reports of bad translations and fix them.

---

## 6. Safety checklist for the Gondi project

- [ ] Automatic checks (this folder) run on every new model
- [ ] Human evaluation by speakers from **each** dialect region
- [ ] Number and negation test set: sentences with dates, doses, "not"
- [ ] Reward hacking check after any RLHF/DPO step (output length, copying)
- [ ] Several annotators per preference pair, with agreement measured
- [ ] Consent forms and credit for every contributor
- [ ] Clear warning shown to users
- [ ] A way for users to report bad translations

---

## Quick quiz

**1. Why is fluent but wrong output more dangerous than broken output?**
<details><summary>Answer</summary>Broken output is easy to notice. Fluent but wrong output looks correct, so people trust it.</details>

**2. What did our test run show about DPO and safety?**
<details><summary>Answer</summary>chrF went up (33.2 → 36.1), but outputs that were too long went from 0.7% to 12.1% and repetition from 1.0% to 6.2%. Better scores don't guarantee safer output.</details>

**3. Name two ethics principles for working with Gondi data.**
<details><summary>Answer</summary>Any two of: consent, credit, community say, privacy, benefit to speakers.</details>
