# Step 3: Synthetic data

Two ways to make extra training pairs, and an experiment to measure whether they help.

## Method 1: dictionary + templates (`make_template_data.py`)

The professor's suggestion: use textbooks (sentence patterns) and dictionaries (words, forms, parts of speech).

- 5 subjects (I, we, he, she, they) × 6 verbs (go, eat, drink, read, watch, buy) × 34 objects × 2 tenses × 3 time words
- Each verb has the correct Telugu ending for each person, gender and tense, e.g. వెళ్తున్నాను / వెళ్తోంది / వెళ్ళారు
- 1,020 sentences: 816 for training, 204 held out for testing

Example: `అతను నిన్న ఒక కథ చదివాడు.` = `He read a story yesterday.`

The Telugu forms were written for this exercise. **Have a Telugu speaker check `synthetic/templates.te`.**

## Method 2: back-translation (`back_translate.py`)

1. Train a reverse model (English → Telugu).
2. Translate 30,000 English sentences that have no Telugu partner.
3. Machine-made Telugu + real English = 30,000 new pairs.

For Gondi: monolingual Gondi text (stories, radio programmes, textbooks) + a Gondi → Telugu model gives new Telugu → Gondi pairs the same way.

## The experiment

Train four models and compare them on two test sets:

| Model | Training data |
|---|---|
| baseline | 100k real pairs (from step 2) |
| +templates | real + 816 template pairs (repeated 20 times so they're not drowned out) |
| +backtranslation | real + 30k back-translated pairs |
| +both | real + templates + back-translated |

Test sets: the normal **test** set (news and general text), and **templates_test** (simple everyday sentences in the template style, never seen in training).

**What to expect:** templates should help a lot on simple everyday sentences and barely change the general test set. Synthetic data helps most where it matches what you want to translate. Back-translation adds general variety and should help the general test set a little.

## Run (on Colab): see `RUN_IN_COLAB.ipynb` in the main folder, section "Step 3".
