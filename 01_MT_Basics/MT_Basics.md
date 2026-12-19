# How machine translation works (in simple words)

## The big idea in one line

The model **reads** the whole Telugu sentence, then **writes** the English sentence one word at a time, each time looking back at the parts of the Telugu sentence that matter.

---

## 1. The journey of one sentence

```
"నేను బడికి వెళ్తున్నాను."
        │
        ▼  1. Tokenizer: cut into pieces
 [నేను] [బడి] [కి] [వెళ్తున్నాను] [.]
        │
        ▼  2. Turn each piece into numbers
 [ 0.2, -1.3, ... ]  [ ... ]  ...
        │
        ▼  3. Encoder: understand the whole sentence
 a "meaning" for every piece, using the whole sentence
        │
        ▼  4. Decoder: write the translation, one piece at a time
 "I" → "am" → "going" → "to" → "school" → "."
        │
        ▼  5. Join the pieces
"I am going to school."
```

The next sections explain each step.

---

## 2. Tokenizer: cutting sentences into pieces

A model can't read letters directly. First we cut sentences into **tokens** (pieces).

**Why not whole words?** Telugu has many word forms: బడి, బడికి, బడిలో, బడినుండి... If every form were a separate word, the list would be huge, and rare forms would never be learned.

**Why not single letters?** Sentences become very long and slow to process.

**The middle way: subwords.** Common words stay whole; rare words are split into common parts:

| Word | Tokens |
|---|---|
| school | `school` |
| బడికి | `బడి` + `కి` |
| unbelievable | `un` + `believ` + `able` |

Now the model learns `కి` ("to") once and can use it with any noun. This is very useful for Telugu and Gondi, which add many endings to words.

**In our project:** we use **SentencePiece** with 8,000 tokens, shared by Telugu and English.

---

## 3. Embeddings: tokens become numbers

Each token becomes a list of numbers called an **embedding** (256 numbers in our model).

Tokens with similar meanings end up with similar numbers. The model learns these numbers during training.

---

## 4. Encoder and decoder

The model has two halves:

| Part | Job | Example |
|---|---|---|
| **Encoder** | Reads the whole source sentence and understands it | A person reading the Telugu sentence carefully |
| **Decoder** | Writes the translation, one token at a time | The same person writing the English sentence word by word |

The decoder writes one token, then uses everything written so far to choose the next one:

```
Step 1: (start)            → "I"
Step 2: "I"                → "am"
Step 3: "I am"             → "going"
...
Last:   "I am going to school ." → (end)
```

---

## 5. Attention: looking at the right word

When the decoder writes "school", which Telugu word should it look at? **బడికి**.

**Attention** lets the model decide, at each step, **which source words to focus on**.

```
Writing "school"   →  looks mostly at  బడికి
Writing "going"    →  looks mostly at  వెళ్తున్నాను
Writing "I"        →  looks mostly at  నేను
```

**Example:** when you translate by hand, your eyes jump to the relevant word in the original. Attention is the model's eyes.

**Self-attention:** words also look at **other words in the same sentence**. For example, in "The bank of the river", "bank" looks at "river" to know it means a riverbank, not a money bank.

---

## 6. The Transformer

The **Transformer** (2017) is the design almost all modern translation models use. It's built from attention:

- The **encoder** is a stack of layers. Each layer does self-attention, then a small neural network.
- The **decoder** is a stack of layers. Each layer does self-attention over what's written so far, then attention over the source sentence, then a small neural network.
- **Positional encoding** tells the model the order of the words, because attention by itself doesn't know order.

**Our model:**

| Setting | Our value |
|---|---|
| Encoder layers | 3 |
| Decoder layers | 3 |
| Embedding size | 256 |
| Attention heads | 4 |
| Vocabulary | 8,000 tokens |
| **Total parameters** | **about 7.6 million** |

For comparison, Google's NLLB translation models have 600 million to 54 billion parameters. Ours is very small, as the professor asked.

---

## 7. How the model learns

1. Give it a Telugu sentence and the correct English translation.
2. At each position, the model guesses the next English token.
3. Measure how wrong the guess was (the **loss**).
4. Adjust the model's numbers slightly to make the correct token more likely.
5. Repeat for every sentence pair, many times (**epochs**).

This is the "copying" way from Day 1 of the RLHF notes.

---

## 8. Choosing words when translating

| Method | How | Used for |
|---|---|---|
| **Greedy** | Always pick the most likely next token | Normal translation (our default) |
| **Beam search** | Keep the 4–5 best partial translations, choose the best full one | Slightly better quality, slower |
| **Sampling** | Pick randomly, following the probabilities | Making several different translations (used in step 4, DPO) |

---

## 9. How we measure quality

We compare the model's translation with a correct (reference) translation.

| Score | What it counts | Good for |
|---|---|---|
| **BLEU** | Matching groups of whole words | Standard, everyone reports it |
| **chrF** | Matching groups of characters | Languages with many word endings (Telugu, Gondi), because బడికి and బడిలో still share characters |

Both go from 0 to 100; higher is better.

**Limits:**
- There are many correct translations, but we compare with only one.
- A translation can score well and still have the wrong meaning (like a missing "not").
- So scores must be checked with **human evaluation**, especially for Gondi.

---

## 10. Why Gondi and Kolami are hard

| Problem | Why it matters |
|---|---|
| Very little parallel data | Models need many thousands of sentence pairs |
| Big models don't know them | Ready-made AI models were not trained on Gondi or Kolami |
| Dialects | Gondi differs between regions (e.g. Nalgonda and Nizamabad) |
| Several scripts | Gondi can be written in Telugu script, Devanagari, or its own scripts |
| No automatic judges | Learned scores like COMET don't support Gondi |

This is why the project needs **synthetic data** (step 3) and **human feedback** (step 4).

---

## Quick quiz

**1. Why do we cut words into subword pieces?**
<details><summary>Answer</summary>So rare word forms can be built from common pieces. This matters for Telugu and Gondi, which add many endings to words.</details>

**2. What does the encoder do, and what does the decoder do?**
<details><summary>Answer</summary>The encoder reads and understands the source sentence. The decoder writes the translation one token at a time.</details>

**3. What does attention do?**
<details><summary>Answer</summary>It lets the model focus on the most relevant source words while writing each target word.</details>

**4. Why is chrF better than BLEU for Telugu?**
<details><summary>Answer</summary>It matches characters, so different forms of the same word (బడికి, బడిలో) still get partial credit.</details>

**5. How many parameters does our model have?**
<details><summary>Answer</summary>About 7.6 million.</details>
