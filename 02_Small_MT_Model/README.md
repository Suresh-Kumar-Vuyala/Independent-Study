# Step 2: A small translation model (Telugu → English)

A Transformer with about **7.6 million parameters**, trained from scratch on 100,000 Telugu–English sentence pairs from Samanantar (AI4Bharat).

## Files

| File | What it does |
|---|---|
| `prepare_data.py` | Downloads and cleans the data, splits it into train/valid/test/mono, trains the tokenizer |
| `model.py` | The Transformer model, plus functions to translate and to score a translation (used by DPO) |
| `utils.py` | Shared helpers: reading files, tokenizing, loading models, translating |
| `train.py` | Trains a model; logs loss and chrF after every epoch; keeps the best checkpoint |
| `evaluate.py` | Scores a model on the test set (BLEU, chrF) and saves its translations |
| `translate.py` | Translate your own sentences |
| `compare_results.py` | Prints a table of every model scored so far |

Steps 3–6 reuse `model.py` and `utils.py` from this folder.

## Run (on Colab, about 30 minutes)

```
python prepare_data.py
python train.py --out checkpoints/baseline.pt
python evaluate.py --ckpt checkpoints/baseline.pt --name baseline
python translate.py --ckpt checkpoints/baseline.pt "నేను బడికి వెళ్తున్నాను."
```

## Switching to Telugu → Gondi later

1. Put your files in a folder, one sentence per line: `train.te` and `train.en`, plus the same for `valid` and `test`. Use the Gondi text in the `.en` files: the code only uses `.en` as a name for "the target side".
2. `python prepare_data.py --out data_gondi --skip_download` (trains a new tokenizer)
3. `python train.py --data data_gondi --spm data_gondi/spm.model --out checkpoints/gondi.pt`

With little data, try a smaller model: `--d_model 128 --ff_dim 512`.

## Expected results

The `results/` folder gets filled when you run this on Colab. The model is small and the data is mixed quality (mined from the web), so expect usable translations for short, common sentences and mistakes on long or rare ones.
