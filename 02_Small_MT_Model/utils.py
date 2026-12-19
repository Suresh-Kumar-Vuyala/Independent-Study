"""Helpers shared by every step: reading files, tokenizing, batching, loading models, translating."""
import json
import os
import sys

import sentencepiece as spm
import torch

from model import BOS, EOS, PAD, TranslationModel, generate

# Let Windows terminals print Telugu
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8")
    except Exception:
        pass


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def write_lines(path, lines):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line.replace("\n", " ") + "\n")


def save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def get_device(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_tokenizer(path):
    return spm.SentencePieceProcessor(model_file=path)


def encode(sp, sentences, max_len=128, add_bos=False):
    """List of strings -> list of id lists, each ending with EOS (and starting with BOS if asked)."""
    out = []
    for ids in sp.encode(sentences):
        ids = ids[: max_len - 2]
        out.append(([BOS] if add_bos else []) + ids + [EOS])
    return out


def pad_batch(seqs, device):
    width = max(len(s) for s in seqs)
    t = torch.full((len(seqs), width), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        t[i, : len(s)] = torch.tensor(s)
    return t.to(device)


def ids_to_text(sp, ids):
    """Strip BOS/EOS/PAD and detokenize."""
    clean = []
    for i in ids:
        if i == EOS:
            break
        if i not in (BOS, PAD):
            clean.append(int(i))
    return sp.decode(clean)


def save_checkpoint(path, model, extra):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"config": model.config, "state_dict": model.state_dict(), **extra}, path)


def load_checkpoint(path, device="auto"):
    device = get_device(device) if isinstance(device, str) else device
    ck = torch.load(path, map_location=device, weights_only=False)
    model = TranslationModel(**ck["config"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    # The tokenizer path is saved as an absolute path. If the folder moved (e.g. to Google Drive),
    # look for it next to the checkpoint instead.
    if not os.path.exists(ck.get("spm", "")):
        here = os.path.dirname(os.path.abspath(path))
        for cand in [os.path.join(here, "spm.model"), os.path.join(here, "..", "data", "spm.model"),
                     os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "spm.model")]:
            if os.path.exists(cand):
                ck["spm"] = cand
                break
    return model, ck


def translate(model, sp, sentences, batch_size=64, max_len=128, sample=False, temperature=1.0, top_k=0):
    """Translate a list of strings. Sorted by length internally for speed; returns in input order."""
    device = next(model.parameters()).device
    model.eval()
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    results = [None] * len(sentences)
    for start in range(0, len(order), batch_size):
        idx = order[start: start + batch_size]
        src = pad_batch(encode(sp, [sentences[i] for i in idx], max_len), device)
        out = generate(model, src, max_len=max_len, sample=sample, temperature=temperature, top_k=top_k)
        for j, i in enumerate(idx):
            results[i] = ids_to_text(sp, out[j].tolist())
    return results
