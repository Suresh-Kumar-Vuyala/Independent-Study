"""A small Transformer translation model (encoder-decoder), written to be easy to read.

Default size: d_model=256, 3 encoder + 3 decoder layers, 8,000-token shared vocabulary
-> about 8 million parameters.
"""
import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", message="enable_nested_tensor is True")

# Special token ids (the tokenizer is trained with these ids, see prepare_data.py)
PAD, UNK, BOS, EOS = 0, 1, 2, 3


class PositionalEncoding(nn.Module):
    """Adds a fixed sine/cosine pattern so the model knows the order of the tokens."""

    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(1)]


class TranslationModel(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=4, num_layers=3, ff_dim=1024, dropout=0.1, max_len=512):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, d_model=d_model, nhead=nhead,
                           num_layers=num_layers, ff_dim=ff_dim, dropout=dropout, max_len=max_len)
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD)   # shared by both languages
        self.pos = PositionalEncoding(d_model, max_len)
        self.drop = nn.Dropout(dropout)
        self.transformer = nn.Transformer(
            d_model=d_model, nhead=nhead, num_encoder_layers=num_layers, num_decoder_layers=num_layers,
            dim_feedforward=ff_dim, dropout=dropout, batch_first=True, norm_first=True)
        self.out = nn.Linear(d_model, vocab_size, bias=False)
        self.out.weight = self.embed.weight                              # tie input and output embeddings
        nn.init.normal_(self.embed.weight, mean=0.0, std=d_model ** -0.5)  # small start, so first logits are sane
        with torch.no_grad():
            self.embed.weight[PAD].zero_()
        self.scale = math.sqrt(d_model)

    def embed_tokens(self, x):
        return self.drop(self.pos(self.embed(x) * self.scale))

    def encode(self, src):
        """src: (B, S) token ids -> memory (B, S, d), padding mask (B, S)"""
        src_pad = src == PAD
        memory = self.transformer.encoder(self.embed_tokens(src), src_key_padding_mask=src_pad)
        return memory, src_pad

    def decode(self, tgt_in, memory, src_pad):
        """tgt_in: (B, T) target tokens so far -> logits (B, T, vocab)"""
        T = tgt_in.size(1)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tgt_in.device), diagonal=1)
        h = self.transformer.decoder(
            self.embed_tokens(tgt_in), memory, tgt_mask=causal,
            tgt_key_padding_mask=tgt_in == PAD, memory_key_padding_mask=src_pad)
        return self.out(h)

    def forward(self, src, tgt_in):
        memory, src_pad = self.encode(src)
        return self.decode(tgt_in, memory, src_pad)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def sequence_logprob(model, src, tgt):
    """Sum of log-probabilities of each target sentence given its source.
    tgt includes BOS at the start and EOS at the end, padded with PAD. Returns (B,).
    Used by DPO (step 4)."""
    logits = model(src, tgt[:, :-1])
    logp = F.log_softmax(logits.float(), dim=-1)
    target = tgt[:, 1:]
    token_lp = logp.gather(2, target.unsqueeze(-1)).squeeze(-1)
    return (token_lp * (target != PAD)).sum(dim=1)


@torch.no_grad()
def generate(model, src, max_len=128, sample=False, temperature=1.0, top_k=0):
    """Translate a batch. Greedy by default; sample=True draws random translations
    (used in step 4 to make several candidates per sentence). Returns (B, T) ids starting with BOS."""
    memory, src_pad = model.encode(src)
    B = src.size(0)
    ys = torch.full((B, 1), BOS, dtype=torch.long, device=src.device)
    done = torch.zeros(B, dtype=torch.bool, device=src.device)
    for _ in range(max_len):
        logits = model.decode(ys, memory, src_pad)[:, -1].float()
        logits[:, PAD] = -float("inf")
        logits[:, BOS] = -float("inf")
        if sample:
            logits = logits / temperature
            if top_k > 0:
                kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, -float("inf"))
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1).squeeze(1)
        else:
            nxt = logits.argmax(dim=-1)
        nxt = nxt.masked_fill(done, PAD)
        ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
        done |= nxt == EOS
        if done.all():
            break
    return ys
