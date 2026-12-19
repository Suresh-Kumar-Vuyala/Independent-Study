"""Train the small Transformer translation model.

Usage (Colab, full size):
  python train.py --out checkpoints/baseline.pt

Quick test on a laptop CPU:
  python train.py --max_train 5000 --epochs 2 --d_model 128 --out checkpoints/test.pt

Step 3 uses --extra to add synthetic pairs, and --reverse to train an English -> Telugu model.
"""
import argparse
import csv
import math
import os
import random
import time

import sacrebleu
import torch
import torch.nn.functional as F

from model import PAD, TranslationModel, count_parameters
from utils import encode, get_device, load_tokenizer, pad_batch, read_lines, save_checkpoint, translate


def load_pairs(data, split, reverse):
    te, en = read_lines(os.path.join(data, f"{split}.te")), read_lines(os.path.join(data, f"{split}.en"))
    assert len(te) == len(en), f"{split}: {len(te)} Telugu lines but {len(en)} English lines"
    return (en, te) if reverse else (te, en)


def make_batches(src_ids, tgt_ids, batch_size, shuffle=True):
    """Group sentences of similar length so batches have little padding."""
    order = sorted(range(len(src_ids)), key=lambda i: (len(src_ids[i]), random.random()))
    batches = [order[i: i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        random.shuffle(batches)
    return batches


def lr_at(step, d_model, warmup, scale):
    """Warm up, then decay with 1/sqrt(step): the schedule from 'Attention is all you need'."""
    step = max(step, 1)
    return scale * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


def evaluate(model, sp, src, ref, n, batch_size):
    hyp = translate(model, sp, src[:n], batch_size=batch_size)
    return (sacrebleu.corpus_chrf(hyp, [ref[:n]]).score, sacrebleu.corpus_bleu(hyp, [ref[:n]]).score, hyp)


@torch.no_grad()
def valid_loss(model, src_ids, tgt_ids, device, batch_size):
    model.eval()
    total, tokens = 0.0, 0
    for idx in make_batches(src_ids, tgt_ids, batch_size, shuffle=False):
        src = pad_batch([src_ids[i] for i in idx], device)
        tgt = pad_batch([tgt_ids[i] for i in idx], device)
        logits = model(src, tgt[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt[:, 1:].reshape(-1),
                               ignore_index=PAD, reduction="sum")
        total += loss.item()
        tokens += (tgt[:, 1:] != PAD).sum().item()
    return total / tokens


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--spm", default="data/spm.model")
    p.add_argument("--out", default="checkpoints/baseline.pt")
    p.add_argument("--reverse", action="store_true", help="train English -> Telugu instead")
    p.add_argument("--extra", nargs="*", default=[],
                   help="extra training pairs: path prefixes, e.g. ../03_Synthetic_Data/synthetic/templates "
                        "(reads PREFIX.te and PREFIX.en)")
    p.add_argument("--max_train", type=int, default=0, help="use only the first N real training pairs")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ff_dim", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--lr_scale", type=float, default=1.0)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--valid_n", type=int, default=500, help="sentences translated after each epoch to score chrF")
    p.add_argument("--patience", type=int, default=4, help="stop if chrF does not improve for this many epochs")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device(args.device)
    sp = load_tokenizer(args.spm)

    src, tgt = load_pairs(args.data, "train", args.reverse)
    if args.max_train:
        src, tgt = src[: args.max_train], tgt[: args.max_train]
    n_real = len(src)
    for prefix in args.extra:
        e_src, e_tgt = (read_lines(prefix + ".en"), read_lines(prefix + ".te")) if args.reverse else \
                       (read_lines(prefix + ".te"), read_lines(prefix + ".en"))
        src, tgt = src + e_src, tgt + e_tgt
        print(f"added {len(e_src):,} extra pairs from {prefix}")
    v_src, v_tgt = load_pairs(args.data, "valid", args.reverse)

    src_ids, tgt_ids = encode(sp, src), encode(sp, tgt, add_bos=True)
    v_src_ids, v_tgt_ids = encode(sp, v_src), encode(sp, v_tgt, add_bos=True)

    model = TranslationModel(sp.get_piece_size(), args.d_model, args.heads, args.layers, args.ff_dim,
                             args.dropout).to(device)
    print(f"direction: {'English -> Telugu' if args.reverse else 'Telugu -> English'}")
    print(f"training pairs: {len(src):,} ({n_real:,} real) | parameters: {count_parameters(model):,} | device: {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.01)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    log_path = os.path.splitext(args.out)[0] + "_log.csv"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "valid_loss", "valid_chrF", "valid_BLEU", "minutes"])

    step, best, bad_epochs, t0 = 0, -1.0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, tokens = 0.0, 0
        for idx in make_batches(src_ids, tgt_ids, args.batch_size):
            s = pad_batch([src_ids[i] for i in idx], device)
            t = pad_batch([tgt_ids[i] for i in idx], device)
            step += 1
            for g in opt.param_groups:
                g["lr"] = lr_at(step, args.d_model, args.warmup, args.lr_scale)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(s, t[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), t[:, 1:].reshape(-1),
                                       ignore_index=PAD, label_smoothing=args.label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            n_tok = (t[:, 1:] != PAD).sum().item()
            total += loss.item() * n_tok
            tokens += n_tok

        vl = valid_loss(model, v_src_ids, v_tgt_ids, device, args.batch_size)
        chrf, bleu, hyp = evaluate(model, sp, v_src, v_tgt, args.valid_n, args.batch_size)
        minutes = (time.time() - t0) / 60
        print(f"epoch {epoch:>2} | train loss {total / tokens:.3f} | valid loss {vl:.3f} | "
              f"chrF {chrf:5.1f} | BLEU {bleu:5.1f} | {minutes:5.1f} min")
        print(f"          example: {v_src[0][:60]}  ->  {hyp[0][:80]}")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, round(total / tokens, 4), round(vl, 4), round(chrf, 2), round(bleu, 2),
                                    round(minutes, 2)])
        if chrf > best:
            best, bad_epochs = chrf, 0
            save_checkpoint(args.out, model, {"spm": os.path.abspath(args.spm), "reverse": args.reverse,
                                              "epoch": epoch, "valid_chrF": chrf, "args": vars(args)})
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"no improvement for {args.patience} epochs: stopping")
                break
    print(f"best valid chrF {best:.1f}, saved to {args.out}; log: {log_path}")


if __name__ == "__main__":
    main()
