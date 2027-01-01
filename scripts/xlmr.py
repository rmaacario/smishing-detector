"""Fine-tune XLM-R on each grouped fold and save raw scores for evaluate.py."""
import argparse
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from smishing.data import (
    ROOT, load_imc_portuguese, load_imc_spanish, load_moz, model_text, near_duplicate_groups,
)
from smishing.evaluation import make_folds, split_indices

MODEL = "xlm-roberta-base"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def batches(tokenizer, texts, order, size):
    for i in range(0, len(order), size):
        idx = order[i:i + size]
        yield idx, tokenizer([texts[j] for j in idx], padding=True, truncation=True, max_length=128,
                             return_tensors="pt").to(DEVICE)


def predict(model, tokenizer, texts):
    model.eval()
    scores = np.zeros(len(texts))
    with torch.no_grad():
        for idx, x in batches(tokenizer, texts, np.arange(len(texts)), 64):
            logits = model(**x).logits
            scores[idx] = (logits[:, 1] - logits[:, 0]).cpu().numpy()
    return scores


def train(texts, y, args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(texts) / args.batch))
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    weight = torch.tensor(len(y) / (2 * np.bincount(y)), dtype=torch.float, device=DEVICE)
    for _ in range(args.epochs):
        model.train()
        for idx, x in batches(tokenizer, texts, rng.permutation(len(texts)), args.batch):
            loss = torch.nn.functional.cross_entropy(model(**x).logits, torch.tensor(y[idx], device=DEVICE), weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=range(5))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--spanish", type=int, default=0, help="Spanish scams added to training")
    args = parser.parse_args()

    df, external = load_moz(), load_imc_portuguese()
    y = df.y.to_numpy()
    fold = make_folds(y, near_duplicate_groups(df.clean, 0.6))
    moz_text, outside_text = model_text(df.clean), model_text(external.clean)
    extra = model_text(load_imc_spanish(args.spanish, external).clean)
    out = ROOT / "data" / "scores"
    out.mkdir(parents=True, exist_ok=True)
    for k in args.folds:
        started = time.time()
        train_idx, validation, test = split_indices(fold, k)
        model, tokenizer = train(
            np.concatenate([moz_text[train_idx], extra]),
            np.concatenate([y[train_idx], np.ones(len(extra), dtype=int)]), args,
        )
        np.savez(
            out / f"xlmr_{args.spanish}_{k}.npz",
            moz=predict(model, tokenizer, moz_text),
            external=predict(model, tokenizer, outside_text),
        )
        print(f"fold {k}: {time.time() - started:.0f}s", flush=True)
        del model
        if DEVICE == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
