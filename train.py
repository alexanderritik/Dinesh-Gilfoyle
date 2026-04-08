import os
import json
import numpy as np
import torch
from pathlib import Path
from model import GPT, get_model

def get_model_gpu(vocab_size):
    return GPT(
        vocab_size    = vocab_size,
        embed_dim     = 128,
        num_heads     = 4,
        num_layers    = 4,
        context_len   = 256,
        dropout       = 0.3,
    )

device      = 'cuda' if torch.cuda.is_available() else 'cpu'
batch_size  = 64
context_len = 256
max_steps   = 5000
eval_every  = 500
save_every  = 1000
lr          = 3e-4

data_dir  = Path("data")
ckpt_dir  = Path("checkpoints")
ckpt_dir.mkdir(exist_ok=True)


def load_data():
    train = np.frombuffer(( data_dir / "train.bin").read_bytes(), dtype=np.uint16).astype(np.int64)
    val   = np.frombuffer((data_dir / "val.bin").read_bytes(),   dtype=np.uint16).astype(np.int64)
    return torch.tensor(train), torch.tensor(val)


def get_batch(data):
    ix = torch.randint(len(data) - context_len, (batch_size,))
    x  = torch.stack([data[i:     i + context_len] for i in ix])
    y  = torch.stack([data[i + 1: i + context_len + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, eval_steps=100):
    model.eval()
    losses = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        total = 0
        for _ in range(eval_steps):
            x, y = get_batch(data)
            _, loss = model(x, y)
            total += loss.item()
        losses[split] = total / eval_steps
    model.train()
    return losses


def main():
    vocab = json.loads((data_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_size = vocab["vocab_size"]
    print(f"vocab size: {vocab_size}")

    train_data, val_data = load_data()
    print(f"train tokens: {len(train_data)}  val tokens: {len(val_data)}")

    model     = get_model_gpu(vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"model parameters: {total_params / 1e6:.2f}M")
    print("training started\n")

    best_val_loss = float("inf")

    for step in range(max_steps):
        x, y = get_batch(train_data)
        _, loss = model(x, y)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % eval_every == 0:
            losses = estimate_loss(model, train_data, val_data)
            print(f"step {step:5d}  train loss: {losses['train']:.4f}  val loss: {losses['val']:.4f}")

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                torch.save(model.state_dict(), ckpt_dir / "ckpt_best.pt")
                print(f"         best model saved (val loss: {best_val_loss:.4f})")

        if step % save_every == 0 and step > 0:
            torch.save(model.state_dict(), ckpt_dir / f"ckpt_{step}.pt")

    print("\ntraining done")
    print(f"best val loss: {best_val_loss:.4f}")
    print("best model saved at checkpoints/ckpt_best.pt")


if __name__ == "__main__":
    main()