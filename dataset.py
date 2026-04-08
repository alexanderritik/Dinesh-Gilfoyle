import os
import json
import numpy as np
from pathlib import Path


def load_text(path):
    return Path(path).read_text(encoding="utf-8")


def build_vocab(text):
    chars = sorted(set(text))
    stoi  = {ch: i for i, ch in enumerate(chars)}
    itos  = {i: ch for i, ch in enumerate(chars)}
    return chars, stoi, itos


def encode(text, stoi):
    return [stoi[ch] for ch in text]


def decode(indices, itos):
    return "".join([itos[i] for i in indices])


def save_vocab(chars, path):
    vocab = {"chars": chars, "vocab_size": len(chars)}
    Path(path).write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"vocab saved -> {path}  (vocab size: {len(chars)})")


def save_bin(data, path):
    arr = np.array(data, dtype=np.uint16)
    arr.tofile(path)
    print(f"saved -> {path}  ({len(arr)} tokens)")


def main():
    train_file = "chat/cleaned/chat_train.txt"
    out_dir    = Path("data")
    out_dir.mkdir(exist_ok=True)

    text = load_text(train_file)
    print(f"total characters: {len(text)}")

    chars, stoi, itos = build_vocab(text)
    print(f"unique characters: {len(chars)}")

    data = encode(text, stoi)

    split      = int(len(data) * 0.9)
    train_data = data[:split]
    val_data   = data[split:]

    print(f"train tokens: {len(train_data)}  val tokens: {len(val_data)}")

    save_bin(train_data, out_dir / "train.bin")
    save_bin(val_data,   out_dir / "val.bin")
    save_vocab(chars,    out_dir / "vocab.json")

    # sanity check - decode first 200 chars and print
    print("\nsample (first 200 chars decoded):")
    print(decode(train_data[:200], itos))


if __name__ == "__main__":
    main()