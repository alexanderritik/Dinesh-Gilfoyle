import json
import torch
from pathlib import Path
from model import GPT


device = "cuda" if torch.cuda.is_available() else "cpu"

your_name   = "Ritik Srivastava"
friend_name = "Mayank Maurya"

data_dir = Path("data")
ckpt     = Path("checkpoints/ckpt_best.pt")


def load_vocab():
    vocab = json.loads((data_dir / "vocab.json").read_text(encoding="utf-8"))
    chars = vocab["chars"]
    stoi  = {ch: i for i, ch in enumerate(chars)}
    itos  = {i: ch for i, ch in enumerate(chars)}
    return stoi, itos, vocab["vocab_size"]


def load_model(vocab_size):
    model = GPT(
        vocab_size  = vocab_size,
        embed_dim   = 128,
        num_heads   = 4,
        num_layers  = 4,
        context_len = 256,
        dropout     = 0.0,
    )
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device)
    model.eval()
    return model


def get_reply(model, history, stoi, itos, temperature=0.8):
    prompt  = history + f"\n{friend_name}:"
    prompt  = "".join([ch for ch in prompt if ch in stoi])
    encoded = [stoi[ch] for ch in prompt]
    idx     = torch.tensor([encoded], dtype=torch.long, device=device)

    with torch.no_grad():
        out = model.generate(idx, max_new_tokens=150, temperature=temperature)

    decoded  = "".join([itos[i] for i in out[0].tolist()])
    response = decoded[len(prompt):]

    # cut at next speaker turn
    if your_name in response:
        response = response[:response.index(your_name)]
    if friend_name in response:
        response = response[:response.index(friend_name)]

    return response.strip()


def main():
    stoi, itos, vocab_size = load_vocab()
    model = load_model(vocab_size)

    print(f"chatting as {friend_name}. type your message. ctrl+c to exit.\n")

    history = ""

    while True:
        try:
            user_input = input(f"{your_name}: ").strip()
        except KeyboardInterrupt:
            print("\nexiting.")
            break

        if not user_input:
            continue

        history += f"\n{your_name}: {user_input}"

        reply = get_reply(model, history.strip(), stoi, itos)
        history += f"\n{friend_name}: {reply}"

        print(f"{friend_name}: {reply}\n")

        # keep history within context window
        lines = history.strip().split("\n")
        if len(lines) > 20:
            history = "\n".join(lines[-20:])


if __name__ == "__main__":
    main()