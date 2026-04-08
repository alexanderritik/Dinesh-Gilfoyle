import json
import torch
from pathlib import Path
from model import GPT


device = "cuda" if torch.cuda.is_available() else "cpu"

data_dir = Path("data")
ckpt     = Path("checkpoints/ckpt_best.pt")


def load_vocab():
    vocab = json.loads((data_dir / "vocab.json").read_text(encoding="utf-8"))
    chars = vocab["chars"]
    stoi  = {ch: i for i, ch in enumerate(chars)}
    itos  = {i: ch for i, ch in enumerate(chars)}
    return chars, stoi, itos, vocab["vocab_size"]


def load_model(vocab_size):
    model = GPT(
        vocab_size    = vocab_size,
        embed_dim     = 128,
        num_heads     = 4,
        num_layers    = 4,
        context_len   = 256,
        dropout       = 0.3,
    )
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device)
    model.eval()
    return model


def generate(model, prompt, stoi, itos, max_new_tokens=200, temperature=0.8):
    # filter out characters not in vocab
    prompt  = "".join([ch for ch in prompt if ch in stoi])
    encoded = [stoi[ch] for ch in prompt]
    idx     = torch.tensor([encoded], dtype=torch.long, device=device)

    with torch.no_grad():
        out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature)

    decoded = "".join([itos[i] for i in out[0].tolist()])
    return decoded


def main():
    chars, stoi, itos, vocab_size = load_vocab()
    model = load_model(vocab_size)
    print(f"model loaded from {ckpt}\n")

    # replace these with actual speaker names from your chat
    friend_name = "Mayank Maurya"
    your_name = "Ritik Srivastava"

    test_prompts = [
        f"{your_name}: Sun be kaha hai ?\n{friend_name}:",
    ]

    for prompt in test_prompts:
        print(f"prompt  : {prompt}")
        output = generate(model, prompt, stoi, itos, max_new_tokens=150, temperature=0.8)
        # show only the part after the prompt
        response = output[len(prompt):]
        # cut at next speaker turn
        if your_name in response:
            response = response[:response.index(your_name)].strip()
        print(f"response: {response.strip()}")
        print("-" * 50)


if __name__ == "__main__":
    main()