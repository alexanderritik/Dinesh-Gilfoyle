import torch
import torch.nn as nn
from torch.nn import functional as F


class Head(nn.Module):
    def __init__(self, head_size, embed_dim, context_len, dropout):
        super().__init__()
        self.key   = nn.Linear(embed_dim, head_size, bias=False)
        self.query = nn.Linear(embed_dim, head_size, bias=False)
        self.value = nn.Linear(embed_dim, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(context_len, context_len)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)

        weights = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        weights = weights.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)

        v = self.value(x)
        return weights @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size, embed_dim, context_len, dropout):
        super().__init__()
        self.heads      = nn.ModuleList([Head(head_size, embed_dim, context_len, dropout) for _ in range(num_heads)])
        self.projection = nn.Linear(head_size * num_heads, embed_dim)
        self.dropout    = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.projection(out))


class FeedForward(nn.Module):
    def __init__(self, embed_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.ReLU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, embed_dim, num_heads, context_len, dropout):
        super().__init__()
        head_size       = embed_dim // num_heads
        self.attention  = MultiHeadAttention(num_heads, head_size, embed_dim, context_len, dropout)
        self.feedforward= FeedForward(embed_dim, dropout)
        self.norm1      = nn.LayerNorm(embed_dim)
        self.norm2      = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feedforward(self.norm2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, context_len, dropout):
        super().__init__()
        self.context_len       = context_len
        self.token_embedding   = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding= nn.Embedding(context_len, embed_dim)
        self.blocks            = nn.Sequential(*[Block(embed_dim, num_heads, context_len, dropout) for _ in range(num_layers)])
        self.norm              = nn.LayerNorm(embed_dim)
        self.head              = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        device = idx.device

        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=device))
        x       = tok_emb + pos_emb
        x       = self.blocks(x)
        x       = self.norm(x)
        logits  = self.head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))

        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.context_len:]
            logits, _ = self(idx_cond)
            logits    = logits[:, -1, :] / temperature
            probs     = F.softmax(logits, dim=-1)
            next_idx  = torch.multinomial(probs, num_samples=1)
            idx       = torch.cat((idx, next_idx), dim=1)
        return idx


def get_model(vocab_size):
    return GPT(
        vocab_size    = vocab_size,
        embed_dim     = 128,
        num_heads     = 4,
        num_layers    = 4,
        context_len   = 256,
        dropout       = 0.3,
    )