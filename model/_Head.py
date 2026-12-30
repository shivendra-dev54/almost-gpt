import torch
import torch.nn as nn
import torch.nn.functional as F

class _Head(nn.Module):
    def __init__(self, head_size, n_embd, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # i/p shape --> (batch, time-step, channel)
        # o/p shape --> (batch, time-step, head_size)
        B, T, C = x.shape
        k = self.key(x)		# (B, T, hs)
        q = self.query(x)	# (B, T, hs)
        # compute attention score
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5	# (B,T,hs) @ (B,hs,T) --> (B,T,T)
        wei = wei.masked_fill(
            self.tril[:T, :T] == 0,
            float('-inf')
        )	# (B, T, T)
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out