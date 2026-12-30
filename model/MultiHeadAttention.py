class _MultiHeadAttention(nn.Module):
    """multiple heads of self attention in parallel"""
    def __init__(self, n_head, head_size, n_embd):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(n_head)])
        self.proj = nn.Linear(head_size * n_head, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        # (B, T, features of all the heads) --after concat--> (B, T, F)
        out = self.dropout(self.proj(out))
        return out