import torch
from data.get_batch import get_batch

@torch.no_grad()
def estimate_loss(model, eval_iters, train_data, test_data, block_size, batch_size, device):
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split, train_data, test_data, block_size, batch_size, device)
            logits, loss = model(X,Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out