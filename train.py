import torch
import yaml
import pickle

from utils.get_lr import get_lr
from utils.estimate_loss import estimate_loss
from data import get_batch
from data import get_vocab
from data import data_loader
from model import GPTLanguageModel

def train():
    # IMPROVE: take this as an argument input
    dataset_path = "./data/raw/dataset.txt"
    output_dir = "./data/processed"

    vocab, vocab_len = get_vocab(dataset_path=dataset_path)

    # IMPROVE: add these to config instead
    train_dataset_path = "./data/processed/train.txt"
    test_dataset_path = "./data/processed/test.txt"
    train_data, test_data = data_loader(
        train_dataset_path=train_dataset_path,
        test_dataset_path=test_dataset_path,
        vocab=vocab
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\ndevice: {device}\n")

    with open("./config/training.yaml", 'r') as f:
        config = yaml.safe_load(f)

    max_lr = config["learning_rate"]["max_lr"]
    max_iters = config["training_params"]["max_iters"]
    eval_iters = config["training_params"]["eval_iters"]
    batch_size = config["training_params"]["batch_size"]
    block_size = config["training_params"]["block_size"]

    # model configurations
    with open("./config/model.py", 'r') as f:
        config = yaml.safe_load(f)
    n_embd = config["n_embd"]
    n_layer = config["n_layer"]
    n_head = config["n_head"]
    dropout = config["dropout"]

    # model
    model = GPTLanguageModel(
        vocab_size=vocab_len,
        n_embd=n_embd,
        block_size=block_size,
        n_head=n_head,
        n_layer=n_layer,
        dropout=dropout
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr)
    loss = torch.tensor([0])
    for iters in range(max_iters):
        # cosine decay to lr
        lr = get_lr(iters)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        if iters % eval_iters == 0:
            print(f"iteration: {iters}\tloss: {estimate_loss(
                eval_iters=eval_iters,
                train_data=train_data,
                test_data=test_data,
                block_size=block_size,
                batch_size=batch_size,
                model=model,
                device=device
            )}")
        xb, yb = get_batch(
            split="train",
            train_data=train_data,
            test_data=test_data,
            block_size=block_size,
            batch_size=batch_size,
            device=device
        )

        logits, loss = model.forward(xb,yb)
        if loss is None:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if loss is not None:
        print(loss.item())

    with open("./output/modelv01.pkl", 'wb') as f:
        pickle.dump(model, f)
        print("model saved...")