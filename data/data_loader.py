import torch

from utils.data_encoder import data_encoder

def data_loader(train_dataset_path, test_dataset_path, vocab):
    """this is the data loader"""
    with open(train_dataset_path, 'r') as f:
        train_data = f.read()
    with open(test_dataset_path, 'r') as f:
        test_data = f.read()

    train_data = torch.tensor(data_encoder(vocab, train_data), dtype=torch.long)
    test_data = torch.tensor(data_encoder(vocab, test_data), dtype=torch.long)
    return train_data, test_data