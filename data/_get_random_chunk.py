import mmap
import random
import torch
from utils.data_encoder import data_encoder

def _get_random_chunk(split, batch_size, block_size, vocab, train_dataset_path, test_dataset_path):
    """returns a random chunk of data from train or test dataset files"""
    filename = train_dataset_path if split == "train" else test_dataset_path
    with open(filename, 'rb') as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            file_size = len(mm)
            start_pos = random.randint(0, (file_size - (batch_size * block_size)))
            mm.seek(start_pos)
            block = mm.read(block_size*batch_size-1)
            decoded_block = block.decode('utf-8', errors='ignore').replace('\r', '')
            data = torch.tensor(data_encoder(vocab, decoded_block), dtype=torch.long)
    return data