import torch

def get_batch(split, train_data, test_data, block_size, batch_size, device):
  """get_batch(split, train_data, test_data, block_size, batch_size, device) returns a batch of data to work on"""
  data = train_data if split == "train" else test_data
  ix = torch.randint(len(data) - block_size, (batch_size,))
  x = torch.stack([data[i:i+block_size] for i in ix])
  y = torch.stack([data[i+1:block_size+1+i] for i in ix])

  x, y = x.to(device), y.to(device)
  return x,y