def get_vocab(dataset_path):
    """get_vocab(dataset_path) returns vocab, length of vocan from the provided dataset"""
    with open(dataset_path, 'r') as f:
        text = f.read()
    vocab = sorted(set(text))
    return vocab, len(vocab)