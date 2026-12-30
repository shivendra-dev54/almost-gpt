def data_encoder(vocab: list[str], str):
    """data encoder to convert character level data to integers"""
    ch_to_int = {ch:i for i,ch in enumerate(vocab)}
    encoded_data = [ch_to_int[c] for c in str]
    return encoded_data