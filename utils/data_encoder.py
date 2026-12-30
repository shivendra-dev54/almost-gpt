

def data_encoder(chars, str):
    ch_to_int = {ch:i for i,ch in enumerate(chars)}
    encoded_data = [ch_to_int[c] for c in str]
    return encoded_data