def data_decoder(vocab: list[str], arr):
    """data decoder to convert integer data to characters"""
    int_to_ch: dict[int, str] = {i:ch for i,ch in enumerate(vocab)}
    decoded_data = ''.join([int_to_ch[i] for i in arr])
    return decoded_data