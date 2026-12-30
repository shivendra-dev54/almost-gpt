

def data_decoder(chars: list[str], arr):
    int_to_ch: dict[int, str] = {i:ch for i,ch in enumerate(chars)}
    decoded_data = ''.join([int_to_ch[i] for i in arr])
    return decoded_data