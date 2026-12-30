from pathlib import Path

def split_data(dataset_path, output_dir):
    """split_data(dataset_path, output_dir) splits the data into train and test sets and return the train_dataset_path, test_dataset_path"""
    path = Path(dataset_path)
    out_dir = Path(output_dir)

    data = path.read_text(encoding="utf-8")
    split_idx = int(len(data) * 0.9)

    (out_dir / "train.txt").write_text(data[:split_idx], encoding="utf-8")
    (out_dir / "test.txt").write_text(data[split_idx:], encoding="utf-8")

    return f"{output_dir}/train.txt", f"{output_dir}/test.txt"

if __name__ == "__main___":
    dataset_path = "./data/raw/dataset.txt"
    output_dir = "./data/processed"
    split_data(
        dataset_path,
        output_dir
    )