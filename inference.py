"""Text generation for the Almost-GPT2 character-level model."""

import argparse
import __main__
import pickle
from contextlib import contextmanager

import torch
import torch.nn.functional as F
import torch.serialization
import yaml

from data.get_vocab import get_vocab
from model import GPTLanguageModel
from model._Block import _Block
from model._FeedForward import _FeedForward
from model._Head import _Head
from model._MultiHeadAttention import _MultiHeadAttention
from utils.data_decoder import data_decoder
from utils.data_encoder import data_encoder


@contextmanager
def _legacy_pickle_compat():
    """Allow loading pickles saved from an interactive/__main__ session.

    `output/model.pkl` was created with `pickle.dump(model, f)` while the model
    classes lived in `__main__` and tensors were on CUDA. Alias the real classes
    into `__main__` and map CUDA storages to CPU when CUDA is unavailable.
    """
    aliases = {
        "GPTLanguageModel": GPTLanguageModel,
        "Block": _Block,
        "Head": _Head,
        "MultiHeadAttention": _MultiHeadAttention,
        "FeedForward": _FeedForward,
    }
    added = {name: getattr(__main__, name, None) for name in aliases}
    for name, cls in aliases.items():
        setattr(__main__, name, cls)

    orig_restore = torch.serialization.default_restore_location

    def restore(storage, location):
        if str(location).startswith("cuda") and not torch.cuda.is_available():
            location = "cpu"
        return orig_restore(storage, location)

    torch.serialization.default_restore_location = restore
    try:
        yield
    finally:
        torch.serialization.default_restore_location = orig_restore
        for name, prev in added.items():
            if prev is None:
                delattr(__main__, name)
            else:
                setattr(__main__, name, prev)


def load_configs(model_config_path: str, training_config_path: str):
    with open(model_config_path, "r") as f:
        model_cfg = yaml.safe_load(f)
    with open(training_config_path, "r") as f:
        train_cfg = yaml.safe_load(f)
    return model_cfg, train_cfg


def load_model(model_path: str, device: str) -> GPTLanguageModel:
    with _legacy_pickle_compat():
        with open(model_path, "rb") as f:
            model = pickle.load(f)
    model.to(device)
    model.eval()
    return model


def generate_text(
    model: GPTLanguageModel,
    prompt: str,
    vocab: list[str],
    block_size: int,
    max_new_tokens: int,
    device: str,
) -> str:
    known = set(vocab)
    filtered = "".join(ch for ch in prompt if ch in known)
    if not filtered:
        if prompt:
            raise ValueError(
                "Prompt contains no characters from the model vocabulary. "
                "Try a prompt using characters present in the training dataset."
            )
        filtered = vocab[0]

    idx = torch.tensor([data_encoder(vocab, filtered)], dtype=torch.long, device=device)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = model.forward(idx_cond, device=device)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

    return data_decoder(vocab, idx[0].tolist())


def main():
    parser = argparse.ArgumentParser(
        description="Generate text with a trained Almost-GPT2 character-level model."
    )
    parser.add_argument("--model", default="./output/model.pkl", help="Path to the pickled model.")
    parser.add_argument(
        "--dataset",
        default="./data/raw/dataset.txt",
        help="Dataset used to build the character vocabulary.",
    )
    parser.add_argument("--model-config", default="./config/model.yaml", help="Path to model config YAML.")
    parser.add_argument(
        "--training-config",
        default="./config/training.yaml",
        help="Path to training config YAML.",
    )
    parser.add_argument("--prompt", default="\n", help="Prompt text to start generation.")
    parser.add_argument("--max-new-tokens", type=int, default=300, help="Characters to generate.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Device for inference.")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available.")

    _, train_cfg = load_configs(args.model_config, args.training_config)
    block_size = train_cfg["training_params"]["block_size"]

    vocab, _ = get_vocab(dataset_path=args.dataset)
    model = load_model(args.model, device=args.device)

    print(
        generate_text(
            model=model,
            prompt=args.prompt,
            vocab=vocab,
            block_size=block_size,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
        )
    )


if __name__ == "__main__":
    main()
