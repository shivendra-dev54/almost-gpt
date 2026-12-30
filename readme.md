# Almost-GPT2

A small, from-scratch character-level GPT-style language model implemented in PyTorch.  
The project trains a transformer decoder on a plain text corpus and generates new text character by character.

- Model: character-level GPT (token + positional embeddings, multi-head self-attention, feed-forward blocks)
- Training data: `data/raw/dataset.txt` (plain text)
- Saved artifact: `output/model.pkl` (pickled PyTorch model)

## Project structure

```text
.
├── config/
│   ├── model.yaml          # Model architecture hyperparameters
│   └── training.yaml       # Training hyperparameters / LR schedule
├── data/
│   ├── raw/dataset.txt     # Source corpus
│   ├── processed/          # Train/test splits (generated)
│   ├── get_vocab.py        # Builds character vocabulary
│   ├── split_data.py       # Splits raw text into train/test
│   ├── get_batch.py        # Samples random training batches
│   └── data_loader.py      # Loads/encodes train and test tensors
├── model/
│   ├── GPTLanguageModel.py # GPT model definition
│   ├── _Block.py           # Transformer block
│   ├── _Head.py            # Single attention head
│   ├── _MultiHeadAttention.py
│   └── _FeedForward.py
├── utils/
│   ├── data_encoder.py     # char -> int encoding
│   ├── data_decoder.py     # int -> char decoding
│   ├── get_lr.py           # cosine LR schedule with warmup
│   └── estimate_loss.py    # train/val loss estimation
├── train.py                # Training script
├── inference.py            # Text generation script
├── requirements.txt
└── output/model.pkl        # Trained model (if present)
```

## How it works

1. **Vocabulary**: `data/get_vocab.py` scans the dataset and builds a sorted list of unique characters.
2. **Encoding**: characters are mapped to integer IDs (`utils/data_encoder.py`).
3. **Batching**: `data/get_batch.py` samples random contiguous chunks of length `block_size`.
4. **Model**: `GPTLanguageModel` predicts the next character for each position using causal self-attention.
5. **Training**: `train.py` optimizes cross-entropy loss with AdamW and a warmup + cosine-decay learning rate.
6. **Generation**: `inference.py` (or `model.generate`) autoregressively samples next characters.

## Requirements

- Python 3.10+ (project was developed with a local `.venv`)
- PyTorch
- PyYAML

Install dependencies:

```bash
pip install -r requirements.txt
```

> Note: `requirements.txt` in this repo includes CUDA-specific packages. On CPU-only machines, installing a CPU build of PyTorch may be easier than using the full pinned list.

## Configuration

### `config/model.yaml`
Controls the transformer architecture:

```yaml
n_embd: 360
n_layer: 4
n_head: 6
dropout: 0.2
```

### `config/training.yaml`
Controls training:

```yaml
training_params:
  batch_size: 64
  block_size: 128
  max_iters: 10000
  eval_iters: 2500

learning_rate:
  max_lr: 3e-4
  min_lr: 3e-5
  warmup_iters: 500
```

## Training

Prepare a plain-text corpus at `data/raw/dataset.txt`, then run:

```bash
python train.py
```

What the training script does:
- builds the character vocabulary from the dataset
- loads train/test splits from `data/processed/`
- trains the GPT model using settings from `config/training.yaml` and `config/model.yaml`
- saves the trained model to `output/modelv01.pkl` (see note below)

### Important notes about `train.py`
- The script currently contains a small config-path bug: it reads `./config/model.py` instead of `./config/model.yaml`.
- It expects `data/processed/train.txt` and `data/processed/test.txt` to exist. You can generate them with:
  ```bash
  python -c "from data.split_data import split_data; split_data('./data/raw/dataset.txt', './data/processed')"
  ```
- The saved filename in `train.py` is `output/modelv01.pkl`, while this repo also includes `output/model.pkl`.

## Inference (text generation)

Use `inference.py` to generate text from a trained model:

```bash
python inference.py \
  --model ./output/model.pkl \
  --dataset ./data/raw/dataset.txt \
  --prompt "Once upon a time" \
  --max-new-tokens 300 \
  --device cpu
```

Arguments:
- `--model`: path to the pickled model (`.pkl`)
- `--dataset`: dataset used to rebuild the same character vocabulary
- `--prompt`: starting text (characters not in the vocab are filtered out)
- `--max-new-tokens`: number of characters to generate
- `--device`: `cpu` or `cuda`

Example:

```bash
python inference.py --prompt "ROMEO:" --max-new-tokens 200
```

## Model artifact

The repository does not includes a trained model file, but is available on [huggingface](https://huggingface.co/shivendra-d54/almost-gpt2)

