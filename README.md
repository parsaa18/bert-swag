# BERT-SWAG

An end-to-end NLP engineering project focused on:

1. Implementing and pretraining a small BERT model from scratch.
2. Fine-tuning pretrained BERT on the SWAG dataset.

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Tokenizers

## Project Structure

- `src/`: Source code
- `configs/`: Experiment configurations
- `data/`: Dataset storage
- `notebooks/`: Exploration and experiments
- `checkpoints/`: Model checkpoints
- `tests/`: Automated tests

## Development Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -e ".[dev]"
```

## Project Status

Currently setting up the training infrastructure.
