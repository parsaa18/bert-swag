import argparse

from scripts.train_tokenizer import main as train_tokenizer
from scripts.preprocess_data import main as preprocess_data


def main():
    parser = argparse.ArgumentParser(
        prog="bert-swag",
        description="BERT pretraining and SWAG fine-tuning",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    subparsers.add_parser(
        "train-tokenizer",
        help="Train the BPE tokenizer",
    )

    subparsers.add_parser(
        "preprocess",
        help="Preprocess WikiText-2 for MLM training",
    )

    args = parser.parse_args()

    if args.command == "train-tokenizer":
        train_tokenizer()
    elif args.command == "preprocess":
        preprocess_data()


if __name__ == "__main__":
    main()
