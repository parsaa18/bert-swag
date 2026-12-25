from datasets import DatasetDict, load_dataset


def load_wikitext() -> DatasetDict:
    return load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
    )
