from datasets import load_dataset


def load_data(name="dair-ai/emotion"):
    dataset = load_dataset(name)
    train = dataset["train"].to_pandas()
    val = dataset["validation"].to_pandas()
    test = dataset["test"].to_pandas()
    return train, val, test
