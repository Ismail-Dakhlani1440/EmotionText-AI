from datasets import load_dataset


def load_emotion_dataset(name="dair-ai/emotion"):
    dataset = load_dataset(name)
    return {split: dataset[split].to_pandas() for split in ["train", "validation", "test"]}


def add_emotion_names(df, labels):
    df = df.copy()
    df["emotion"] = df["label"].map(dict(enumerate(labels)))
    return df
