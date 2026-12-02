import re

import pandas as pd

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
URL_FRAGMENTS_PATTERN = re.compile(r"\b(?:https?|www|href|src|img|com)\b")
MENTION_PATTERN = re.compile(r"@\w+")
APOSTROPHE_PATTERN = re.compile(r"['’]")
PUNCT_DIGITS_PATTERN = re.compile(r"[^a-z\s]")
SPACES_PATTERN = re.compile(r"\s+")


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = URL_PATTERN.sub(" ", text)
    text = URL_FRAGMENTS_PATTERN.sub(" ", text)
    text = MENTION_PATTERN.sub(" ", text)
    text = APOSTROPHE_PATTERN.sub("", text)
    text = PUNCT_DIGITS_PATTERN.sub(" ", text)
    text = SPACES_PATTERN.sub(" ", text).strip()
    return text


def drop_bad_rows(df, num_classes=6):
    report = {"initial": len(df)}

    before = len(df)
    df = df.dropna(subset=["text", "label"])
    report["missing"] = before - len(df)

    before = len(df)
    df = df[df["text"].str.strip() != ""]
    report["empty"] = before - len(df)

    before = len(df)
    df = df[df["label"].between(0, num_classes - 1)]
    report["invalid_label"] = before - len(df)

    before = len(df)
    df = df.drop_duplicates(subset=["text", "label"])
    report["duplicates"] = before - len(df)

    before = len(df)
    conflicting = df.groupby("text")["label"].transform("nunique") > 1
    df = df[~conflicting]
    report["conflicting_labels"] = before - len(df)

    report["final"] = len(df)
    return df.reset_index(drop=True), report


def remove_overlap(df, reference_texts):
    mask = df["text"].isin(set(reference_texts))
    return df[~mask].reset_index(drop=True), int(mask.sum())


def add_clean_text(df):
    df = df.copy()
    df["text_clean"] = df["text"].map(clean_text)
    before = len(df)
    df = df[df["text_clean"] != ""].reset_index(drop=True)
    return df, before - len(df)
