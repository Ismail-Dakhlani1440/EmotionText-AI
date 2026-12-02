import json
from collections import Counter

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

PAD_TOKEN = "<PAD>"
PAD_ID = 0
OOV_ID = 1


def tokenize(text):
    return text.split()


def build_vocab(train_texts, vocab_size=10000, oov_token="<OOV>"):
    counts = Counter(word for text in train_texts for word in tokenize(text))
    vocab = {PAD_TOKEN: PAD_ID, oov_token: OOV_ID}
    for index, (word, _) in enumerate(counts.most_common(vocab_size - 2), start=2):
        vocab[word] = index
    return vocab


def texts_to_sequences(texts, vocab):
    return [[vocab.get(word, OOV_ID) for word in tokenize(text)] for text in texts]


def pad_sequences(sequences, max_len, padding="pre", truncating="post"):
    padded = np.zeros((len(sequences), max_len), dtype="int32")
    for i, seq in enumerate(sequences):
        seq = seq[:max_len] if truncating == "post" else seq[-max_len:]
        if not seq:
            continue
        if padding == "pre":
            padded[i, -len(seq):] = seq
        else:
            padded[i, :len(seq)] = seq
    return padded


def encode_texts(texts, vocab, max_len, padding="pre", truncating="post"):
    return pad_sequences(texts_to_sequences(texts, vocab), max_len, padding, truncating)


def one_hot_labels(labels, num_classes=6):
    return np.eye(num_classes, dtype="float32")[np.asarray(labels)]


def get_class_weights(train_labels):
    classes = np.unique(train_labels)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=np.asarray(train_labels))
    return {int(c): float(w) for c, w in zip(classes, weights)}


def save_vocab(vocab, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)


def load_vocab(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
