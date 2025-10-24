import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "ticket_dataset.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(text: str) -> str:
    """Lower-case, strip noise, and normalise whitespace."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main() -> None:
    df = pd.read_csv(DATASET_PATH)
    print(f" Loaded {len(df)} tickets")
    print(f" Unique raw tickets: {df['ticket_text'].nunique()}")

    df["ticket_text"] = df["ticket_text"].astype(str).str.strip()
    df["cleaned_text"] = df["ticket_text"].apply(clean_text)

    before = len(df)
    df = df[df["cleaned_text"].str.len() > 0]
    df = df.drop_duplicates(subset="cleaned_text").reset_index(drop=True)
    after = len(df)

    print(f"\n After cleaning and deduplication: {after} tickets (removed {before - after})")

    label_encoder = LabelEncoder()
    df["encoded_label"] = label_encoder.fit_transform(df["team_label"])

    for idx, team in enumerate(label_encoder.classes_):
        count = int((df["encoded_label"] == idx).sum())
        print(f"  {team:15s} → {idx} ({count} samples)")

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["cleaned_text"].values,
        df["encoded_label"].values,
        test_size=0.2,
        random_state=42,
        stratify=df["encoded_label"].values,
    )

    print(f"\n Train/test split: {len(X_train_text)} train / {len(X_test_text)} test")

    max_words = 5000
    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train_text)

    train_sequences = tokenizer.texts_to_sequences(X_train_text)
    test_sequences = tokenizer.texts_to_sequences(X_test_text)

    train_lengths = [len(seq) for seq in train_sequences if len(seq) > 0]
    max_len = max(20, int(np.percentile(train_lengths, 95))) if train_lengths else 20
    max_len = min(max_len, 60)

    X_train = pad_sequences(
        train_sequences, maxlen=max_len, padding="post", truncating="post"
    )
    X_test = pad_sequences(
        test_sequences, maxlen=max_len, padding="post", truncating="post"
    )

    print(f"\n Sequence stats:")
    print(f"  Max length (95th percentile capped): {max_len}")
    print(f"  Training shape: {X_train.shape}")
    print(f"  Test shape:     {X_test.shape}")
    print(f"  Vocabulary size (full): {len(tokenizer.word_index)}")
    print(f"  Using top {max_words} tokens via num_words")

    np.save(MODELS_DIR / "X_train.npy", X_train)
    np.save(MODELS_DIR / "X_test.npy", X_test)
    np.save(MODELS_DIR / "y_train.npy", y_train)
    np.save(MODELS_DIR / "y_test.npy", y_test)

    with open(MODELS_DIR / "tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)

    with open(MODELS_DIR / "label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)

    config = {
        "max_words": max_words,
        "max_len": max_len,
        "num_classes": len(label_encoder.classes_),
        "tokenizer_vocab_size": len(tokenizer.word_index),
    }

    with open(MODELS_DIR / "config.pkl", "wb") as f:
        pickle.dump(config, f)

    print("\n Saved artifacts to 'models/' directory.")
    print("  - X_train.npy, X_test.npy, y_train.npy, y_test.npy")
    print("  - tokenizer.pkl, label_encoder.pkl, config.pkl")


if __name__ == "__main__":
    main()
