import pandas as pd
from transformers import BertTokenizer
from sklearn.model_selection import train_test_split


def load_data(path):
    df = pd.read_csv(path)

    # Rename columns
    df.rename(columns={
        "text": "review",
        "label": "sentiment"
    }, inplace=True)

    return df


def split_data(df):
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df["review"],
        df["sentiment"],
        test_size=0.2,
        random_state=42
    )

    train_texts = train_texts.reset_index(drop=True)
    val_texts = val_texts.reset_index(drop=True)
    train_labels = train_labels.reset_index(drop=True)
    val_labels = val_labels.reset_index(drop=True)

    return train_texts, val_texts, train_labels, val_labels


def tokenize_data(texts):
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    return tokenizer(
        list(texts),
        truncation=True,
        padding=True,
        max_length=256
    )