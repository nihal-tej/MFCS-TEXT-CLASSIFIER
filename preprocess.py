import pandas as pd
import re
from collections import Counter
from sklearn.model_selection import train_test_split


STOP_WORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were",
    "to", "of", "in", "on", "at", "for", "and", "or",
    "but", "it", "this", "that", "i", "you", "he", "she",
    "we", "they", "me", "my", "your", "our", "their"
}


def load_dataset(file_path):
    df = pd.read_csv(file_path, encoding="latin-1")
    df = df.iloc[:, :2]
    df.columns = ["label", "message"]
    df = df.dropna()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["message"] = df["message"].astype(str)
    return df


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text):
    return re.findall(
        r"https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.\w+|[a-z]+(?:'[a-z]+)?|\d+",
        text
    )


def process_text(text, strategy="standard"):
    if strategy not in {
        "standard",
        "remove_numbers",
        "remove_stopwords"
    }:
        raise ValueError("Invalid preprocessing strategy")

    words = tokenize(clean_text(text))

    if strategy == "remove_numbers":
        words = [word for word in words if not word.isdigit()]

    elif strategy == "remove_stopwords":
        words = [word for word in words if word not in STOP_WORDS]

    return words


def build_vocabulary(messages, strategy="standard"):
    vocabulary = set()

    for message in messages:
        vocabulary.update(process_text(message, strategy))

    return sorted(vocabulary)


def transform(messages, vocabulary, strategy="standard"):
    word_to_index = {
        word: i for i, word in enumerate(vocabulary)
    }

    vectors = []

    for message in messages:
        words = process_text(message, strategy)
        word_counts = Counter(words)

        vector = [0] * len(vocabulary)

        for word, count in word_counts.items():
            if word in word_to_index:
                vector[word_to_index[word]] = count

        vectors.append(vector)

    return vectors


def split_dataset(df, test_size=0.2):
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"],
        df["label"],
        test_size=test_size,
        random_state=42,
        stratify=df["label"]
    )

    return X_train, X_test, y_train, y_test