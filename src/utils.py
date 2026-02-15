import re
import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_WORDS = 10000
MAX_LEN = 200

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return text

def save_tokenizer(tokenizer, path="model/tokenizer.pkl"):
    with open(path, "wb") as f:
        pickle.dump(tokenizer, f)

def load_tokenizer(path="model/tokenizer.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)

def prepare_data(df, tokenizer, fit=False):
    df["review"] = df["review"].astype(str).apply(clean_text)

    if fit:
        tokenizer.fit_on_texts(df["review"])

    sequences = tokenizer.texts_to_sequences(df["review"])
    padded = pad_sequences(sequences, maxlen=MAX_LEN, padding="post")

    return padded
