import pandas as pd
from src.utils import prepare_data, save_tokenizer
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("D:/MovieReview/dataset/train_data.csv")

# Encode labels
le = LabelEncoder()
df["sentiment"] = le.fit_transform(df["sentiment"])
y = to_categorical(df["sentiment"])

# Tokenizer (FIT HERE ONLY)
tokenizer = Tokenizer(num_words=10000, oov_token="<OOV>")
X = prepare_data(df, tokenizer, fit=True)

# Save tokenizer
save_tokenizer(tokenizer)

# Build model
model = Sequential([
    Embedding(10000, 128, input_length=200),
    LSTM(128),
    Dropout(0.5),
    Dense(2, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(X, y, epochs=5, batch_size=64, validation_split=0.2)

model.save("model/lstm_model.h5")
print("✅ Model & tokenizer saved")
