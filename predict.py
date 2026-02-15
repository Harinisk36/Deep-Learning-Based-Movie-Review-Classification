import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from src.utils import prepare_data, load_tokenizer

model = load_model("D:/MovieReview/model/lstm_model.h5")
tokenizer = load_tokenizer()

df_test = pd.read_csv("D:/MovieReview/dataset/test_data.csv")

X_test = prepare_data(df_test, tokenizer)

pred = model.predict(X_test)
labels = np.argmax(pred, axis=1)

df_test["Predicted Sentiment"] = ["negative" if i == 0 else "positive" for i in labels]
print(df_test.head())
