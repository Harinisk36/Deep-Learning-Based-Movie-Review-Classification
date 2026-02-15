from flask import Flask, request, render_template_string
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from src.utils import prepare_data, load_tokenizer

app = Flask(__name__)
model = load_model("D:/MovieReview/model/lstm_model.h5")
tokenizer = load_tokenizer()

HTML = """
<h2>Movie Review Sentiment</h2>
<form method="POST">
<textarea name="review" rows="4" cols="60"></textarea><br><br>
<button type="submit">Predict</button>
</form>
{% if result %}
<h3>{{ result }}</h3>
{% endif %}
"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        text = request.form["review"]
        df = pd.DataFrame({"review": [text]})

        X = prepare_data(df, tokenizer)
        pred = model.predict(X)
        label = np.argmax(pred)

        result = "Positive 😊" if label == 1 else "Negative 😞"

    return render_template_string(HTML, result=result)

if __name__ == "__main__":
    app.run(debug=True)
