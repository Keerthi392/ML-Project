from flask import Flask, render_template, request
import pickle
import numpy as np
import webbrowser
import os

# =========================
# FILE PATHS
# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "../model/model.pkl")
encoder_path = os.path.join(BASE_DIR, "../model/encoders.pkl")

# =========================
# LOAD MODEL + ENCODERS
# =========================

model = pickle.load(open(model_path, "rb"))
encoders = pickle.load(open(encoder_path, "rb"))

# =========================
# FLASK APP
# =========================

app = Flask(__name__)

# =========================
# FEATURES + TARGET
# =========================

features = ["Outlook", "Temperature", "Humidity", "Wind"]
target = "PlayTennis"

# =========================
# HOME PAGE
# =========================

@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    confidence = None

    if request.method == "POST":

        user_input = []

        try:

            # Encode Inputs
            for feature in features:

                value = request.form.get(feature, "").strip()

                encoded = encoders[feature].transform([value])[0]

                user_input.append(encoded)

            # Convert to array
            user_input = np.array(user_input).reshape(1, -1)

            # Prediction
            prediction = model.predict(user_input)

            # Confidence
            proba = model.predict_proba(user_input)

            # Decode Result
            result = encoders[target].inverse_transform(prediction)[0]

            # Confidence %
            confidence = round(max(proba[0]) * 100, 2)

        except Exception as e:

            result = f"Error: {str(e)}"
            confidence = 0

    return render_template(
        "index.html",
        result=result,
        confidence=confidence
    )

# =========================
# RUN APP
# =========================

if __name__ == "__main__":

    webbrowser.open("http://127.0.0.1:5000")

    app.run(debug=True)