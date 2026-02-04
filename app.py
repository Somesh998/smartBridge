from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model and scaler
model = joblib.load("models/flood_model.pkl")
scaler = joblib.load("models/scaler.pkl")


@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None

    if request.method == "POST":

        features = [
            float(request.form["temp"]),
            float(request.form["humidity"]),
            float(request.form["cloud"]),
            float(request.form["annual"]),
            float(request.form["janfeb"]),
            float(request.form["marmay"]),
            float(request.form["junsep"]),
            float(request.form["octdec"]),
            float(request.form["avgjune"]),
            float(request.form["sub"])
        ]

        data = scaler.transform([features])

        pred = model.predict(data)[0]
        prob = model.predict_proba(data)[0][1] * 100

        if pred == 1:
            prediction = f"⚠️ Flood Risk Detected! ({prob:.2f}% chance)"
        else:
            prediction = f"✅ No Flood Risk ({100-prob:.2f}% safe)"

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)
