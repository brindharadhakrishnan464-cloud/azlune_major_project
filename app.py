from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)


stress_model = pickle.load(open("stress_model.pkl", "rb"))
loneliness_model = pickle.load(open("loneliness_model.pkl", "rb"))
sleep_model = pickle.load(open("sleep_model.pkl", "rb"))

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    
    features = np.array([[
        data["Age"],
        data["Daily_Screen_Time"],
        data["Social_Media_Time"],
        data["Phone_Unlocks"],
        data["Night_Usage"],
        data["Gaming_Time"],
        data["Study_Work_Time"],
        data["Calls_Per_Day"],
        data["Face_To_Face_Time"],
        data["Family_Time"],
        data["Outdoor_Activity"],
        data["Friends_Meet"]
    ]])

    # Stress Prediction
    stress_pred = int(stress_model.predict(features)[0])
    stress_prob = float(stress_model.predict_proba(features)[0][1])

    # Loneliness Prediction
    lonely_pred = int(loneliness_model.predict(features)[0])
    lonely_prob = float(loneliness_model.predict_proba(features)[0][1])

    # Sleep Prediction
    sleep_pred = int(sleep_model.predict(features)[0])
    sleep_prob = float(sleep_model.predict_proba(features)[0][1])

    return jsonify({
        "Stress_Prediction": stress_pred,
        "Stress_Probability": stress_prob,
        "Loneliness_Prediction": lonely_pred,
        "Loneliness_Probability": lonely_prob,
        "Sleep_Prediction": sleep_pred,
        "Sleep_Probability": sleep_prob
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)