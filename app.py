from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import requests
from datetime import datetime
import os   # ✅ ADDED (for deployment)

app = Flask(__name__)
CORS(app)

OW_API = "3eb9f7833ab61f790ef56eabc77c80d8"

# ── Load disaster models ──
print("Loading disaster models...")
dis_models    = joblib.load("models/disaster_models.pkl")
dis_encoders  = joblib.load("models/label_encoders.pkl")
dis_le_season = joblib.load("models/season_encoder.pkl")
print("Disaster models loaded!")

# ── Load advisory models ──
print("Loading advisory models...")
adv_models      = joblib.load("models/advisory_models.pkl")
adv_encoders    = joblib.load("models/advisory_encoders.pkl")
adv_le_season   = joblib.load("models/advisory_season_encoder.pkl")
adv_intelligence= joblib.load("models/advisory_intelligence.pkl")
print("Advisory models loaded!")

# ── Load crop model ──
try:
    crop_model    = joblib.load("models/crop_model.pkl")
    crop_encoder  = joblib.load("models/crop_encoder.pkl")
    crop_features = joblib.load("models/crop_features.pkl")
    print("Crop model loaded!")
except:
    crop_model = None
    print("Crop model not found — crop endpoint disabled")

print("All models ready!")

def get_season(month):
    if month in [6,7,8,9]:   return "monsoon"
    if month in [3,4,5]:     return "summer"
    if month in [11,12,1,2]: return "winter"
    return "post_monsoon"

def get_confidence(proba):
    return round(float(np.max(proba)) * 100, 1)

def fetch_weather(city):
    w_res = requests.get(
        f"https://api.openweathermap.org/data/2.5/weather?q={city},IN&appid={OW_API}&units=metric",
        timeout=8
    )
    w = w_res.json()
    if w.get("cod") != 200:
        raise ValueError(f"City '{city}' not found")

    lat, lon   = w["coord"]["lat"], w["coord"]["lon"]
    aqi_res    = requests.get(f"https://api.openweathermap.org/data/2.5/air_pollution?lat={lat}&lon={lon}&appid={OW_API}", timeout=8)
    aqi_data   = aqi_res.json()
    aqi        = aqi_data["list"][0]["main"]["aqi"] if aqi_res.ok else 2
    temp       = w["main"]["temp"]
    humidity   = w["main"]["humidity"]
    wind_speed = w["wind"]["speed"] * 3.6
    pressure   = w["main"]["pressure"]
    rainfall   = w.get("rain", {}).get("1h", 0) * 10
    visibility = w.get("visibility", 8000) / 1000
    month      = datetime.now().month
    season     = get_season(month)

    return {
        "name":        w["name"],
        "temp":        round(temp, 1),
        "humidity":    humidity,
        "wind_speed":  round(wind_speed, 1),
        "pressure":    pressure,
        "rainfall":    round(rainfall, 1),
        "visibility":  round(visibility, 1),
        "aqi":         aqi,
        "season":      season,
        "description": w["weather"][0]["description"],
    }

# ── DISASTER ──
@app.route("/predict", methods=["GET"])
def predict():
    city = request.args.get("city", "Mumbai")
    try:
        w          = fetch_weather(city)
        season_enc = dis_le_season.transform([w["season"]])[0]
        features   = np.array([[w["temp"], w["humidity"], w["wind_speed"], w["pressure"], w["rainfall"], w["aqi"], season_enc]])

        results = {}
        for target, key in [("flood_risk","flood"),("cyclone_risk","cyclone"),("heatwave_risk","heatwave"),("aq_risk","air_quality")]:
            clf   = dis_models[target]; le = dis_encoders[target]
            pred  = clf.predict(features)[0]
            proba = clf.predict_proba(features)[0]
            results[key] = {"risk": le.inverse_transform([pred])[0], "confidence": get_confidence(proba)}

        return jsonify({"city": w["name"], "weather": w, "predictions": results})

    except requests.exceptions.Timeout:
        return jsonify({"error": "Weather API timeout"}), 504
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── ADVISORY ──
@app.route("/advisory", methods=["GET"])
def advisory():
    city       = request.args.get("city", "Mumbai")
    occupation = request.args.get("occupation", "farmer")

    valid_occupations = ["farmer","civil","event","aviation","fitness","logistics","school","scientist"]
    if occupation not in valid_occupations:
        return jsonify({"error": f"Invalid occupation. Choose from: {valid_occupations}"}), 400

    try:
        w          = fetch_weather(city)
        season_enc = adv_le_season.transform([w["season"]])[0]
        visibility = w.get("visibility", 8.0)
        features   = np.array([[w["temp"], w["humidity"], w["wind_speed"], w["rainfall"], w["pressure"], visibility, season_enc]])

        clf        = adv_models[occupation]
        le         = adv_encoders[occupation]
        pred       = clf.predict(features)[0]
        proba      = clf.predict_proba(features)[0]
        condition  = le.inverse_transform([pred])[0]
        confidence = get_confidence(proba)

        occ_intelligence = adv_intelligence.get(occupation, {})
        advice_data      = occ_intelligence.get(condition, {
            "status": "ADVISORY — Current Conditions",
            "severity": "medium",
            "summary": "Analysis complete. Monitor conditions and proceed with standard protocols.",
            "details": "Current atmospheric parameters have been analyzed against historical patterns.",
            "actions": ["Follow standard operational protocols", "Monitor weather updates regularly"],
            "insight": "Conditions are within normal operational parameters."
        })

        return jsonify({
            "city": w["name"],
            "occupation": occupation,
            "condition": condition,
            "confidence": confidence,
            "weather": w,
            "advisory": advice_data,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── CROP ──
@app.route("/crop", methods=["POST"])
def crop():
    if not crop_model:
        return jsonify({"error": "Crop model not available"}), 503
    try:
        data = request.get_json()
        city = data.get("city", "Mumbai")
        w    = fetch_weather(city)

        feature_values = []
        for f in crop_features:
            if f == "N": feature_values.append(float(data.get("N", 50)))
            elif f == "P": feature_values.append(float(data.get("P", 50)))
            elif f == "K": feature_values.append(float(data.get("K", 50)))
            elif f == "temperature": feature_values.append(w["temp"])
            elif f == "humidity": feature_values.append(w["humidity"])
            elif f == "ph": feature_values.append(float(data.get("ph", 6.5)))
            elif f == "rainfall": feature_values.append(w["rainfall"] if w["rainfall"] > 0 else float(data.get("rainfall", 100)))

        features   = np.array([feature_values])
        pred       = crop_model.predict(features)[0]
        proba      = crop_model.predict_proba(features)[0]
        crop_name  = crop_encoder.inverse_transform([pred])[0]
        confidence = get_confidence(proba)

        top3_idx = np.argsort(proba)[-3:][::-1]
        top3 = [{"crop": crop_encoder.inverse_transform([i])[0], "confidence": round(float(proba[i])*100,1)} for i in top3_idx]

        return jsonify({
            "city": w["name"],
            "recommended_crop": crop_name,
            "confidence": confidence,
            "top_3": top3
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── HEALTH ──
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

# ── DEPLOY FIX (ONLY CHANGE) ──
if __name__ == "__main__":
    print("AeroSense ML API starting...")
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)