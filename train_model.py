import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import joblib
import os

print("🌍 AeroSense ML — Disaster Risk Model Training")
print("=" * 50)

np.random.seed(42)
N = 5000

# ── Generate realistic India weather scenarios ──
def generate_dataset(n):
    data = []
    for _ in range(n):
        season = np.random.choice(["monsoon", "summer", "winter", "post_monsoon"], p=[0.3, 0.3, 0.2, 0.2])

        if season == "monsoon":
            temp        = np.random.uniform(24, 34)
            humidity    = np.random.uniform(70, 100)
            wind_speed  = np.random.uniform(10, 60)
            pressure    = np.random.uniform(990, 1010)
            rainfall    = np.random.uniform(50, 300)
            aqi         = np.random.randint(1, 4)
        elif season == "summer":
            temp        = np.random.uniform(35, 48)
            humidity    = np.random.uniform(10, 50)
            wind_speed  = np.random.uniform(5, 30)
            pressure    = np.random.uniform(995, 1015)
            rainfall    = np.random.uniform(0, 20)
            aqi         = np.random.randint(2, 5)
        elif season == "winter":
            temp        = np.random.uniform(5, 22)
            humidity    = np.random.uniform(40, 80)
            wind_speed  = np.random.uniform(5, 25)
            pressure    = np.random.uniform(1010, 1025)
            rainfall    = np.random.uniform(0, 30)
            aqi         = np.random.randint(3, 6)
        else:  # post_monsoon
            temp        = np.random.uniform(22, 35)
            humidity    = np.random.uniform(50, 85)
            wind_speed  = np.random.uniform(8, 45)
            pressure    = np.random.uniform(1000, 1018)
            rainfall    = np.random.uniform(5, 80)
            aqi         = np.random.randint(1, 5)

        # ── FLOOD RISK ──
        flood_score = 0
        if rainfall > 200: flood_score += 3
        elif rainfall > 100: flood_score += 2
        elif rainfall > 50: flood_score += 1
        if humidity > 90: flood_score += 1
        if pressure < 1000: flood_score += 1
        if season == "monsoon": flood_score += 1
        flood_risk = "Critical" if flood_score >= 5 else "High" if flood_score >= 3 else "Medium" if flood_score >= 1 else "Low"

        # ── CYCLONE RISK ──
        cyclone_score = 0
        if wind_speed > 50: cyclone_score += 3
        elif wind_speed > 35: cyclone_score += 2
        elif wind_speed > 20: cyclone_score += 1
        if pressure < 995: cyclone_score += 3
        elif pressure < 1005: cyclone_score += 1
        if humidity > 85: cyclone_score += 1
        if season in ["monsoon", "post_monsoon"]: cyclone_score += 1
        cyclone_risk = "Critical" if cyclone_score >= 6 else "High" if cyclone_score >= 4 else "Medium" if cyclone_score >= 2 else "Low"

        # ── HEATWAVE RISK ──
        heat_score = 0
        if temp >= 45: heat_score += 4
        elif temp >= 42: heat_score += 3
        elif temp >= 38: heat_score += 2
        elif temp >= 35: heat_score += 1
        if humidity < 20: heat_score += 1
        if season == "summer": heat_score += 1
        if wind_speed < 10: heat_score += 1
        heatwave_risk = "Critical" if heat_score >= 5 else "High" if heat_score >= 3 else "Medium" if heat_score >= 1 else "Low"

        # ── AIR QUALITY CRISIS ──
        aqi_score = 0
        if aqi >= 5: aqi_score += 4
        elif aqi >= 4: aqi_score += 3
        elif aqi >= 3: aqi_score += 2
        elif aqi >= 2: aqi_score += 1
        if humidity > 80: aqi_score += 1
        if wind_speed < 10: aqi_score += 1
        if season == "winter": aqi_score += 1
        aq_risk = "Critical" if aqi_score >= 5 else "High" if aqi_score >= 3 else "Medium" if aqi_score >= 1 else "Low"

        data.append({
            "temp": round(temp, 2),
            "humidity": round(humidity, 2),
            "wind_speed": round(wind_speed, 2),
            "pressure": round(pressure, 2),
            "rainfall": round(rainfall, 2),
            "aqi": aqi,
            "season": season,
            "flood_risk": flood_risk,
            "cyclone_risk": cyclone_risk,
            "heatwave_risk": heatwave_risk,
            "aq_risk": aq_risk,
        })
    return pd.DataFrame(data)

print("📊 Generating training data...")
df = generate_dataset(N)
print(f"✅ Generated {len(df)} samples")
print(df.head())

# Encode season
le_season = LabelEncoder()
df["season_enc"] = le_season.fit_transform(df["season"])

features = ["temp", "humidity", "wind_speed", "pressure", "rainfall", "aqi", "season_enc"]
targets  = ["flood_risk", "cyclone_risk", "heatwave_risk", "aq_risk"]

models    = {}
encoders  = {}

for target in targets:
    print(f"\n🤖 Training model for: {target}")
    le = LabelEncoder()
    y  = le.fit_transform(df[target])
    X  = df[features]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    clf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    models[target]   = clf
    encoders[target] = le

# Save everything
print("\n💾 Saving models...")
os.makedirs("models", exist_ok=True)
joblib.dump(models,    "models/disaster_models.pkl")
joblib.dump(encoders,  "models/label_encoders.pkl")
joblib.dump(le_season, "models/season_encoder.pkl")

print("✅ All models saved to /models/")
print("\n🚀 Training complete! Now run: python app.py")
