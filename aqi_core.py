# Data loading, AQI calculation and model training (no user interface code).
# Reads like a Jupyter notebook: run top to bottom, then call predict().
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CITIES = ["Delhi", "Mumbai", "Chennai", "Kolkata", "Bangalore"]
POLLUTANTS = ["PM2.5", "PM10", "CO", "SO2", "NO2", "O3"]
UNITS = {"PM2.5": "µg/m³", "PM10": "µg/m³", "CO": "ppb", "SO2": "ppb", "NO2": "ppb", "O3": "ppb"}

# ppb -> dataset units (CO in mg/m³, others in µg/m³) at 25°C, 1 atm
PPB_TO_DATASET = {"PM2.5": 1.0, "PM10": 1.0, "CO": 28.01 / 24450.0,
                  "SO2": 64.06 / 24.45, "NO2": 46.01 / 24.45, "O3": 48.00 / 24.45}

# AQI.in readings (Nov 21, 2026), in display units
LIVE_PRESETS = {
    "Delhi":     {"PM2.5": 211.0, "PM10": 295.0, "CO": 3718.0, "SO2": 8.0,  "NO2": 27.0, "O3": 2.0},
    "Mumbai":    {"PM2.5": 110.0, "PM10": 143.0, "CO": 651.0,  "SO2": 4.0,  "NO2": 12.0, "O3": 20.0},
    "Chennai":   {"PM2.5": 103.0, "PM10": 134.0, "CO": 1397.0, "SO2": 33.0, "NO2": 5.0,  "O3": 6.0},
    "Kolkata":   {"PM2.5": 39.0,  "PM10": 50.0,  "CO": 1322.0, "SO2": 26.0, "NO2": 18.0, "O3": 7.0},
    "Bangalore": {"PM2.5": 88.0,  "PM10": 87.0,  "CO": 420.0,  "SO2": 6.0,  "NO2": 23.0, "O3": 8.0},
}

# CPCB sub-index breakpoints: (conc_low, conc_high, index_low, index_high)
BREAKPOINTS = {
    "PM2.5": [(0,30,0,50), (30,60,51,100), (60,90,101,200), (90,120,201,300), (120,250,301,400), (250,500,401,500)],
    "PM10":  [(0,50,0,50), (50,100,51,100), (100,250,101,200), (250,350,201,300), (350,430,301,400), (430,600,401,500)],
    "NO2":   [(0,40,0,50), (40,80,51,100), (80,180,101,200), (180,280,201,300), (280,400,301,400), (400,800,401,500)],
    "SO2":   [(0,40,0,50), (40,80,51,100), (80,380,101,200), (380,800,201,300), (800,1600,301,400), (1600,2000,401,500)],
    "CO":    [(0,1,0,50), (1,2,51,100), (2,10,101,200), (10,17,201,300), (17,34,301,400), (34,50,401,500)],
    "O3":    [(0,50,0,50), (50,100,51,100), (100,168,101,200), (168,208,201,300), (208,748,301,400), (748,1000,401,500)],
}

ADVICE = {
    "Good": "Minimal respiratory impact. Safe for all outdoor activities.",
    "Satisfactory": "Minor breathing discomfort to sensitive individuals.",
    "Moderate": "Breathing discomfort to people with asthma, lung, or heart disease.",
    "Poor": "Breathing discomfort to most people on prolonged exposure. Wear an N95 mask outdoors.",
    "Very Poor": "Respiratory illness on prolonged exposure. Avoid outdoor exertion; use air purifiers.",
    "Severe": "Affects healthy people and seriously impacts those with existing conditions. Stay indoors.",
}

def calc_subindex(val, breakpoints):
    for c_low, c_high, i_low, i_high in breakpoints:
        if val <= c_high:
            return i_low + (val - c_low) * (i_high - i_low) / (c_high - c_low)
    return 500.0

def get_bucket(aqi):
    for limit, name in [(50, "Good"), (100, "Satisfactory"), (200, "Moderate"), (300, "Poor"), (400, "Very Poor")]:
        if aqi <= limit:
            return name
    return "Severe"

# 1. Load the real CPCB data (Kaggle "Air Quality Data in India 2015–2020")
df = pd.read_csv(os.path.join(DATA_DIR, "city_day.csv"), parse_dates=["Date"])
df["City"] = df["City"].replace("Bengaluru", "Bangalore")
df = df[df["City"].isin(CITIES)].sort_values(["City", "Date"])

# 2. Fill gaps: keep days with a PM reading, interpolate gaps up to 7 days, then city median
df = df[df["PM2.5"].notna() | df["PM10"].notna()].copy()
for p in POLLUTANTS:
    df[p] = df.groupby("City")[p].transform(lambda s: s.interpolate(limit=7, limit_area="inside"))
    df[p] = df[p].fillna(df.groupby("City")[p].transform("median"))
df = df.dropna(subset=POLLUTANTS).reset_index(drop=True)

# 3. CPCB AQI = highest of the six sub-indices
df["AQI_calc"] = np.max([df[p].apply(calc_subindex, args=(BREAKPOINTS[p],)) for p in POLLUTANTS], axis=0).round(1)
df["Bucket_calc"] = df["AQI_calc"].apply(get_bucket)

# 4. Features = 6 pollutants + one-hot city; 80/20 split
X = pd.concat([df[POLLUTANTS], pd.get_dummies(df["City"], prefix="City", dtype=int)], axis=1)
FEATURES = list(X.columns)
X_train, X_test, y_train, y_test, c_train, c_test = train_test_split(
    X, df["AQI_calc"], df["Bucket_calc"], test_size=0.2, random_state=42)

# 5. Train the four models
lin_reg = LinearRegression().fit(X_train, y_train)
poly = PolynomialFeatures(degree=2)
poly_reg = LinearRegression().fit(poly.fit_transform(X_train), y_train)
dt_clf = DecisionTreeClassifier(max_depth=12, random_state=42).fit(X_train, c_train)
scaler = StandardScaler().fit(X_train)
knn_clf = KNeighborsClassifier(n_neighbors=7).fit(scaler.transform(X_train), c_train)

pred_test_poly = poly_reg.predict(poly.transform(X_test))
METRICS = {
    "Linear R²": f"{r2_score(y_test, lin_reg.predict(X_test)):.4f}  (MAE {mean_absolute_error(y_test, lin_reg.predict(X_test)):.2f})",
    "Polynomial R²": f"{r2_score(y_test, pred_test_poly):.4f}  (MAE {mean_absolute_error(y_test, pred_test_poly):.2f})",
    "Decision Tree accuracy": f"{accuracy_score(c_test, dt_clf.predict(X_test)) * 100:.2f}%",
    "KNN accuracy": f"{accuracy_score(c_test, knn_clf.predict(scaler.transform(X_test))) * 100:.2f}%",
}

def max_display(p):
    """Largest value seen in the data, in display units (for input limits)."""
    return round(df[p].max() / PPB_TO_DATASET[p], 1)

def historical_preset(city):
    """City's 2015–2020 average readings, in display units."""
    means = df[df["City"] == city][POLLUTANTS].mean()
    return {p: round(means[p] / PPB_TO_DATASET[p], 1) for p in POLLUTANTS}

def predict(city, readings):
    """readings: {pollutant: value in display units} -> dict of model outputs."""
    row = {c: 0.0 for c in FEATURES}
    for p in POLLUTANTS:
        row[p] = readings[p] * PPB_TO_DATASET[p]
    row[f"City_{city}"] = 1
    x = pd.DataFrame([row])[FEATURES]
    poly_aqi = float(np.clip(poly_reg.predict(poly.transform(x))[0], 0, 500))
    return {
        "poly_aqi": poly_aqi,
        "lin_aqi": float(np.clip(lin_reg.predict(x)[0], 0, 500)),
        "dt_bucket": dt_clf.predict(x)[0],
        "knn_bucket": knn_clf.predict(scaler.transform(x))[0],
        "city_avg_aqi": df[df["City"] == city]["AQI_calc"].mean(),
    }

if __name__ == "__main__":
    print(METRICS)
    print(predict("Delhi", LIVE_PRESETS["Delhi"]))
