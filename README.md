# Pan-India AQI Forecaster

A small desktop app that estimates the **Air Quality Index (AQI)** of five Indian cities (Delhi, Mumbai, Chennai, Kolkata and Bangalore) from six pollutant readings. Four machine learning models are trained on real Central Pollution Control Board (CPCB) data from 2015 to 2020.

The interface is a plain Windows 95-style window built with Tkinter, which ships with Python, so nothing beyond the usual data science libraries is needed.

![AQI Forecaster showing Delhi's live readings](screenshots/app_delhi_live.png)

## Quick start

You need Python 3.9 or newer.

```bash
git clone https://github.com/SaatwikaSaini/aqi-forecaster.git
cd aqi-forecaster
pip install -r requirements.txt
python app.py
```

| System | Commands |
|---|---|
| Windows | `pip install -r requirements.txt`, then `py app.py` |
| macOS | `pip3 install -r requirements.txt`, then `python3 app.py` |
| Linux | Install Tkinter first (`sudo apt install python3-tk`), then as macOS |

The window opens after about 10 seconds, once the models have trained.

## Using the app

1. **Choose a city** from the dropdown.
2. **Choose a preset:**
   - **AQI.in live (Nov 2026)** loads real readings published on AQI.in.
   - **2015–2020 city average** loads that city's average readings from the dataset.
3. **Change any reading** in the six boxes. PM2.5 and PM10 are in µg/m³; CO, SO2, NO2 and O3 are in ppb, the units AQI.in shows.
4. Click **Predict**. The right-hand panel shows:
   - the AQI from both regression models and the category from both classifiers;
   - how far the AQI is from the city's 2015–2020 average;
   - the CPCB health advice for that category.
5. Use the tabs at the bottom to switch between the two charts.

## Output examples

### A clean day in Bangalore

With low readings typed in (PM2.5 15, PM10 25, CO 300, SO2 3, NO2 8, O3 15), every model agrees the air is **Good**:

![Bangalore with clean-day readings, predicted Good](screenshots/app_bangalore_clean_day.png)

### Mumbai's 2015–2020 average, with the city comparison chart

Mumbai's average readings come out as **Satisfactory**, within 1.3 points of its historical average AQI. The chart shows Delhi is far more polluted than the other four cities:

![Mumbai average readings and the city comparison chart](screenshots/app_mumbai_average_city_chart.png)

### Predictions for every preset

"True AQI" is the CPCB AQI calculated directly from the readings, for comparison with the models. Readings are in the app's units: PM2.5 and PM10 in µg/m³; CO, SO2, NO2 and O3 in ppb.

| Case | PM2.5 | PM10 | CO | SO2 | NO2 | O3 | True AQI | Polynomial | Linear | Decision Tree | KNN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Delhi, live | 211 | 295 | 3718 | 8 | 27 | 2 | 370 (Very Poor) | 391.7 | 370.5 | Very Poor | Very Poor |
| Mumbai, live | 110 | 143 | 651 | 4 | 12 | 20 | 267 (Poor) | 196.6 | 172.3 | Poor | Moderate |
| Chennai, live | 103 | 134 | 1397 | 33 | 5 | 6 | 244 (Poor) | 262.9 | 239.2 | Poor | Very Poor |
| Kolkata, live | 39 | 50 | 1322 | 26 | 18 | 7 | 85 (Satisfactory) | 152.9 | 138.5 | Satisfactory | Moderate |
| Bangalore, live | 88 | 87 | 420 | 6 | 23 | 8 | 193 (Moderate) | 153.9 | 147.8 | Moderate | Moderate |
| Delhi, 2015–20 average | 117.2 | 233 | 1726.6 | 6 | 27 | 26 | 291 (Poor) | 255.2 | 239.6 | Poor | Very Poor |
| Mumbai, 2015–20 average | 35.2 | 95.7 | 1072.9 | 5.6 | 13.5 | 16.7 | 96 (Satisfactory) | 98.6 | 97.1 | Satisfactory | Satisfactory |
| Chennai, 2015–20 average | 50.4 | 53 | 889.9 | 3 | 8.8 | 16.4 | 84 (Satisfactory) | 99.2 | 101.1 | Satisfactory | Satisfactory |
| Kolkata, 2015–20 average | 64.4 | 115.6 | 738.3 | 3.2 | 21.6 | 15.6 | 116 (Moderate) | 142.5 | 132.5 | Moderate | Moderate |
| Bangalore, 2015–20 average | 36.3 | 82.7 | 1453.1 | 2 | 15 | 16.8 | 84 (Satisfactory) | 100.4 | 100.5 | Satisfactory | Satisfactory |
| Bangalore, clean day | 15 | 25 | 300 | 3 | 8 | 15 | 29 (Good) | 26.7 | 51.9 | Good | Good |
| All readings zero | 0 | 0 | 0 | 0 | 0 | 0 | 0 (Good) | 0.0 | 26.6 | Good | Good |

The **Decision Tree** gives the correct category in all 12 cases. The regression models can be thrown off by unusual combinations: for Kolkata's live readings the polynomial model predicts 152.9 when the true AQI is 85.

## Model performance

Results on the 20% test set (1,474 city-days):

| Model | Predicts | Score |
|---|---|---|
| Linear Regression | AQI value | R² **0.9099**, MAE 20.89 |
| Polynomial Regression (degree 2) | AQI value | R² **0.9633**, MAE 13.42 |
| Decision Tree (depth 12) | AQI category | **99.39%** accuracy |
| KNN (k = 7, scaled features) | AQI category | **85.07%** accuracy |

![Actual vs predicted AQI for the first 50 test days](screenshots/actual_vs_predicted.png)

The polynomial model follows the actual AQI closely, including the spike near sample 23.

![Average PM2.5 and AQI by city](screenshots/city_comparison.png)

## How it works

```
city_day.csv ─► keep 5 cities ─► fill gaps ─► CPCB AQI ─► 80/20 split ─► train 4 models ─► Tkinter window
```

1. **Load:** read daily readings for the five cities (Bengaluru is renamed to Bangalore).
2. **Clean:** drop days with no PM2.5 or PM10 reading. Fill gaps of up to 7 days by interpolating within each city, and any remaining gaps with that city's median. This leaves **7,367 city-days**.
3. **Calculate AQI (CPCB method):** convert each pollutant to a 0–500 sub-index using the CPCB breakpoints; the AQI is the highest of the six. It is then grouped into Good, Satisfactory, Moderate, Poor, Very Poor or Severe.
4. **Features:** the six pollutants plus a one-hot column for each city, 11 features in all.
5. **Train:** an 80/20 train/test split (`random_state=42`), then the four models above.
6. **Predict:** the app converts ppb readings to CPCB units (CO in mg/m³, the others in µg/m³) and passes them to all four models.

## Project structure

```
aqi-forecaster/
├── app.py            Tkinter window: inputs, results and charts (98 lines)
├── aqi_core.py       Data cleaning, AQI calculation, model training and predict()
├── data/
│   └── city_day.csv  Daily CPCB readings, 2015–2020
├── screenshots/      Images used in this README
├── requirements.txt
└── README.md
```

`aqi_core.py` has no interface code and reads top to bottom like a Jupyter notebook. Running `python aqi_core.py` on its own prints the model scores and a sample prediction.

## Limitations

- **The scores are partly built in.** The AQI target is calculated from the same six pollutants the models use as inputs, so the models are learning a known formula. This is why the Decision Tree scores so highly.
- **It estimates today's AQI; it does not forecast.** There are no date or weather features, so it cannot predict future days.
- **Data ends in mid-2020.** The live presets are from November 2026, which is outside the training period.
- **Gaps are filled in.** Some readings, especially Chennai's PM10, are interpolated or set to the city median.

## Data source

[Air Quality Data in India (2015–2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) by Vopani on Kaggle, compiled from CPCB monitoring stations. Only `city_day.csv` is included here; the full dataset is about 290 MB.

## Built with

Python · pandas · NumPy · scikit-learn · Matplotlib · Tkinter
