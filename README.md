# Pan-India AQI Forecaster

A desktop app that predicts the Air Quality Index (AQI) of five Indian cities (Delhi, Mumbai, Chennai, Kolkata, Bangalore) from six pollutant readings, using four machine learning models.

![Pan-India AQI Forecaster App](app.png)

## How to run

Requires Python 3.9 or newer. Tkinter, used for the window, comes with Python.

```bash
pip install -r requirements.txt
python app.py
```

On macOS use `pip3` and `python3`. On Windows, `py app.py` also works. On Linux, Tkinter may need installing first (`sudo apt install python3-tk`).

The window takes about 10 seconds to open while the models train.

## Files

| File | Purpose |
|---|---|
| `aqi_core.py` | Loads the data, calculates AQI, trains and scores the models. Runs top to bottom like a notebook; `python aqi_core.py` prints the scores. |
| `app.py` | The Windows 95-style window (Tkinter): inputs, predictions and charts. |
| `data/city_day.csv` | Daily pollutant readings, 2015–2020. |

## Method

1. Keep the five cities and days with at least one particulate (PM2.5 or PM10) reading.
2. Fill gaps of up to 7 days by interpolation within each city, then any remaining gaps with the city's median.
3. Calculate AQI with the CPCB method: a sub-index for each of PM2.5, PM10, NO2, SO2, CO and O3, and the AQI is the highest of the six.
4. Features: the six pollutants plus a one-hot city column. 80/20 train/test split (`random_state=42`).
5. Models: Linear Regression and Polynomial Regression (degree 2) predict the AQI value; a Decision Tree (depth 12) and KNN (k = 7) predict the AQI category.

The app accepts CO, SO2, NO2 and O3 in ppb (as shown on AQI.in) and converts them to the CPCB units before predicting.

## Results (test set)

| Model | Score |
|---|---|
| Linear Regression | R² 0.9099, MAE 20.89 |
| Polynomial Regression (degree 2) | R² 0.9633, MAE 13.42 |
| Decision Tree | 99.39% accuracy |
| KNN (k = 7) | 85.07% accuracy |

The scores are high partly because the AQI target is calculated from the same six pollutants the models use as inputs. The models estimate the current AQI; they do not forecast future days.

## Data

[Air Quality Data in India (2015–2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) by Vopani on Kaggle, from Central Pollution Control Board (CPCB) monitoring stations. Only `city_day.csv` is included here.
