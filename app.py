# Windows 95-style desktop front end for the AQI models. Run:  python3 app.py
import tkinter as tk
from tkinter import ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import aqi_core as core

GREY, NAVY, FONT = "#c0c0c0", "#000080", ("Microsoft Sans Serif", 11)

root = tk.Tk()
root.title("AQI Forecaster")
root.configure(bg=GREY)
root.option_add("*foreground", "black")         # black text even when macOS is in Dark Mode
style = ttk.Style()
style.theme_use("classic")                      # flat grey, 3D bevelled buttons
style.configure(".", background=GREY, font=FONT)
style.configure("TButton", padding=(14, 3))

# Title bar
tk.Label(root, text=" Pan-India AQI Forecaster  (CPCB data 2015–2020)", bg=NAVY, fg="white",
         font=(FONT[0], 12, "bold"), anchor="w").pack(fill="x")
body = ttk.Frame(root, padding=8)
body.pack(fill="both", expand=True)

# Left: inputs
inputs = ttk.LabelFrame(body, text="Sensor readings", padding=8)
inputs.grid(row=0, column=0, sticky="ns", padx=(0, 8))
city = tk.StringVar(value="Delhi")
preset = tk.StringVar(value="live")
values = {p: tk.DoubleVar() for p in core.POLLUTANTS}

ttk.Label(inputs, text="City:").grid(row=0, column=0, sticky="w")
ttk.Combobox(inputs, textvariable=city, values=core.CITIES, state="readonly", width=12).grid(row=0, column=1, sticky="w")
ttk.Radiobutton(inputs, text="AQI.in live (Nov 2026)", variable=preset, value="live").grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))
ttk.Radiobutton(inputs, text="2015–2020 city average", variable=preset, value="hist").grid(row=2, column=0, columnspan=2, sticky="w", pady=(0, 6))
for i, p in enumerate(core.POLLUTANTS):
    ttk.Label(inputs, text=f"{p} ({core.UNITS[p]}):").grid(row=3 + i, column=0, sticky="w", pady=2)
    ttk.Spinbox(inputs, textvariable=values[p], from_=0, to=core.max_display(p), increment=1, width=10).grid(row=3 + i, column=1, pady=2)
ttk.Button(inputs, text="Predict", command=lambda: predict()).grid(row=9, column=0, columnspan=2, pady=(10, 0))

# Right: results and model scores
results = ttk.LabelFrame(body, text="Prediction", padding=8)
results.grid(row=0, column=1, sticky="nsew")
out = {}
for i, name in enumerate(["Polynomial AQI", "Linear AQI", "Decision Tree", "KNN (k=7)", "vs city average"]):
    ttk.Label(results, text=name + ":").grid(row=i, column=0, sticky="w", pady=2)
    out[name] = tk.Label(results, width=18, anchor="w", bg="white", relief="sunken", bd=2, font=FONT)
    out[name].grid(row=i, column=1, sticky="w", pady=2)
advice = tk.Label(results, wraplength=330, justify="left", anchor="w", bg=GREY, font=FONT)
advice.grid(row=5, column=0, columnspan=2, sticky="w", pady=(8, 8))
scores = ttk.LabelFrame(results, text="Model scores (80/20 split)", padding=6)
scores.grid(row=6, column=0, columnspan=2, sticky="ew")
for i, (name, val) in enumerate(core.METRICS.items()):
    ttk.Label(scores, text=f"{name}:  {val}").grid(row=i, column=0, sticky="w")

# Bottom: two charts in tabs
tabs = ttk.Notebook(body)
tabs.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(8, 0))
fig1, ax1 = plt.subplots(figsize=(8, 2.6), dpi=80)
ax1.plot(core.y_test.values[:50], marker="o", label="Actual AQI")
ax1.plot(core.pred_test_poly[:50], marker="x", label="Predicted (Polynomial)")
ax1.set(title="Actual vs predicted AQI (first 50 test days)", xlabel="Test sample", ylabel="AQI")
ax1.legend(); ax1.grid(alpha=0.4); fig1.tight_layout()
fig2, ax2 = plt.subplots(figsize=(8, 2.6), dpi=80)
core.df.groupby("City")[["PM2.5", "AQI_calc"]].mean().sort_values("AQI_calc").plot.bar(ax=ax2, rot=0)
ax2.set(title="Average PM2.5 and AQI by city (2015–2020)", xlabel=""); ax2.legend(["PM2.5 (µg/m³)", "AQI"]); fig2.tight_layout()
for fig, label in [(fig1, "Actual vs predicted"), (fig2, "City comparison")]:
    frame = ttk.Frame(tabs)
    FigureCanvasTkAgg(fig, frame).get_tk_widget().pack(fill="both", expand=True)
    tabs.add(frame, text=label)

status = tk.Label(root, text=f" Ready.  Trained on {len(core.df):,} city-days.", anchor="w", bg=GREY, relief="sunken", bd=1, font=FONT)
status.pack(fill="x", side="bottom")

def load_preset(*_):
    readings = core.LIVE_PRESETS[city.get()] if preset.get() == "live" else core.historical_preset(city.get())
    for p in core.POLLUTANTS:
        values[p].set(min(readings[p], core.max_display(p)))
    predict()

def predict():
    try:
        readings = {p: float(values[p].get()) for p in core.POLLUTANTS}
    except (tk.TclError, ValueError):
        status.config(text=" Please enter numbers only.")
        return
    r = core.predict(city.get(), readings)
    out["Polynomial AQI"].config(text=f"{r['poly_aqi']:.1f}  ({core.get_bucket(r['poly_aqi'])})")
    out["Linear AQI"].config(text=f"{r['lin_aqi']:.1f}")
    out["Decision Tree"].config(text=r["dt_bucket"])
    out["KNN (k=7)"].config(text=r["knn_bucket"])
    out["vs city average"].config(text=f"{r['poly_aqi'] - r['city_avg_aqi']:+.1f}")
    advice.config(text=f"CPCB advice ({r['dt_bucket']}): {core.ADVICE[r['dt_bucket']]}")
    status.config(text=f" Predicted for {city.get()}.  Trained on {len(core.df):,} city-days.")

city.trace_add("write", load_preset)
preset.trace_add("write", load_preset)
load_preset()
root.mainloop()
