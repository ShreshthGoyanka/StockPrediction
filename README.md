# Stock Prediction
 
A machine-learning project that forecasts a stock's closing price from historical market data. It pulls price history from Yahoo Finance, engineers 40+ technical-indicator features, and compares a feed-forward neural network against a stacked LSTM. A small Flask + JavaScript web app is included for running analyses from the browser.
 
> **Disclaimer:** This project is for educational purposes only. Nothing here is financial advice, and model output should not be used to make real trading or investment decisions.
 
---

## Known Issues & Roadmap
 
- [ ] `app.py` and `MLcode.py` are out of sync.
- [ ] `MLcode.py` runs everything at import time; wrap the pipeline in functions so it can be imported safely.
- [ ] The dense network uses same-day `Close` (and features derived from it) as input while predicting `Close`, which inflates its scores. Predict the *next* day's value instead.
- [ ] Add a naive baseline ("tomorrow = today") and report directional accuracy.
- [ ] Add walk-forward validation, early stopping, and fixed random seeds.
- [ ] Add `requirements.txt` version pins, a `.gitignore`, and a license.
- [ ] Show prediction charts in the web UI (Chart.js is already loaded).