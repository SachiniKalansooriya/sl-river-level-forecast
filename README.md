# Sri Lanka River Level Forecast

Forecasts river water levels 6 and 12 hours ahead at 39 stations in
Sri Lanka, using an average of LightGBM and CatBoost.

## Online app
https://sl-river-forecast.streamlit.app/

## Dataset
Kaggle: https://www.kaggle.com/datasets/sachiniimalsha/sri-lanka-hourly-river-water-levels-2025-2026
Original source: Irrigation Department of Sri Lanka, accessed through
https://github.com/nuuuwan/lk_irrigation (Nuwan I. Senaratna)

## Run the app
```
git clone https://github.com/SachiniKalansooriya/sl-river-level-forecast.git
cd sl-river-level-forecast
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

## Train the model again (optional)
Download river_levels_hourly.csv from Kaggle into data/processed/, then:
```
python src/train.py
python src/evaluate.py
python src/make_app_data.py
```

## Results (average error, September to December 2026)
| Model | 6 hours | 12 hours |
|---|---|---|
| No change | 0.184 m | 0.272 m |
| Ridge | 0.176 m | 0.257 m |
| Ensemble | 0.140 m | 0.225 m |

## Limitations
- Does not know about coming rain, so it can miss sudden rises
- Trained on only about 9 months of data
- Student demo, not an official flood warning
