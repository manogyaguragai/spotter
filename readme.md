# Freight rate prediction

Predicts the posted rate for freight loads in November and December 2025, using loads from January to October 2025.

## Results

I tested the models by training on January to August and predicting September and October. This matches the real task, which is predicting two months ahead.

| Model | MAE | MAPE | Within 5% of real price |
|---|---|---|---|
| Baseline (median $/mile per truck type x miles) | $175.09 | 8.09% | 39.0% |
| LightGBM | $82.57 | 3.32% | 81.7% |
| XGBoost | $80.95 | 3.29% | 82.6% |
| Random forest (final) | $55.27 | 2.18% | 90.1% |

## How to run

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`src.pipeline` cleans the data, trains the final model on January to October, and writes two files:

- `validation_predictions.csv`: predictions for the 12,000 November and December loads
- `data/december_chart_inputs.csv`: predictions for the 31 December chart days

## Approach

- The validation loads all come after the training loads, so I split by time instead of at random.
- 677 prices (1.41%) formed separate clusters far from the rest in a price per mile histogram. I treated them as corrupted and removed them from training.
- Negative weights had normal sizes once the minus sign was dropped, so I took the absolute value.
- Missing weights were filled with the typical weight for the truck type, and missing market_index with the average for that day.
- The model predicts price per mile, which is then multiplied by distance.
- Random forest beat LightGBM and XGBoost on every metric. City names made no difference, so I left them out.

The notebook in `notebooks/assessment-exploration.ipynb` has the charts and the reasoning behind each step.

## Structure

```
data/            provided input files
notebooks/       exploration and model comparison
src/pipeline.py  clean, train, predict, save
score.py         provided scorer
```