# Freight Rate Prediction

Predicts freight load rates (`posted_rate`) using a gradient-boosted 
tree model (scikit-learn HistGradientBoostingRegressor) trained on 
`train-test.csv`.

## How to run (Google Colab)

1. Open `freight_rate.ipynb` in Google Colab
2. Update the `folder` variable near the top to point to your own 
   Google Drive folder containing the data files
3. Run all cells in order (Runtime → Run all)

This will:
- Explore and clean the data
- Train the model and print holdout validation accuracy
- Generate `validation_predictions.csv` (12,000 predictions)
- Generate the completed `december_chart_inputs.csv`
- Run `score.py` to validate both files and produce the December chart

## Dependencies

See `requirements.txt`. Installed automatically in Colab, or locally with:

    pip install -r requirements.txt

## Approach summary

- **Split**: time-based (train Jan-Aug 2025, holdout Sep-Oct 2025) 
  rather than random, since the real validation set (Nov-Dec) is a 
  future, partly-unseen period, and 8 pickup cities in validation.csv 
  never appear in training.
- **Data-quality fixes**: negative weight values corrected with 
  absolute value; missing weight/market_index handled natively by 
  the model (no imputation needed).
- **Model**: HistGradientBoostingRegressor trained on log(posted_rate), 
  which balances accuracy across the wide price range ($57-$25,533).
- **Result**: holdout MAE ≈ $119 vs. a flat rate-per-mile baseline of 
  ≈ $291 (about 2.4x better).
- **Unseen cities**: latitude/longitude coordinates used instead of 
  city names, so the model generalizes to cities not seen in training.

## Files

- `freight_rate.ipynb` — full pipeline (explore, clean, train, predict, score)
- `explore.py`, `val_explore.py` — exploration scripts
- `score.py` — provided scorer/validator (unmodified)
- `validation_predictions.csv` — final submission predictions
- `december_chart_inputs.csv` — completed December predictions
- `scorer_results/` — output chart from score.py
