# Validation Guide

Before publishing the project:

1. Run `pytest`.
2. Download the official AI4I dataset.
3. Train without `--demo-data`.
4. Review `reports/binary_model_comparison.csv`.
5. Review `reports/failure_type_model_comparison.csv`.
6. Inspect both confusion matrices.
7. Check rare-class precision and recall.
8. Test the API with normal and extreme valid readings.
9. Run the drift demo and open the HTML report.
10. Add only reproducible test metrics to the README.

## Leakage checks

- `Machine failure` is never used as an input.
- Individual failure flags are never used as model inputs.
- UDI and Product ID are excluded.
- Feature engineering is fitted inside the model pipeline.
- Model selection uses validation data; final metrics use held-out test data.

## Production extensions

- Time-aware validation on real timestamped data
- Probability calibration
- Threshold optimization using maintenance costs
- Model registry and staged promotion
- Scheduled drift checks
- Monitoring of prediction quality after labels arrive
