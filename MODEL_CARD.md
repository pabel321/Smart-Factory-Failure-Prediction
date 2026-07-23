# Model Card

## Model purpose

This project predicts machine-failure probability and a likely failure category from six measurements in the AI4I 2020 dataset.

## Intended use

- Machine-learning portfolio demonstration
- Predictive-maintenance experimentation
- API, MLOps and monitoring practice

## Out-of-scope use

- Autonomous shutdown decisions
- Safety certification
- Replacement for maintenance engineers
- Deployment to a real factory without external validation

## Inputs

- Machine type: L, M or H
- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]

## Outputs

- Failure probability
- Binary warning using a configurable threshold
- Predicted failure type and confidence
- Optional local SHAP drivers

## Training approach

Binary candidates include Logistic Regression, Random Forest, Histogram Gradient Boosting and XGBoost. The validation winner is refit on training plus validation data. Failure-type candidates include balanced Logistic Regression and Random Forest.

## Metrics

The binary selection metric is average precision because failures are rare. The project also reports ROC-AUC, precision, recall, F1 and balanced accuracy. The multiclass task reports macro F1, weighted F1, accuracy and balanced accuracy.

## Risks and limitations

- Synthetic data can differ strongly from real equipment.
- Rare classes may have insufficient examples.
- SHAP explains model behavior, not physical causality.
- A fixed threshold does not encode business or safety costs.
- Data drift does not automatically mean model degradation.
- Predictions should be reviewed by qualified engineers.
