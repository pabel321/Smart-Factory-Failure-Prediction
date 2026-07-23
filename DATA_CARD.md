# Data Card

## Dataset

AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.

## Nature of the data

The dataset is synthetic but designed to reflect common industrial predictive-maintenance measurements. It includes 10,000 observations in the original release, machine type, temperature, rotational speed, torque, tool wear, a binary machine-failure field and individual failure flags.

## Targets used

### Binary target

`Machine failure`

### Derived multiclass target

The project derives a human-readable failure type from TWF, HDF, PWF, OSF and RNF flags. Rows with no active flag become `No Failure`; rows with multiple active flags become `Multiple Failure`.

## Data handling

The dataset is downloaded to `data/raw/ai4i2020.csv`. Raw data and trained artifacts are excluded from Git by default.

## Limitations

- Synthetic data cannot establish performance in a real facility.
- Class imbalance is substantial.
- Individual failure mechanisms may overlap.
- There are no timestamps, maintenance actions, costs or real equipment histories.
