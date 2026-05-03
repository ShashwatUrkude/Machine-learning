# Modeling Approach

## Objective

Predict presence of mineralization (Cu_presence / Au_presence) using raster-derived features.

---

## Features

* Multi-band raster values (BP1–BP17)
* Log-transformed trace elements

---

## Models

### Random Forest

* Robust baseline
* Handles non-linear relationships
* Less prone to overfitting

### XGBoost

* Boosted decision trees
* Captures sharper feature interactions
* Higher variance

---

## Training Strategy

* Train/Validation split
* Class imbalance handled implicitly
* Evaluation on unseen spatial regions

---

## Ensemble

Final prediction is:
Prediction = (RF + XGB) / 2

This improves stability and reduces variance.
