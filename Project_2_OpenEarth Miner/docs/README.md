# Mineral Prospectivity Mapping using Machine Learning

## Overview

This project builds a geospatial machine learning pipeline to predict mineral prospectivity (Copper & Gold) using raster-based features.

The system converts geological raster layers into structured features, trains ML models, and generates both ranked targets and full spatial prediction maps.

---

## Key Features

* Grid-based spatial aggregation
* Feature engineering from multi-band rasters
* Random Forest & XGBoost models
* Spatially-aware evaluation
* Full raster prediction (GeoTIFF output)
* QGIS visualization-ready outputs

---

## Pipeline

1. Raster Extraction → CSV
2. Grid Alignment
3. Feature Table Construction
4. Model Training
5. Ranking Inference (CSV)
6. Full Raster Prediction (GeoTIFF)

---

## Models Used

* Random Forest (baseline)
* XGBoost (boosted model)
* Ensemble (RF + XGB)

---

## Outputs

* `ranking.csv` → top prospective grid cells
* `rf_map.tif` → RF prediction
* `xgb_map.tif` → XGB prediction
* `ensemble_map.tif` → combined prediction

---

## How to Run

### Train

python src/modeling/train_model.py configs/copper.yaml

### Ranking

python src/inference/inference.py configs/copper.yaml

### Full Map

python src/inference/full_raster_inference.py configs/copper.yaml

---

## Tech Stack

* Python (pandas, numpy, sklearn, xgboost)
* Rasterio
* QGIS

---

## Conclusion

The model identifies spatially coherent zones of higher prospectivity with moderate confidence, demonstrating a complete geospatial ML workflow.
