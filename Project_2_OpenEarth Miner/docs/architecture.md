\# System Architecture



\## Overview



This project implements an end-to-end geospatial machine learning pipeline for mineral prospectivity mapping using raster-based inputs.



\---



\## Pipeline Components



\### 1. Data Ingestion



\* Input: Extracted raster values (CSV)

\* Source: Multi-band geological rasters



\---



\### 2. Data Processing



\#### Grid Alignment



\* Converts point data into grid cells

\* Assigns unique `grid\_id` using row/column indices



\#### Feature Aggregation



\* Aggregates raster values per grid cell

\* Creates structured feature table



\---



\### 3. Feature Engineering



\* Log transformation applied to trace elements

\* Ensures numerical stability and reduces skewness



\---



\### 4. Modeling



\* Random Forest (baseline model)

\* XGBoost (boosted model)

\* Optional ensemble (RF + XGB)



\---



\### 5. Evaluation



\* Train/validation split

\* Metrics: Precision, AUC, Precision@K



\---



\### 6. Inference



\#### Ranking Inference



\* Outputs ranked grid cells (`ranking.csv`)



\#### Full Raster Inference



\* Applies model to full raster grid

\* Outputs GeoTIFF maps



\---



\## Data Flow



Raster → CSV → Grid → Features → Model → Predictions → GeoTIFF / CSV



\---



\## Design Principles



\* Modular pipeline

\* Config-driven execution

\* Reusable across minerals (Cu, Au)



