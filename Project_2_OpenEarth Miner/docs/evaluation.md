# Evaluation Strategy

## Metrics Used

### Precision

Measures correctness of predicted positives.

### AUC

Measures ranking quality.

### Precision@K

Evaluates top-ranked predictions (important for exploration).

---

## Results (Copper)

* Precision: ~0.65
* AUC: ~0.90
* P@10: 1.0
* P@20: 0.75
* P@50: 0.38

---

## Interpretation

* Strong performance in top-ranked zones
* Moderate global prediction confidence
* Suitable for prioritization tasks

---

## Limitation

* Model confidence is distributed (no sharp peaks)
* Data-driven limitations
