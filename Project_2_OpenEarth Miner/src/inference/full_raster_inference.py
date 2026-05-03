import numpy as np
import rasterio
import joblib
import yaml
from pathlib import Path
from rasterio.warp import reproject, Resampling


# LOAD CONFIG

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


# LOAD & ALIGN RASTERS

def load_rasters(raster_dir):

    raster_files = sorted(Path(raster_dir).glob("*.[tT][iI][fF]"))

    if len(raster_files) == 0:
        raise ValueError(f"No rasters found in {raster_dir}")

    print(f"Found {len(raster_files)} rasters")

    with rasterio.open(raster_files[0]) as ref:
        ref_array = ref.read(1)
        ref_meta = ref.meta.copy()
        ref_transform = ref.transform
        ref_crs = ref.crs

    arrays = []

    for f in raster_files:
        with rasterio.open(f) as src:

            dest = np.zeros_like(ref_array, dtype=np.float32)

            reproject(
                source=src.read(1),
                destination=dest,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=ref_transform,
                dst_crs=ref_crs,
                resampling=Resampling.bilinear
            )

            arrays.append(dest)
            print(f"Aligned: {f.name}")

    stack = np.stack(arrays, axis=-1)

    return stack, ref_meta


# PREDICTION FUNCTIONS

def predict_model(stack, model):

    H, W, B = stack.shape
    X = stack.reshape(-1, B)

    mask = np.any(np.isnan(X), axis=1)

    probs = np.zeros(X.shape[0])
    probs[~mask] = model.predict_proba(X[~mask])[:, 1]
    probs[mask] = np.nan

    return probs.reshape(H, W)


def ensemble(rf_map, xgb_map):
    return (rf_map + xgb_map) / 2


# SAVE

def save_geotiff(raster, meta, path):

    Path(path).parent.mkdir(parents=True, exist_ok=True)

    meta.update({
        "count": 1,
        "dtype": "float32"
    })

    with rasterio.open(path, "w", **meta) as dst:
        dst.write(raster.astype("float32"), 1)

    print(f"Saved: {path}")


# MAIN

def main(config_path):

    config = load_config(config_path)

    raster_dir = config["data"]["raster_dir"]
    model_dir = config["output"]["model_dir"]
    name = config["name"]

    print(f"\n=== Running inference for: {name} ===\n")

    print("Loading rasters...")
    stack, meta = load_rasters(raster_dir)

    print("\nLoading models...")
    rf = joblib.load(f"{model_dir}/rf.joblib")
    xgb = joblib.load(f"{model_dir}/xgb.joblib")

    print("\nPredicting RF...")
    rf_map = predict_model(stack, rf)

    print("Predicting XGB...")
    xgb_map = predict_model(stack, xgb)

    print("Creating ensemble...")
    ensemble_map = ensemble(rf_map, xgb_map)

    print("\nSaving outputs...")
    save_geotiff(rf_map, meta, f"outputs/{name}/rf_map.tif")
    save_geotiff(xgb_map, meta, f"outputs/{name}/xgb_map.tif")
    save_geotiff(ensemble_map, meta, f"outputs/{name}/ensemble_map.tif")

    print("\nDone.")


# CLI

if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise ValueError("Usage: python full_raster_inference.py <config.yaml>")

    main(sys.argv[1])