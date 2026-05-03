import pandas as pd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy.interpolate import griddata


# CONFIG (IMPORTANT — use your raster info)

X_MIN = 373611.8958
Y_MAX = 2792422.5064
PIXEL_SIZE = 100  # 100m


# EXTRACT ROW / COL

def extract_row_col(grid_id):
    parts = grid_id.split("_")
    row = int(parts[1][1:])
    col = int(parts[2][1:])
    return row, col


# BUILD RASTER

def build_raster(df):

    df[["row", "col"]] = df["grid_id"].apply(
        lambda x: pd.Series(extract_row_col(x))
    )

    points = df[["row", "col"]].values
    values = df["probability"].values

    grid_row, grid_col = np.mgrid[
        df["row"].min():df["row"].max()+1,
        df["col"].min():df["col"].max()+1
    ]

    raster = griddata(
        points,
        values,
        (grid_row, grid_col),
        method="nearest"
    )

    return raster


# SAVE AS GEOTIFF

def save_geotiff(raster, output_path):

    transform = from_origin(
        X_MIN,
        Y_MAX,
        PIXEL_SIZE,
        PIXEL_SIZE
    )

    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=raster.shape[0],
        width=raster.shape[1],
        count=1,
        dtype=raster.dtype,
        crs="EPSG:32643",
        transform=transform,
        nodata=np.nan
    ) as dst:
        dst.write(raster, 1)

    print(f"Saved GeoTIFF: {output_path}")


# MAIN

def main():
    df = pd.read_csv("outputs/copper/ranking.csv")

    raster = build_raster(df)

    save_geotiff(raster, "outputs/copper/prospectivity_map.tif")


if __name__ == "__main__":
    main()