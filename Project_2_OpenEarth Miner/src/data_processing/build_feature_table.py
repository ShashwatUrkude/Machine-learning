import pandas as pd
import numpy as np
from pathlib import Path


TRACE_ELEMENTS = [
    "Ba","Ga","Sc","V","Th","Pb","Ni","Co","Rb","Sr","Y",
    "Zr","Nb","Cr","Cu","Zn","Be","Ge","Sn","La","Ce",
    "Pr","Nd","Sm","Eu","Gd","Tb","Dy","Ho","Er",
    "Tm","Yb","Lu","Hf","Au"
]


def log_transform_trace_elements(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col in TRACE_ELEMENTS:
        if col in df.columns:
            df[col] = np.log1p(df[col])

    return df


def validate_feature_table(df: pd.DataFrame) -> None:
    if "grid_id" not in df.columns:
        raise ValueError("grid_id column is missing.")

    if df["grid_id"].duplicated().any():
        raise ValueError("Duplicated grid_id found.")

    if df.isnull().any().any():
        raise ValueError("NaN values found in feature table.")


def build_feature_table(
    raster_grid_csv: str,
    output_csv: str,
    geochem_grid_csv: str = None
) -> None:

    raster_df = pd.read_csv(raster_grid_csv)

    if geochem_grid_csv is not None and Path(geochem_grid_csv).exists():
        print("Merging geochem features...")

        geochem_df = pd.read_csv(geochem_grid_csv)

        df = raster_df.merge(
            geochem_df,
            on="grid_id",
            how="inner"
        )

        # Apply log transform ONLY when geochem exists
        df = log_transform_trace_elements(df)

    else:
        print("No geochemical data found.\nUsing raster-only features.")
        df = raster_df.copy()

    validate_feature_table(df)

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    print(f"File saved to: {output_path}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) not in [3, 4]:
        raise ValueError(
            "Usage:\n"
            "python build_feature_table.py <raster_csv> <output_csv>\n"
            "OR\n"
            "python build_feature_table.py <raster_csv> <geochem_csv> <output_csv>"
        )

    if len(sys.argv) == 3:
        build_feature_table(
            raster_grid_csv=sys.argv[1],
            output_csv=sys.argv[2]
        )
    else:
        build_feature_table(
            raster_grid_csv=sys.argv[1],
            geochem_grid_csv=sys.argv[2],
            output_csv=sys.argv[3]
        )