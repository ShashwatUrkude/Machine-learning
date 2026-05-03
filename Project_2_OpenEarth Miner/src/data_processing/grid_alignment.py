import pandas as pd
import numpy as np
from pathlib import Path

GRID_CONFIG= {
    "crs": "EPSG:32643",
    "xmin": 373611.8958,
    "ymin": 2600322.5064,
    "xmax": 449111.8958,
    "ymax": 2792422.5064,
    "cell_size": 1000  # meters
}

def assign_grid_id(df : pd.DataFrame) -> pd.DataFrame:
    
    xmin=GRID_CONFIG["xmin"]
    ymin=GRID_CONFIG["ymin"]
    cell_size=GRID_CONFIG["cell_size"]

    df=df.copy()

    df["col"]=np.floor((df['X']-xmin)/cell_size).astype(int)
    df["row"]=np.floor((df['Y']-ymin)/cell_size).astype(int)

    df["grid_id"]=df.apply(
        lambda r : f"G_R{int(r['row']):04d}_C{int(r['col']):04d}",
        axis=1
    )

    return df

def aggregate_to_grid(df : pd.DataFrame,target_name:str) -> pd.DataFrame:

    raster_cols=[]
    for c in df.columns:
        if c.startswith("BP"):
            raster_cols.append(c)
    
    '''
    OR 
    we can write this as follows:

    raster_cols=[c for c in df.columns if c.startswith("BP")]

    '''
    agg_dict={c: "mean" for c in raster_cols}

    if "Label" in df.columns:
        agg_dict["Label"]="max"

    grid_df = (
        df.groupby("grid_id",as_index=False).agg(agg_dict)
    )

    if "Label" in grid_df.columns:
        grid_df = grid_df.rename(columns={"Label":target_name})

    return grid_df

def validate_grid_table(df : pd.DataFrame,target_name: str) -> None:

    if df.isnull().any().any():
        raise ValueError("Null values found in grid-level table.")

    if target_name is not None:
        if target_name not in df.columns:
            raise ValueError(f"{target_name} column is missing.")

        if not set(df[target_name].unique()).issubset({0, 1}):
            raise ValueError(f"{target_name} must be binary (0/1).")
            
def main(input_csv: str,output_csv: str,target_name) -> None:

    df = pd.read_csv(input_csv)
    df.columns = [col.replace(".tif", "") for col in df.columns]

    if not {"X","Y"}.issubset(df.columns):
        raise ValueError("Input CSV must contain X and Y columns.")

    df = assign_grid_id(df)

    grid_df = aggregate_to_grid(df, target_name=target_name)

    validate_grid_table(grid_df,target_name)

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grid_df.to_csv(output_path, index=False)

    print(f"Grid-aligned table saved to: {output_path}")

if __name__== "__main__":
    import sys

    if len(sys.argv) != 4:
        raise ValueError("Usage: python grid_alignment.py <input_csv> <output_csv> <target_name>")

    main(sys.argv[1],sys.argv[2],sys.argv[3])
