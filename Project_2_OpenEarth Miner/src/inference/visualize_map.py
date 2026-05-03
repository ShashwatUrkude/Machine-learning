import pandas as pd 
import matplotlib.pyplot as plt 
import numpy as np 

def extract_row_col(grid_id: str):
    parts = grid_id.split("_")
    row = int(parts[1][1:])
    col = int(parts[2][1:])
    return row, col

def build_grid(df: pd.DataFrame):

    df = df.copy()

    df[["row", "col"]] = df["grid_id"].apply(
        lambda x: pd.Series(extract_row_col(x))
    )

    max_row = df["row"].max()
    max_col = df["col"].max()

    grid = np.full((max_row + 1, max_col + 1), np.nan)

    for _, r in df.iterrows():
        grid[r["row"], r["col"]] = r["probability"]

    return grid

def plot_heatmap(grid, output_path: str):

    plt.figure(figsize=(10, 8))

    plt.imshow(grid, origin="lower")
    plt.colorbar(label="Probability")

    plt.title("Mineral Prospectivity Map")
    plt.xlabel("Column")
    plt.ylabel("Row")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.show()

    print(f"Saved map to: {output_path}")


def main():

    df = pd.read_csv("outputs/copper/ranking.csv")

    grid = build_grid(df)

    plot_heatmap(grid, "outputs/copper/prospectivity_map.png")

if __name__ == "__main__":
    main()