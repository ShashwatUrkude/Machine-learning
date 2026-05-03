import pandas as pd 
import numpy as np
from pathlib import Path
import joblib
import yaml

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score,roc_auc_score

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE=True
except ImportError:
    XGB_AVAILABLE=False

def load_config(config_path: str):
    with open(config_path,"r") as f:
        return yaml.safe_load(f)

def load_data(path:str,target_col:str) -> pd.DataFrame:
    
    df=pd.read_csv(path)

    if "grid_id" not in df.columns:
        raise ValueError("grid_id column is missing.")

    if target_col not in df.columns:
        raise ValueError(f"{target_col} column not in csv.")

    return df

#spatial split row based - temp

def extract_row_col(grid_id: str):
    parts = grid_id.split("_")
    row = int(parts[1][1:])
    col = int(parts[2][1:])
    return row, col

def spatial_block_split(df: pd.DataFrame, block_size: int = 5):

    df = df.copy()

    # Extract row & col
    df[["row", "col"]] = df["grid_id"].apply(
        lambda x: pd.Series(extract_row_col(x))
    )

    # Create spatial blocks
    df["block_row"] = df["row"] // block_size
    df["block_col"] = df["col"] // block_size

    df["block_id"] = df["block_row"].astype(str) + "_" + df["block_col"].astype(str)

    # Unique blocks
    blocks = df["block_id"].unique()

    np.random.seed(42)
    np.random.shuffle(blocks)

    split_idx = int(len(blocks) * 0.8)

    train_blocks = blocks[:split_idx]
    val_blocks = blocks[split_idx:]

    train_df = df[df["block_id"].isin(train_blocks)]
    val_df = df[df["block_id"].isin(val_blocks)]

    return train_df, val_df

def split_X_y(df : pd.DataFrame,target_col: str):
    X = df.drop(columns=["grid_id",target_col,"row","col","block_id","block_row","block_col"],errors="ignore")
    y= df[target_col]
    return X,y

def train_models(X_train, y_train,config):
    models={}

    #random forest
    rf = RandomForestClassifier(
        n_estimators = config["model"]["rf"]["n_estimators"],
        max_depth = config["model"]["rf"]["max_depth"],
        random_state = 42,
        n_jobs = -1
    )
    rf.fit(X_train,y_train)
    models["rf"]=rf

    #XGBoost
    if XGB_AVAILABLE:
        xgb_cfg = config["model"]["xgb"]

        xgb = XGBClassifier(
            n_estimators = xgb_cfg["n_estimators"],
            max_depth = xgb_cfg["max_depth"],
            learning_rate=xgb_cfg["learning_rate"],
            subsample = 0.8,
            colsample_bytree = 0.8,
            random_state = 42,
            use_label_encoder=False,
            eval_metric = "logloss"
        )
        xgb.fit(X_train,y_train)
        models["xgb"]=xgb

    return models

def precision_at_k(y_true,probs,k=50):
    df= pd.DataFrame({
        "y_true": y_true,
        "probs" : probs
    })

    df = df.sort_values(by="probs",ascending=False)

    top_k = df.head(k)

    return top_k["y_true"].mean() 

def evaluate(model,X_val,y_val):
    probs = model.predict_proba(X_val)[:,1]
    preds = (probs >=0.3).astype(int)

    precision = precision_score(y_val,preds)
    auc = roc_auc_score(y_val,probs)

    return precision,auc,probs

def save_models(models: dict,output_dir: str):
    Path(output_dir).mkdir(parents=True,exist_ok=True)

    for name, model in models.items():
        path = Path(output_dir)/f"{name}.joblib"
        joblib.dump(model,path)
        print(f"Saved {name} to {path}")

def main(config_path: str):
    config = load_config(config_path)

    input_csv = config["data"]["input_csv"]
    target_col = config["target_column"]
    model_dir = config["output"]["model_dir"]
    split_ratio = config["split"]["train_ratio"]

    df = load_data(input_csv,target_col)

    train_df,val_df = spatial_block_split(df,block_size=5)

    train_df, val_df = spatial_block_split(df, block_size=5)

    print(f"\nTotal samples: {len(df)}")
    print(f"Train samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")

    print(f"Train positives: {train_df[target_col].sum()}")
    print(f"Val positives: {val_df[target_col].sum()}")

    X_train,y_train = split_X_y(train_df,target_col)
    X_val,y_val = split_X_y(val_df,target_col)

    models = train_models(X_train, y_train,config)

    print("\nEvaluation Results:")
    for name,model in models.items():
        precision, auc, probs = evaluate(model,X_val,y_val)
        p_at_10 = precision_at_k(y_val, probs, k=10)
        p_at_20 = precision_at_k(y_val, probs, k=20)
        p_at_50 = precision_at_k(y_val, probs, k=50)

        print(f"{name.upper()} -> Precision: {precision:.3f}, AUC: {auc:.3f}, P@10: {p_at_10:.3f},P@20: {p_at_20:.3f},P@50: {p_at_50:.3f}")

    save_models(models, model_dir)

if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise ValueError(
            "Usage: Python train_model.py <config_path>"
        )

    main(sys.argv[1])

