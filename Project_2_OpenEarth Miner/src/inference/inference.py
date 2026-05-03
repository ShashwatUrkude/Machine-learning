import pandas as pd
import yaml
import joblib
from pathlib import Path

def load_config(config_path : str):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def load_data(input_csv: str,target_col:str):
    df= pd.read_csv(input_csv)

    if "grid_id" not in df.columns:
        raise ValueError("grid_id is missing.")

    # target may or may not be present during inference
    feature_df= df.drop(columns=[target_col], errors="ignore")

    return df,feature_df

def load_model(model_path:str):
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    return joblib.load(model_path)

def predict(model, X: pd.DataFrame):
    probs = model.predict_proba(X)[:,1]
    return probs

def build_ranking(df: pd.DataFrame,probs):
    result=df.copy()

    result["probability"]= probs

    result=result.sort_values(by="probability",ascending=False)

    result["rank"] = range(1,len(result)+1)

    return result

def save_output(df:pd.DataFrame,output_path:str):
    Path(output_path).parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(output_path,index=False)
    print(f"Saved predictions to: {output_path}")

def main(config_path:str):

    config = load_config(config_path)

    input_csv = config["data"]["input_csv"]
    target_col = config["target_column"]
    model_dir = config["output"]["model_dir"]

    model_path = Path(model_dir)/"rf.joblib"

    df,X = load_data(input_csv,target_col)
    model = load_model(model_path)

    X = X.drop(columns=["grid_id"],errors="ignore")

    probs = predict(model,X)

    result = build_ranking(df,probs)

    output_path = f"outputs/{config['name']}/ranking.csv"

    save_output(result,output_path)

    print("\nTop 10 predicted locations: ")
    print(result[["grid_id","probability"]].head(10))


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise ValueError("Usage: python inference.py <config_path>")

    main(sys.argv[1])