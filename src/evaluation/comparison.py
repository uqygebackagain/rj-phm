import pandas as pd


def compare_detectors(results: dict[str, dict]) -> pd.DataFrame:
    df = pd.DataFrame(results).T
    for col in df.columns:
        if col.startswith("r2"):
            df[f"rank_{col}"] = df[col].rank(ascending=False).astype(int)
        elif col.startswith("mae") or col.startswith("rmse"):
            df[f"rank_{col}"] = df[col].rank(ascending=True).astype(int)
    return df
