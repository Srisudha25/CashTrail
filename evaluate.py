"""python evaluate.py template statement.csv   -> labels.csv to fill in by hand
python evaluate.py score labels.csv         -> accuracy and precision"""
import sys
import pandas as pd
import cashtrail_engine as e

mode, path = sys.argv[1], sys.argv[2]
if mode == "template":
    raw = e.load_tables(path, open(path, "rb").read())[0][1]
    m = e.detect_columns(raw)
    tx, _ = e.build_transactions(raw, m)
    s, _ = e.run_detection(tx, e.extract_income(raw, m))
    s = s.sample(min(300, len(s)), random_state=1)
    s[["date", "description", "merchant", "amount"]].assign(true_category="", true_anomaly="").to_csv("labels.csv", index=False)
    s[["category", "risk_level"]].to_csv("predictions.csv", index=False)
    print(f"{len(s)} rows in labels.csv. Fill true_category and true_anomaly (y/n) before opening predictions.csv.")
else:
    d = pd.read_csv(path).join(pd.read_csv("predictions.csv"))
    c = d[d["true_category"].notna()]
    a = d[d["true_anomaly"].astype(str).str.lower().isin(["y", "n"])]
    if len(c):
        ok = c["true_category"].str.strip().str.lower() == c["category"].str.lower()
        print(f"Categorisation accuracy: {ok.mean():.1%} (n={len(c)})")
    flagged = a[a["risk_level"] != "Low"]
    if len(flagged):
        print(f"Anomaly precision: {(flagged['true_anomaly'].str.lower() == 'y').mean():.1%} (n={len(flagged)} flagged)")
