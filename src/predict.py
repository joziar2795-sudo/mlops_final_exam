import argparse
import json
import os
import sys
from datetime import datetime, timezone, timedelta
import joblib
import pandas as pd

KST = timezone(timedelta(hours=9))

def write_log(entry):
    os.makedirs("results", exist_ok=True)
    with open("results/execution_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bill_length", type=float, default=None)
    parser.add_argument("--bill_depth", type=float, default=None)
    parser.add_argument("--flipper_length", type=float, default=None)
    parser.add_argument("--body_mass", type=float, default=None)
    parser.add_argument("--model_path", type=str, default="models/penguin_model_v1.pkl")
    args = parser.parse_args()

    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST")
    input_data = {
        "bill_length_mm": args.bill_length,
        "bill_depth_mm": args.bill_depth,
        "flipper_length_mm": args.flipper_length,
        "body_mass_g": args.body_mass,
    }

    try:
        missing = [k for k, v in input_data.items() if v is None]
        if missing:
            raise ValueError(f"필수 입력값 누락: {missing}")

        if not os.path.exists(args.model_path):
            raise FileNotFoundError(f"모델 파일 없음: {args.model_path}")

        model = joblib.load(args.model_path)
        df = pd.DataFrame([input_data])
        pred = model.predict(df)[0]
        proba = round(float(max(model.predict_proba(df)[0])), 4)

        result = {
            "time": now_str,
            "status": "SUCCESS",
            "model_version": "v1 (DecisionTreeClassifier max_depth=2)",
            "model_path": args.model_path,
            "input": input_data,
            "predicted_species": pred,
            "confidence": proba,
            "result_location": "results/execution_log.jsonl"
        }
        write_log(result)
        print("[SUCCESS]", json.dumps(result, ensure_ascii=False))

    except Exception as e:
        err_entry = {
            "time": now_str,
            "status": "FAILED",
            "model_version": "v1 (DecisionTreeClassifier max_depth=2)",
            "model_path": args.model_path,
            "input": input_data,
            "error_type": type(e).__name__,
            "error_message": str(e),
            "result_location": "results/execution_log.jsonl"
        }
        write_log(err_entry)
        print(f"[FAILED] {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
