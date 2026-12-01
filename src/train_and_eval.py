import json
import platform
from datetime import datetime, timezone, timedelta
import requests
import pandas as pd
import sklearn
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report

KST = timezone(timedelta(hours=9))
now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST")

cloud_info = {
    "service": "Google Colab",
    "os": platform.platform(),
    "python": platform.python_version(),
    "sklearn": sklearn.__version__,
}
try:
    res = requests.get("https://ipinfo.io/json", timeout=5).json()
    cloud_info["cloud_region"] = f"{res.get('country', '')} / {res.get('region', '')} / {res.get('city', '')}"
    cloud_info["org"] = res.get("org", "")
except Exception as e:
    cloud_info["cloud_region"] = f"조회 실패 ({e})"

url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"
raw_df = pd.read_csv(url)
raw_df.to_csv("data/penguins_raw.csv", index=False)

features = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
target = "species"
df = raw_df[features + [target]].dropna().reset_index(drop=True)
df.to_csv("data/penguins_clean.csv", index=False)

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
base_pred = baseline.predict(X_test)
base_acc = accuracy_score(y_test, base_pred)

model = DecisionTreeClassifier(max_depth=2, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
model_acc = accuracy_score(y_test, y_pred)

joblib.dump(model, "models/penguin_model_v1.pkl")

wrong_cases = []
for i in range(len(y_test)):
    if y_pred[i] != y_test.iloc[i]:
        row = X_test.iloc[i].to_dict()
        row["actual"] = y_test.iloc[i]
        row["predicted"] = y_pred[i]
        wrong_cases.append(row)

summary = {
    "run_time": now_str,
    "model_type": "DecisionTreeClassifier(max_depth=2)",
    "cloud_info": cloud_info,
    "raw_rows": len(raw_df),
    "clean_rows": len(df),
    "train_rows": len(X_train),
    "test_rows": len(X_test),
    "baseline_accuracy": round(base_acc, 4),
    "model_accuracy": round(model_acc, 4),
    "wrong_count": len(wrong_cases),
    "sample_wrong_case": wrong_cases[0] if wrong_cases else None,
    "classification_report": classification_report(y_test, y_pred),
}

with open("results/eval_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("=== 1) 학습/평가 결과 ===")
print(f"기준 모델 정확도: {base_acc:.4f} / 내 모델 정확도: {model_acc:.4f}")
print(f"평가 오답 건수: {len(wrong_cases)}건")
if wrong_cases:
    print("오답 사례 1건:", wrong_cases[0])
