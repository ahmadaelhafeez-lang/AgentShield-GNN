import os
import re
import json
import time
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import kagglehub
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
from google.colab import files
warnings.filterwarnings("ignore")
KAGGLE_DATASET = "dhoogla/csecicids2018"
TASK = "binary"       # change to "multiclass" if needed
MAX_ROWS = 250000     # reduce if Colab RAM is limited
RANDOM_STATE = 42
OUTPUT_DIR = Path("agentshield_results")
OUTPUT_DIR.mkdir(exist_ok=True)
print("Downloading Kaggle dataset...")
dataset_path = kagglehub.dataset_download(KAGGLE_DATASET)
dataset_path = Path(dataset_path)
print("Dataset path:", dataset_path)
csv_files = list(dataset_path.rglob("*.csv"))
print("Number of CSV files found:", len(csv_files))
if len(csv_files) == 0:
    raise FileNotFoundError("No CSV files found in the Kaggle dataset folder.")
def clean_column_name(col):
    col = str(col).strip()
    col = re.sub(r"\s+", "_", col)
    col = col.replace("/", "_")
    return col
def find_label_column(df):
    possible = ["Label", "label", "LABEL", "Class", "class", "Attack", "attack"]
    for c in possible:
        if c in df.columns:
            return c
    for c in df.columns:
        if "label" in c.lower() or "attack" in c.lower() or "class" in c.lower():
            return c
    raise ValueError("Could not find a label column.")
def load_dataset(csv_files, max_rows=None):
    frames = []
    rows_loaded = 0
    for file in csv_files:
        try:
            print("Reading:", file.name)
            df_part = pd.read_csv(file, low_memory=False)
            df_part.columns = [clean_column_name(c) for c in df_part.columns]
            label_col = find_label_column(df_part)
            df_part = df_part.dropna(axis=1, how="all")
            frames.append(df_part)
            rows_loaded += len(df_part)
            if max_rows is not None and rows_loaded >= max_rows:
                break
        except Exception as e:
            print("Skipped file:", file.name, "| Reason:", e)
    if len(frames) == 0:
        raise RuntimeError("No readable CSV files were loaded.")
    df = pd.concat(frames, axis=0, ignore_index=True)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=RANDOM_STATE).reset_index(drop=True)
    return df
def preprocess_dataset(df, task="binary"):
    label_col = find_label_column(df)
    print("Detected label column:", label_col)
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.dropna(subset=[label_col])
    df[label_col] = df[label_col].astype(str).str.strip()
    if task == "binary":
        y = df[label_col].apply(lambda x: 0 if x.lower() == "benign" else 1)
        class_names = ["Benign", "Attack"]
    else:
        le = LabelEncoder()
        y = le.fit_transform(df[label_col])
        class_names = list(le.classes_)
    X = df.drop(columns=[label_col])
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    missing_ratio = X.isna().mean()
    X = X.loc[:, missing_ratio < 0.5]
    X = X.fillna(X.median(numeric_only=True))
    nunique = X.nunique()
    X = X.loc[:, nunique > 1]
    print("Final feature shape:", X.shape)
    print("Class distribution:")
    print(pd.Series(y).value_counts())
    return X, y, class_names
def compute_metrics(y_true, y_pred, y_proba=None, average="weighted"):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average=average, zero_division=0)
    rec = recall_score(y_true, y_pred, average=average, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=average, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    if len(np.unique(y_true)) == 2:
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn + 1e-12)
        fnr = fn / (fn + tp + 1e-12)
    else:
        fpr = np.nan
        fnr = np.nan
    auc = np.nan
    if y_proba is not None:
        try:
            if len(np.unique(y_true)) == 2:
                auc = roc_auc_score(y_true, y_proba[:, 1])
            else:
                auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
        except Exception:
            auc = np.nan
    return {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1_score": f1,
        "FPR": fpr,
        "FNR": fnr,
        "AUC": auc
    }
def save_confusion_matrix(y_true, y_pred, class_names, model_name):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_yticklabels(class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    png_path = OUTPUT_DIR / f"confusion_matrix_{model_name}.png"
    svg_path = OUTPUT_DIR / f"confusion_matrix_{model_name}.svg"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()
df = load_dataset(csv_files, max_rows=MAX_ROWS)
print("Loaded dataset shape:", df.shape)
X, y, class_names = preprocess_dataset(df, task=TASK)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.15,
    random_state=RANDOM_STATE,
    stratify=y
)
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
models = {
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1))
    ]),
    "RandomForest": RandomForestClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        random_state=RANDOM_STATE,
        max_iter=150
    )
}
results = []
for model_name, model in models.items():
    print("\nTraining:", model_name)
    start_train = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_train
    start_pred = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start_pred
    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
        except Exception:
            y_proba = None
    average = "binary" if TASK == "binary" else "weighted"
    metrics = compute_metrics(y_test, y_pred, y_proba=y_proba, average=average)
    latency_ms = (pred_time / len(X_test)) * 1000
    row = {
        "Model": model_name,
        "Task": TASK,
        "Train_time_seconds": train_time,
        "Prediction_time_seconds": pred_time,
        "Inference_latency_ms_per_sample": latency_ms,
        **metrics
    }
    results.append(row)
    report = classification_report(
        y_test,
        y_pred,
        target_names=class_names if len(class_names) == len(np.unique(y_test)) else None,
        zero_division=0
    )
    with open(OUTPUT_DIR / f"classification_report_{model_name}.txt", "w", encoding="utf-8") as f:
        f.write(report)
    save_confusion_matrix(y_test, y_pred, class_names, model_name)
    print(pd.Series(row))
results_df = pd.DataFrame(results)
percent_cols = ["Accuracy", "Precision", "Recall", "F1_score", "FPR", "FNR", "AUC"]
results_percent = results_df.copy()
for c in percent_cols:
    if c in results_percent.columns:
        results_percent[c] = results_percent[c] * 100
results_df.to_csv(OUTPUT_DIR / "results_raw.csv", index=False)
results_percent.to_csv(OUTPUT_DIR / "results_percent_for_manuscript.csv", index=False)
metadata = {
    "dataset": KAGGLE_DATASET,
    "task": TASK,
    "max_rows": MAX_ROWS,
    "n_samples_total": int(len(X)),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "n_features": int(X.shape[1]),
    "class_names": class_names,
    "random_state": RANDOM_STATE
}
with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)
print("\nFinal manuscript-ready results:")
display(results_percent)
zip_name = "agentshield_colab_results.zip"
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file in OUTPUT_DIR.rglob("*"):
        zipf.write(file, arcname=file.name)
files.download(zip_name)
print("\nDone. Downloaded:", zip_name)

import os
import re
import json
import time
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import kagglehub
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
from google.colab import files
warnings.filterwarnings("ignore")
KAGGLE_DATASET = "dhoogla/csecicids2018"
TASK = "binary"       # change to "multiclass" if needed
MAX_ROWS = 250000     # reduce if Colab RAM is limited
RANDOM_STATE = 42
OUTPUT_DIR = Path("agentshield_results")
OUTPUT_DIR.mkdir(exist_ok=True)
print("Downloading Kaggle dataset...")
dataset_path = kagglehub.dataset_download(KAGGLE_DATASET)
dataset_path = Path(dataset_path)
print("Dataset path:", dataset_path)
csv_files = list(dataset_path.rglob("*.csv"))
if not csv_files:
    print("No CSV files found in the direct dataset path. Searching one level deeper...")
    potential_data_dirs = [d for d in dataset_path.iterdir() if d.is_dir()]
    for data_dir in potential_data_dirs:
        found_files = list(data_dir.rglob("*.csv"))
        if found_files:
            csv_files = found_files
            print(f"Found CSV files in: {data_dir}")
            break # Stop after finding files in the first potential data directory
print("Number of CSV files found:", len(csv_files))
if len(csv_files) == 0:
    raise FileNotFoundError("No CSV files found in the Kaggle dataset folder.")
def clean_column_name(col):
    col = str(col).strip()
    col = re.sub(r"\s+", "_", col)
    col = col.replace("/", "_")
    return col
def find_label_column(df):
    possible = ["Label", "label", "LABEL", "Class", "class", "Attack", "attack"]
    for c in possible:
        if c in df.columns:
            return c
    for c in df.columns:
        if "label" in c.lower() or "attack" in c.lower() or "class" in c.lower():
            return c
    raise ValueError("Could not find a label column.")
def load_dataset(csv_files, max_rows=None):
    frames = []
    rows_loaded = 0
    for file in csv_files:
        try:
            print("Reading:", file.name)
            df_part = pd.read_csv(file, low_memory=False)
            df_part.columns = [clean_column_name(c) for c in df_part.columns]
            label_col = find_label_column(df_part)
            df_part = df_part.dropna(axis=1, how="all")
            frames.append(df_part)
            rows_loaded += len(df_part)
            if max_rows is not None and rows_loaded >= max_rows:
                break
        except Exception as e:
            print("Skipped file:", file.name, "| Reason:", e)
    if len(frames) == 0:
        raise RuntimeError("No readable CSV files were loaded.")
    df = pd.concat(frames, axis=0, ignore_index=True)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=RANDOM_STATE).reset_index(drop=True)
    return df
def preprocess_dataset(df, task="binary"):
    label_col = find_label_column(df)
    print("Detected label column:", label_col)
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.dropna(subset=[label_col])
    df[label_col] = df[label_col].astype(str).str.strip()
    if task == "binary":
        y = df[label_col].apply(lambda x: 0 if x.lower() == "benign" else 1)
        class_names = ["Benign", "Attack"]
    else:
        le = LabelEncoder()
        y = le.fit_transform(df[label_col])
        class_names = list(le.classes_)
    X = df.drop(columns=[label_col])
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    missing_ratio = X.isna().mean()
    X = X.loc[:, missing_ratio < 0.5]
    X = X.fillna(X.median(numeric_only=True))
    nunique = X.nunique()
    X = X.loc[:, nunique > 1]
    print("Final feature shape:", X.shape)
    print("Class distribution:")
    print(pd.Series(y).value_counts())
    return X, y, class_names
def compute_metrics(y_true, y_pred, y_proba=None, average="weighted"):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average=average, zero_division=0)
    rec = recall_score(y_true, y_pred, average=average, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=average, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    if len(np.unique(y_true)) == 2:
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn + 1e-12)
        fnr = fn / (fn + tp + 1e-12)
    else:
        fpr = np.nan
        fnr = np.nan
    auc = np.nan
    if y_proba is not None:
        try:
            if len(np.unique(y_true)) == 2:
                auc = roc_auc_score(y_true, y_proba[:, 1])
            else:
                auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
        except Exception:
            auc = np.nan
    return {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1_score": f1,
        "FPR": fpr,
        "FNR": fnr,
        "AUC": auc
    }
def save_confusion_matrix(y_true, y_pred, class_names, model_name):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_yticklabels(class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    png_path = OUTPUT_DIR / f"confusion_matrix_{model_name}.png"
    svg_path = OUTPUT_DIR / f"confusion_matrix_{model_name}.svg"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()
df = load_dataset(csv_files, max_rows=MAX_ROWS)
print("Loaded dataset shape:", df.shape)
X, y, class_names = preprocess_dataset(df, task=TASK)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.15,
    random_state=RANDOM_STATE,
    stratify=y
)
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
models = {
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1))
    ]),
    "RandomForest": RandomForestClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        random_state=RANDOM_STATE,
        max_iter=150
    )
}
results = []
for model_name, model in models.items():
    print("\nTraining:", model_name)
    start_train = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_train
    start_pred = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start_pred
    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
        except Exception:
            y_proba = None
    average = "binary" if TASK == "binary" else "weighted"
    metrics = compute_metrics(y_test, y_pred, y_proba=y_proba, average=average)
    latency_ms = (pred_time / len(X_test)) * 1000
    row = {
        "Model": model_name,
        "Task": TASK,
        "Train_time_seconds": train_time,
        "Prediction_time_seconds": pred_time,
        "Inference_latency_ms_per_sample": latency_ms,
        **metrics
    }
    results.append(row)
    report = classification_report(
        y_test,
        y_pred,
        target_names=class_names if len(class_names) == len(np.unique(y_test)) else None,
        zero_division=0
    )
    with open(OUTPUT_DIR / f"classification_report_{model_name}.txt", "w", encoding="utf-8") as f:
        f.write(report)
    save_confusion_matrix(y_test, y_pred, class_names, model_name)
    print(pd.Series(row))
results_df = pd.DataFrame(results)
percent_cols = ["Accuracy", "Precision", "Recall", "F1_score", "FPR", "FNR", "AUC"]
results_percent = results_df.copy()
for c in percent_cols:
    if c in results_percent.columns:
        results_percent[c] = results_percent[c] * 100
results_df.to_csv(OUTPUT_DIR / "results_raw.csv", index=False)
results_percent.to_csv(OUTPUT_DIR / "results_percent_for_manuscript.csv", index=False)
metadata = {
    "dataset": KAGGLE_DATASET,
    "task": TASK,
    "max_rows": MAX_ROWS,
    "n_samples_total": int(len(X)),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "n_features": int(X.shape[1]),
    "class_names": class_names,
    "random_state": RANDOM_STATE
}
with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)
print("\nFinal manuscript-ready results:")
display(results_percent)
zip_name = "agentshield_colab_results.zip"
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file in OUTPUT_DIR.rglob("*"):
        zipf.write(file, arcname=file.name)
files.download(zip_name)
print("\nDone. Downloaded:", zip_name)

import os
import re
import json
import time
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import kagglehub
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
from google.colab import files
warnings.filterwarnings("ignore")
KAGGLE_DATASET = "dhoogla/csecicids2018"
TASK = "binary"       # change to "multiclass" if needed
MAX_ROWS = 250000     # reduce if Colab RAM is limited
RANDOM_STATE = 42
OUTPUT_DIR = Path("agentshield_results")
OUTPUT_DIR.mkdir(exist_ok=True)
print("Downloading Kaggle dataset...")
dataset_path_str = kagglehub.dataset_download(KAGGLE_DATASET)
dataset_path = Path(dataset_path_str)
print("Dataset path:", dataset_path)
csv_files = []
def find_csv_files(search_path: Path):
    found = []
    for f in search_path.rglob("*"):
        if f.is_file() and f.suffix.lower() == ".csv":
            found.append(f)
    return found
csv_files = find_csv_files(dataset_path)
if not csv_files:
    print("No CSV files found in the direct dataset path or its subdirectories (case-insensitive search).")
    print("Attempting to find common nested dataset directories...")
    dataset_name_part = KAGGLE_DATASET.split('/')[-1]
    nested_path_by_name = dataset_path / dataset_name_part
    if nested_path_by_name.is_dir():
        print(f"Checking for CSVs in nested path: {nested_path_by_name}")
        csv_files.extend(find_csv_files(nested_path_by_name))
    if not csv_files:
        print(f"Still no CSVs. Listing items in {dataset_path} and checking all direct subdirectories.")
        try:
            for item_name in os.listdir(dataset_path_str):
                item_path = dataset_path / item_name
                if item_path.is_dir():
                    print(f"Checking subdirectory: {item_path}")
                    found_files_in_subdir = find_csv_files(item_path)
                    if found_files_in_subdir:
                        csv_files.extend(found_files_in_subdir)
                        print(f"Found CSV files in: {item_path}")
        except Exception as e:
            print(f"Error while listing directory contents with os.listdir: {e}")
print("Number of CSV files found:", len(csv_files))
if len(csv_files) == 0:
    raise FileNotFoundError("No CSV files found in the Kaggle dataset folder.")
def clean_column_name(col):
    col = str(col).strip()
    col = re.sub(r"\s+", "_", col)
    col = col.replace("/", "_")
    return col
def find_label_column(df):
    possible = ["Label", "label", "LABEL", "Class", "class", "Attack", "attack"]
    for c in possible:
        if c in df.columns:
            return c
    for c in df.columns:
        if "label" in c.lower() or "attack" in c.lower() or "class" in c.lower():
            return c
    raise ValueError("Could not find a label column.")
def load_dataset(csv_files, max_rows=None):
    frames = []
    rows_loaded = 0
    for file in csv_files:
        try:
            print("Reading:", file.name)
            df_part = pd.read_csv(file, low_memory=False)
            df_part.columns = [clean_column_name(c) for c in df_part.columns]
            label_col = find_label_column(df_part)
            df_part = df_part.dropna(axis=1, how="all")
            frames.append(df_part)
            rows_loaded += len(df_part)
            if max_rows is not None and rows_loaded >= max_rows:
                break
        except Exception as e:
            print("Skipped file:", file.name, "| Reason:", e)
    if len(frames) == 0:
        raise RuntimeError("No readable CSV files were loaded.")
    df = pd.concat(frames, axis=0, ignore_index=True)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=RANDOM_STATE).reset_index(drop=True)
    return df
def preprocess_dataset(df, task="binary"):
    label_col = find_label_column(df)
    print("Detected label column:", label_col)
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.dropna(subset=[label_col])
    df[label_col] = df[label_col].astype(str).str.strip()
    if task == "binary":
        y = df[label_col].apply(lambda x: 0 if x.lower() == "benign" else 1)
        class_names = ["Benign", "Attack"]
    else:
        le = LabelEncoder()
        y = le.fit_transform(df[label_col])
        class_names = list(le.classes_)
    X = df.drop(columns=[label_col])
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    missing_ratio = X.isna().mean()
    X = X.loc[:, missing_ratio < 0.5]
    X = X.fillna(X.median(numeric_only=True))
    nunique = X.nunique()
    X = X.loc[:, nunique > 1]
    print("Final feature shape:", X.shape)
    print("Class distribution:")
    print(pd.Series(y).value_counts())
    return X, y, class_names
def compute_metrics(y_true, y_pred, y_proba=None, average="weighted"):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average=average, zero_division=0)
    rec = recall_score(y_true, y_pred, average=average, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=average, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    if len(np.unique(y_true)) == 2:
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn + 1e-12)
        fnr = fn / (fn + tp + 1e-12)
    else:
        fpr = np.nan
        fnr = np.nan
    auc = np.nan
    if y_proba is not None:
        try:
            if len(np.unique(y_true)) == 2:
                auc = roc_auc_score(y_true, y_proba[:, 1])
            else:
                auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
        except Exception:
            auc = np.nan
    return {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1_score": f1,
        "FPR": fpr,
        "FNR": fnr,
        "AUC": auc
    }
def save_confusion_matrix(y_true, y_pred, class_names, model_name):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_yticklabels(class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    png_path = OUTPUT_DIR / f"confusion_matrix_{model_name}.png"
    svg_path = OUTPUT_DIR / f"confusion_matrix_{model_name}.svg"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()
df = load_dataset(csv_files, max_rows=MAX_ROWS)
print("Loaded dataset shape:", df.shape)
X, y, class_names = preprocess_dataset(df, task=TASK)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.15,
    random_state=RANDOM_STATE,
    stratify=y
)
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
models = {
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1))
    ]),
    "RandomForest": RandomForestClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        random_state=RANDOM_STATE,
        max_iter=150
    )
}
results = []
for model_name, model in models.items():
    print("\nTraining:", model_name)
    start_train = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_train
    start_pred = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start_pred
    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
        except Exception:
            y_proba = None
    average = "binary" if TASK == "binary" else "weighted"
    metrics = compute_metrics(y_test, y_pred, y_proba=y_proba, average=average)
    latency_ms = (pred_time / len(X_test)) * 1000
    row = {
        "Model": model_name,
        "Task": TASK,
        "Train_time_seconds": train_time,
        "Prediction_time_seconds": pred_time,
        "Inference_latency_ms_per_sample": latency_ms,
        **metrics
    }
    results.append(row)
    report = classification_report(
        y_test,
        y_pred,
        target_names=class_names if len(class_names) == len(np.unique(y_test)) else None,
        zero_division=0
    )
    with open(OUTPUT_DIR / f"classification_report_{model_name}.txt", "w", encoding="utf-8") as f:
        f.write(report)
    save_confusion_matrix(y_test, y_pred, class_names, model_name)
    print(pd.Series(row))
results_df = pd.DataFrame(results)
percent_cols = ["Accuracy", "Precision", "Recall", "F1_score", "FPR", "FNR", "AUC"]
results_percent = results_df.copy()
for c in percent_cols:
    if c in results_percent.columns:
        results_percent[c] = results_percent[c] * 100
results_df.to_csv(OUTPUT_DIR / "results_raw.csv", index=False)
results_percent.to_csv(OUTPUT_DIR / "results_percent_for_manuscript.csv", index=False)
metadata = {
    "dataset": KAGGLE_DATASET,
    "task": TASK,
    "max_rows": MAX_ROWS,
    "n_samples_total": int(len(X)),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "n_features": int(X.shape[1]),
    "class_names": class_names,
    "random_state": RANDOM_STATE
}
with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)
print("\nFinal manuscript-ready results:")
display(results_percent)
zip_name = "agentshield_colab_results.zip"
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file in OUTPUT_DIR.rglob("*"):
        zipf.write(file, arcname=file.name)
files.download(zip_name)
print("\nDone. Downloaded:", zip_name)

import os
import re
import json
import time
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import kagglehub
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
from google.colab import files
warnings.filterwarnings("ignore")
KAGGLE_DATASET = "dhoogla/csecicids2018"
TASK = "binary"       # change to "multiclass" if needed
MAX_ROWS = 250000     # reduce if Colab RAM is limited
RANDOM_STATE = 42
OUTPUT_DIR = Path("agentshield_results")
OUTPUT_DIR.mkdir(exist_ok=True)
print("Downloading Kaggle dataset...")
dataset_path_str = kagglehub.dataset_download(KAGGLE_DATASET)
dataset_path = Path(dataset_path_str)
print("Dataset path:", dataset_path)
data_files = []
def find_data_files(search_path: Path):
    found = []
    for f in search_path.rglob("*"):
        if f.is_file() and f.suffix.lower() in [".csv", ".parquet"]:
            found.append(f)
    return found
data_files = find_data_files(dataset_path)
if not data_files:
    print("No data files (.csv or .parquet) found in the direct dataset path or its subdirectories (case-insensitive search).")
    print("Attempting to find common nested dataset directories...")
    dataset_name_part = KAGGLE_DATASET.split('/')[-1]
    nested_path_by_name = dataset_path / dataset_name_part
    if nested_path_by_name.is_dir():
        print(f"Checking for data files in nested path: {nested_path_by_name}")
        data_files.extend(find_data_files(nested_path_by_name))
    if not data_files:
        print(f"Still no data files. Listing items in {dataset_path} and checking all direct subdirectories.")
        try:
            for item_name in os.listdir(dataset_path_str):
                item_path = dataset_path / item_name
                if item_path.is_dir():
                    print(f"Checking subdirectory: {item_path}")
                    found_files_in_subdir = find_data_files(item_path)
                    if found_files_in_subdir:
                        data_files.extend(found_files_in_subdir)
                        print(f"Found data files in: {item_path}")
        except Exception as e:
            print(f"Error while listing directory contents with os.listdir: {e}")
print("Number of data files found:", len(data_files))
if len(data_files) == 0:
    raise FileNotFoundError("No data files (.csv or .parquet) found in the Kaggle dataset folder.")
def clean_column_name(col):
    col = str(col).strip()
    col = re.sub(r"\s+", "_", col)
    col = col.replace("/", "_")
    return col
def find_label_column(df):
    possible = ["Label", "label", "LABEL", "Class", "class", "Attack", "attack"]
    for c in possible:
        if c in df.columns:
            return c
    for c in df.columns:
        if "label" in c.lower() or "attack" in c.lower() or "class" in c.lower():
            return c
    raise ValueError("Could not find a label column.")
def load_dataset(data_files, max_rows=None):
    frames = []
    rows_loaded = 0
    for file in data_files:
        try:
            print("Reading:", file.name)
            if file.suffix.lower() == ".csv":
                df_part = pd.read_csv(file, low_memory=False)
            elif file.suffix.lower() == ".parquet":
                df_part = pd.read_parquet(file)
            else:
                print(f"Skipped unsupported file type: {file.name}")
                continue
            df_part.columns = [clean_column_name(c) for c in df_part.columns]
            label_col = find_label_column(df_part)
            df_part = df_part.dropna(axis=1, how="all")
            frames.append(df_part)
            rows_loaded += len(df_part)
            if max_rows is not None and rows_loaded >= max_rows:
                break
        except Exception as e:
            print("Skipped file:", file.name, "| Reason:", e)
    if len(frames) == 0:
        raise RuntimeError("No readable data files were loaded.")
    df = pd.concat(frames, axis=0, ignore_index=True)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=RANDOM_STATE).reset_index(drop=True)
    return df
def preprocess_dataset(df, task="binary"):
    label_col = find_label_column(df)
    print("Detected label column:", label_col)
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.dropna(subset=[label_col])
    df[label_col] = df[label_col].astype(str).str.strip()
    if task == "binary":
        y = df[label_col].apply(lambda x: 0 if x.lower() == "benign" else 1)
        class_names = ["Benign", "Attack"]
    else:
        le = LabelEncoder()
        y = le.fit_transform(df[label_col])
        class_names = list(le.classes_)
    X = df.drop(columns=[label_col])
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    missing_ratio = X.isna().mean()
    X = X.loc[:, missing_ratio < 0.5]
    X = X.fillna(X.median(numeric_only=True))
    nunique = X.nunique()
    X = X.loc[:, nunique > 1]
    print("Final feature shape:", X.shape)
    print("Class distribution:")
    print(pd.Series(y).value_counts())
    return X, y, class_names
def compute_metrics(y_true, y_pred, y_proba=None, average="weighted"):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average=average, zero_division=0)
    rec = recall_score(y_true, y_pred, average=average, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=average, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    if len(np.unique(y_true)) == 2:
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn + 1e-12)
        fnr = fn / (fn + tp + 1e-12)
    else:
        fpr = np.nan
        fnr = np.nan
    auc = np.nan
    if y_proba is not None:
        try:
            if len(np.unique(y_true)) == 2:
                auc = roc_auc_score(y_true, y_proba[:, 1])
            else:
                auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
        except Exception:
            auc = np.nan
    return {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1_score": f1,
        "FPR": fpr,
        "FNR": fnr,
        "AUC": auc
    }
def save_confusion_matrix(y_true, y_pred, class_names, model_name):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_yticklabels(class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    png_path = OUTPUT_DIR / f"confusion_matrix_{model_name}.png"
    svg_path = OUTPUT_DIR / f"confusion_matrix_{model_name}.svg"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()
df = load_dataset(data_files, max_rows=MAX_ROWS)
print("Loaded dataset shape:", df.shape)
X, y, class_names = preprocess_dataset(df, task=TASK)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.15,
    random_state=RANDOM_STATE,
    stratify=y
)
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
models = {
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1))
    ]),
    "RandomForest": RandomForestClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        random_state=RANDOM_STATE,
        max_iter=150
    )
}
results = []
for model_name, model in models.items():
    print("\nTraining:", model_name)
    start_train = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_train
    start_pred = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start_pred
    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
        except Exception:
            y_proba = None
    average = "binary" if TASK == "binary" else "weighted"
    metrics = compute_metrics(y_test, y_pred, y_proba=y_proba, average=average)
    latency_ms = (pred_time / len(X_test)) * 1000
    row = {
        "Model": model_name,
        "Task": TASK,
        "Train_time_seconds": train_time,
        "Prediction_time_seconds": pred_time,
        "Inference_latency_ms_per_sample": latency_ms,
        **metrics
    }
    results.append(row)
    report = classification_report(
        y_test,
        y_pred,
        target_names=class_names if len(class_names) == len(np.unique(y_test)) else None,
        zero_division=0
    )
    with open(OUTPUT_DIR / f"classification_report_{model_name}.txt", "w", encoding="utf-8") as f:
        f.write(report)
    save_confusion_matrix(y_test, y_pred, class_names, model_name)
    print(pd.Series(row))
results_df = pd.DataFrame(results)
percent_cols = ["Accuracy", "Precision", "Recall", "F1_score", "FPR", "FNR", "AUC"]
results_percent = results_df.copy()
for c in percent_cols:
    if c in results_percent.columns:
        results_percent[c] = results_percent[c] * 100
results_df.to_csv(OUTPUT_DIR / "results_raw.csv", index=False)
results_percent.to_csv(OUTPUT_DIR / "results_percent_for_manuscript.csv", index=False)
metadata = {
    "dataset": KAGGLE_DATASET,
    "task": TASK,
    "max_rows": MAX_ROWS,
    "n_samples_total": int(len(X)),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "n_features": int(X.shape[1]),
    "class_names": class_names,
    "random_state": RANDOM_STATE
}
with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)
print("\nFinal manuscript-ready results:")
display(results_percent)
zip_name = "agentshield_colab_results.zip"
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file in OUTPUT_DIR.rglob("*"):
        zipf.write(file, arcname=file.name)
files.download(zip_name)
print("\nDone. Downloaded:", zip_name)

from IPython.display import Image
rf_confusion_matrix_path = OUTPUT_DIR / "confusion_matrix_RandomForest.png"
Image(filename=rf_confusion_matrix_path)

plt.figure(figsize=(10, 6))
sns.histplot(df['Flow_Duration'], kde=True, bins=50)
plt.title('Distribution of Flow_Duration')
plt.xlabel('Flow Duration')
plt.ylabel('Frequency')
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

import seaborn as sns
plt.figure(figsize=(10, 6))
sns.histplot(df['Flow_Duration'], kde=True, bins=50)
plt.title('Distribution of Flow_Duration')
plt.xlabel('Flow Duration')
plt.ylabel('Frequency')
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

plt.figure(figsize=(12, 7))
sns.barplot(x='Model', y='Inference_latency_ms_per_sample', data=results_df, palette='viridis')
plt.title('Prediction Latency per Sample for Each Model')
plt.xlabel('Model')
plt.ylabel('Inference Latency (ms/sample)')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

plt.figure(figsize=(12, 7))
sns.barplot(x='Model', y='Train_time_seconds', data=results_df, palette='viridis')
plt.title('Training Time for Each Model')
plt.xlabel('Model')
plt.ylabel('Training Time (seconds)')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

plt.figure(figsize=(12, 7))
sns.scatterplot(x=X['Flow_Duration'], y=y, alpha=0.5, hue=y, palette='viridis')
plt.title('Scatter Plot of Flow_Duration vs. Label')
plt.xlabel('Flow Duration')
plt.ylabel('Label (0: Benign, 1: Attack)')
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

display(results_percent)

from IPython.display import Image
rf_confusion_matrix_path = OUTPUT_DIR / "confusion_matrix_RandomForest.png"
Image(filename=rf_confusion_matrix_path)

rf_report_path = OUTPUT_DIR / "classification_report_RandomForest.txt"
with open(rf_report_path, "r", encoding="utf-8") as f:
    report_content = f.read()
print(report_content)

import os
import re
import json
import time
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import kagglehub
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from google.colab import files
warnings.filterwarnings("ignore")
KAGGLE_DATASET = "dhoogla/csecicids2018"
TASK = "multiclass"
MAX_ROWS = 250000
RANDOM_STATE = 42
TEST_SIZE = 0.15
OUTPUT_DIR = Path("agentshield_multiclass_results")
OUTPUT_DIR.mkdir(exist_ok=True)
print("Downloading Kaggle dataset...")
dataset_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
print("Dataset path:", dataset_path)
csv_files = list(dataset_path.rglob("*.csv"))
print("Number of CSV files found:", len(csv_files))
if len(csv_files) == 0:
    raise FileNotFoundError("No CSV files found in the dataset folder.")
def clean_column_name(col):
    col = str(col).strip()
    col = re.sub(r"\s+", "_", col)
    col = col.replace("/", "_")
    return col
def find_label_column(df):
    possible = ["Label", "label", "LABEL", "Class", "class", "Attack", "attack"]
    for c in possible:
        if c in df.columns:
            return c
    for c in df.columns:
        if "label" in c.lower() or "attack" in c.lower() or "class" in c.lower():
            return c
    raise ValueError("Could not find a label column.")
def load_dataset(csv_files, max_rows=None):
    frames = []
    rows_loaded = 0
    for file in csv_files:
        try:
            print("Reading:", file.name)
            df_part = pd.read_csv(file, low_memory=False)
            df_part.columns = [clean_column_name(c) for c in df_part.columns]
            find_label_column(df_part)
            df_part = df_part.dropna(axis=1, how="all")
            frames.append(df_part)
            rows_loaded += len(df_part)
            if max_rows is not None and rows_loaded >= max_rows:
                break
        except Exception as e:
            print("Skipped:", file.name, "| Reason:", e)
    if len(frames) == 0:
        raise RuntimeError("No readable CSV files were loaded.")
    df = pd.concat(frames, axis=0, ignore_index=True)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=RANDOM_STATE).reset_index(drop=True)
    return df
def preprocess_dataset(df):
    label_col = find_label_column(df)
    print("Detected label column:", label_col)
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.dropna(subset=[label_col])
    df[label_col] = df[label_col].astype(str).str.strip()
    class_counts = df[label_col].value_counts()
    valid_classes = class_counts[class_counts >= 5].index
    df = df[df[label_col].isin(valid_classes)].reset_index(drop=True)
    le = LabelEncoder()
    y = le.fit_transform(df[label_col])
    class_names = list(le.classes_)
    X = df.drop(columns=[label_col])
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    missing_ratio = X.isna().mean()
    X = X.loc[:, missing_ratio < 0.5]
    X = X.fillna(X.median(numeric_only=True))
    nunique = X.nunique()
    X = X.loc[:, nunique > 1]
    print("Final feature shape:", X.shape)
    print("Class names:", class_names)
    print("Class distribution:")
    print(pd.Series(y).value_counts().sort_index())
    return X, y, class_names, le
def compute_metrics(y_true, y_pred, y_proba=None):
    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec_weighted = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec_weighted = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    auc = np.nan
    if y_proba is not None:
        try:
            auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
        except Exception:
            auc = np.nan
    return {
        "Accuracy": acc,
        "Macro_Precision": prec_macro,
        "Macro_Recall": rec_macro,
        "Macro_F1": f1_macro,
        "Weighted_Precision": prec_weighted,
        "Weighted_Recall": rec_weighted,
        "Weighted_F1": f1_weighted,
        "AUC_weighted_OVR": auc
    }
def save_confusion_matrix(y_true, y_pred, class_names, model_name):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm[i, j]
            if value > 0:
                ax.text(j, i, str(value), ha="center", va="center", fontsize=7)
    plt.tight_layout()
    png_path = OUTPUT_DIR / f"confusion_matrix_{model_name}.png"
    svg_path = OUTPUT_DIR / f"confusion_matrix_{model_name}.svg"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()
def save_normalized_confusion_matrix(y_true, y_pred, class_names, model_name):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-12)
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm_norm)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            value = cm_norm[i, j]
            if value >= 0.01:
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7)
    plt.tight_layout()
    png_path = OUTPUT_DIR / f"normalized_confusion_matrix_{model_name}.png"
    svg_path = OUTPUT_DIR / f"normalized_confusion_matrix_{model_name}.svg"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()
df = load_dataset(csv_files, max_rows=MAX_ROWS)
print("Loaded dataset shape:", df.shape)
X, y, class_names, label_encoder = preprocess_dataset(df)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
models = {
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            n_jobs=-1,
            multi_class="auto"
        ))
    ]),
    "RandomForest": RandomForestClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        random_state=RANDOM_STATE,
        max_iter=150
    )
}
results = []
for model_name, model in models.items():
    print("\nTraining:", model_name)
    start_train = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_train
    start_pred = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start_pred
    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
        except Exception:
            y_proba = None
    metrics = compute_metrics(y_test, y_pred, y_proba=y_proba)
    latency_ms = (pred_time / len(X_test)) * 1000
    row = {
        "Model": model_name,
        "Task": TASK,
        "Train_time_seconds": train_time,
        "Prediction_time_seconds": pred_time,
        "Inference_latency_ms_per_sample": latency_ms,
        **metrics
    }
    results.append(row)
    report = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        zero_division=0
    )
    with open(OUTPUT_DIR / f"classification_report_{model_name}.txt", "w", encoding="utf-8") as f:
        f.write(report)
    save_confusion_matrix(y_test, y_pred, class_names, model_name)
    save_normalized_confusion_matrix(y_test, y_pred, class_names, model_name)
    print(pd.Series(row))
results_df = pd.DataFrame(results)
percent_cols = [
    "Accuracy",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1",
    "Weighted_Precision",
    "Weighted_Recall",
    "Weighted_F1",
    "AUC_weighted_OVR"
]
results_percent = results_df.copy()
for c in percent_cols:
    if c in results_percent.columns:
        results_percent[c] = results_percent[c] * 100
results_df.to_csv(OUTPUT_DIR / "multiclass_results_raw.csv", index=False)
results_percent.to_csv(OUTPUT_DIR / "multiclass_results_percent_for_manuscript.csv", index=False)
class_distribution = pd.DataFrame({
    "Class": class_names,
    "Encoded_Label": list(range(len(class_names))),
    "Total_Count": pd.Series(y).value_counts().sort_index().values
})
class_distribution.to_csv(OUTPUT_DIR / "class_distribution.csv", index=False)
metadata = {
    "dataset": KAGGLE_DATASET,
    "task": TASK,
    "max_rows": MAX_ROWS,
    "n_samples_total": int(len(X)),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "n_features": int(X.shape[1]),
    "class_names": class_names,
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE
}
with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)
print("\nManuscript-ready multiclass results:")
display(results_percent)
print("\nClass distribution:")
display(class_distribution)
zip_name = "agentshield_multiclass_colab_results.zip"
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file in OUTPUT_DIR.rglob("*"):
        zipf.write(file, arcname=file.name)
files.download(zip_name)
print("\nDone. Downloaded:", zip_name)

import os
import re
import json
import time
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import kagglehub
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from google.colab import files
warnings.filterwarnings("ignore")
KAGGLE_DATASET = "dhoogla/csecicids2018"
TASK = "multiclass"
MAX_ROWS = 250000
RANDOM_STATE = 42
TEST_SIZE = 0.15
OUTPUT_DIR = Path("agentshield_multiclass_results")
OUTPUT_DIR.mkdir(exist_ok=True)
print("Downloading Kaggle dataset...")
dataset_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
print("Dataset path:", dataset_path)
def find_data_files(search_path: Path):
    found = []
    for f in search_path.rglob("*"):
        if f.is_file() and f.suffix.lower() in [".csv", ".parquet"]:
            found.append(f)
    return found
data_files = find_data_files(dataset_path)
print("Number of data files found:", len(data_files))
if len(data_files) == 0:
    raise FileNotFoundError("No data files (.csv or .parquet) found in the dataset folder.")
def clean_column_name(col):
    col = str(col).strip()
    col = re.sub(r"\s+", "_", col)
    col = col.replace("/", "_")
    return col
def find_label_column(df):
    possible = ["Label", "label", "LABEL", "Class", "class", "Attack", "attack"]
    for c in possible:
        if c in df.columns:
            return c
    for c in df.columns:
        if "label" in c.lower() or "attack" in c.lower() or "class" in c.lower():
            return c
    raise ValueError("Could not find a label column.")
def load_dataset(data_files, max_rows=None):
    frames = []
    rows_loaded = 0
    for file in data_files:
        try:
            print("Reading:", file.name)
            if file.suffix.lower() == ".csv":
                df_part = pd.read_csv(file, low_memory=False)
            elif file.suffix.lower() == ".parquet":
                df_part = pd.read_parquet(file)
            else:
                print(f"Skipped unsupported file type: {file.name}")
                continue
            df_part.columns = [clean_column_name(c) for c in df_part.columns]
            find_label_column(df_part)
            df_part = df_part.dropna(axis=1, how="all")
            frames.append(df_part)
            rows_loaded += len(df_part)
            if max_rows is not None and rows_loaded >= max_rows:
                break
        except Exception as e:
            print("Skipped:", file.name, "| Reason:", e)
    if len(frames) == 0:
        raise RuntimeError("No readable data files were loaded.")
    df = pd.concat(frames, axis=0, ignore_index=True)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=RANDOM_STATE).reset_index(drop=True)
    return df
def preprocess_dataset(df):
    label_col = find_label_column(df)
    print("Detected label column:", label_col)
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.dropna(subset=[label_col])
    df[label_col] = df[label_col].astype(str).str.strip()
    class_counts = df[label_col].value_counts()
    valid_classes = class_counts[class_counts >= 5].index
    df = df[df[label_col].isin(valid_classes)].reset_index(drop=True)
    le = LabelEncoder()
    y = le.fit_transform(df[label_col])
    class_names = list(le.classes_)
    X = df.drop(columns=[label_col])
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    missing_ratio = X.isna().mean()
    X = X.loc[:, missing_ratio < 0.5]
    X = X.fillna(X.median(numeric_only=True))
    nunique = X.nunique()
    X = X.loc[:, nunique > 1]
    print("Final feature shape:", X.shape)
    print("Class names:", class_names)
    print("Class distribution:")
    print(pd.Series(y).value_counts().sort_index())
    return X, y, class_names, le
def compute_metrics(y_true, y_pred, y_proba=None):
    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec_weighted = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec_weighted = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    auc = np.nan
    if y_proba is not None:
        try:
            auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
        except Exception:
            auc = np.nan
    return {
        "Accuracy": acc,
        "Macro_Precision": prec_macro,
        "Macro_Recall": rec_macro,
        "Macro_F1": f1_macro,
        "Weighted_Precision": prec_weighted,
        "Weighted_Recall": rec_weighted,
        "Weighted_F1": f1_weighted,
        "AUC_weighted_OVR": auc
    }
def save_confusion_matrix(y_true, y_pred, class_names, model_name):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm[i, j]
            if value > 0:
                ax.text(j, i, str(value), ha="center", va="center", fontsize=7)
    plt.tight_layout()
    png_path = OUTPUT_DIR / f"confusion_matrix_{model_name}.png"
    svg_path = OUTPUT_DIR / f"confusion_matrix_{model_name}.svg"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()
def save_normalized_confusion_matrix(y_true, y_pred, class_names, model_name):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-12)
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm_norm)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            value = cm_norm[i, j]
            if value >= 0.01:
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7)
    plt.tight_layout()
    png_path = OUTPUT_DIR / f"normalized_confusion_matrix_{model_name}.png"
    svg_path = OUTPUT_DIR / f"normalized_confusion_matrix_{model_name}.svg"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()
df = load_dataset(data_files, max_rows=MAX_ROWS)
print("Loaded dataset shape:", df.shape)
X, y, class_names, label_encoder = preprocess_dataset(df)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
models = {
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            n_jobs=-1,
            multi_class="auto"
        ))
    ]),
    "RandomForest": RandomForestClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        random_state=RANDOM_STATE,
        max_iter=150
    )
}
results = []
for model_name, model in models.items():
    print("\nTraining:", model_name)
    start_train = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_train
    start_pred = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start_pred
    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
        except Exception:
            y_proba = None
    metrics = compute_metrics(y_test, y_pred, y_proba=y_proba)
    latency_ms = (pred_time / len(X_test)) * 1000
    row = {
        "Model": model_name,
        "Task": TASK,
        "Train_time_seconds": train_time,
        "Prediction_time_seconds": pred_time,
        "Inference_latency_ms_per_sample": latency_ms,
        **metrics
    }
    results.append(row)
    report = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        zero_division=0
    )
    with open(OUTPUT_DIR / f"classification_report_{model_name}.txt", "w", encoding="utf-8") as f:
        f.write(report)
    save_confusion_matrix(y_test, y_pred, class_names, model_name)
    save_normalized_confusion_matrix(y_test, y_pred, class_names, model_name)
    print(pd.Series(row))
results_df = pd.DataFrame(results)
percent_cols = [
    "Accuracy",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1",
    "Weighted_Precision",
    "Weighted_Recall",
    "Weighted_F1",
    "AUC_weighted_OVR"
]
results_percent = results_df.copy()
for c in percent_cols:
    if c in results_percent.columns:
        results_percent[c] = results_percent[c] * 100
results_df.to_csv(OUTPUT_DIR / "multiclass_results_raw.csv", index=False)
results_percent.to_csv(OUTPUT_DIR / "multiclass_results_percent_for_manuscript.csv", index=False)
class_distribution = pd.DataFrame({
    "Class": class_names,
    "Encoded_Label": list(range(len(class_names))),
    "Total_Count": pd.Series(y).value_counts().sort_index().values
})
class_distribution.to_csv(OUTPUT_DIR / "class_distribution.csv", index=False)
metadata = {
    "dataset": KAGGLE_DATASET,
    "task": TASK,
    "max_rows": MAX_ROWS,
    "n_samples_total": int(len(X)),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "n_features": int(X.shape[1]),
    "class_names": class_names,
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE
}
with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)
print("\nManuscript-ready multiclass results:")
display(results_percent)
print("\nClass distribution:")
display(class_distribution)
zip_name = "agentshield_multiclass_colab_results.zip"
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file in OUTPUT_DIR.rglob("*"):
        zipf.write(file, arcname=file.name)
files.download(zip_name)
print("\nDone. Downloaded:", zip_name)

from IPython.display import Image
hist_confusion_matrix_path = OUTPUT_DIR / "confusion_matrix_HistGradientBoosting.png"
Image(filename=hist_confusion_matrix_path)

plt.figure(figsize=(10, 6))
ax = sns.scatterplot(
    x='Train_time_seconds', 
    y='Accuracy', 
    hue='Model', 
    size='Accuracy', # Use Accuracy to vary point size for better visual distinction
    sizes=(50, 400), # Range of marker sizes
    data=results_percent, 
    palette='deep', 
    legend='full'
)
for line in range(0, results_percent.shape[0]):
     ax.text(results_percent.iloc[line]['Train_time_seconds'] * 1.02, 
             results_percent.iloc[line]['Accuracy'], 
             results_percent.iloc[line]['Model'], 
             horizontalalignment='left', 
             size='medium', 
             color='black', 
             weight='semibold')
plt.title('Training Time vs. Accuracy for All Models')
plt.xlabel('Training Time (seconds)')
plt.ylabel('Accuracy (%)')
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

importances = models['RandomForest'].feature_importances_
feature_names = X_train.columns
feature_importances = pd.Series(importances, index=feature_names)
top_n = 20
top_features = feature_importances.nlargest(top_n)
plt.figure(figsize=(12, 8))
sns.barplot(x=top_features.values, y=top_features.index, palette='viridis')
plt.title(f'Top {top_n} Feature Importances for Random Forest Model')
plt.xlabel('Importance')
plt.ylabel('Feature Name')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

import os
import re
import json
import time
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import kagglehub
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from google.colab import files
warnings.filterwarnings("ignore")
KAGGLE_DATASET = "dhoogla/csecicids2018"
MAX_ROWS = 250000
RANDOM_STATE = 42
TEST_SIZE = 0.15
TASK = "binary"   # keep binary for robustness; change to multiclass if needed
OUTPUT_DIR = Path("agentshield_robustness_results")
OUTPUT_DIR.mkdir(exist_ok=True)
print("Downloading Kaggle dataset...")
dataset_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
print("Dataset path:", dataset_path)
csv_files = list(dataset_path.rglob("*.csv"))
print("CSV files found:", len(csv_files))
if len(csv_files) == 0:
    raise FileNotFoundError("No CSV files found.")
def clean_column_name(col):
    col = str(col).strip()
    col = re.sub(r"\s+", "_", col)
    col = col.replace("/", "_")
    return col
def find_label_column(df):
    possible = ["Label", "label", "LABEL", "Class", "class", "Attack", "attack"]
    for c in possible:
        if c in df.columns:
            return c
    for c in df.columns:
        if "label" in c.lower() or "attack" in c.lower() or "class" in c.lower():
            return c
    raise ValueError("Could not find label column.")
def load_dataset(csv_files, max_rows=None):
    frames = []
    rows_loaded = 0
    for file in csv_files:
        try:
            print("Reading:", file.name)
            df_part = pd.read_csv(file, low_memory=False)
            df_part.columns = [clean_column_name(c) for c in df_part.columns]
            find_label_column(df_part)
            df_part = df_part.dropna(axis=1, how="all")
            frames.append(df_part)
            rows_loaded += len(df_part)
            if max_rows is not None and rows_loaded >= max_rows:
                break
        except Exception as e:
            print("Skipped:", file.name, "| Reason:", e)
    if len(frames) == 0:
        raise RuntimeError("No readable CSV files loaded.")
    df = pd.concat(frames, axis=0, ignore_index=True)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=RANDOM_STATE).reset_index(drop=True)
    return df
def preprocess_dataset(df, task="binary"):
    label_col = find_label_column(df)
    print("Detected label column:", label_col)
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.dropna(subset=[label_col])
    df[label_col] = df[label_col].astype(str).str.strip()
    if task == "binary":
        y = df[label_col].apply(lambda x: 0 if x.lower() == "benign" else 1).values
        class_names = ["Benign", "Attack"]
    else:
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y = le.fit_transform(df[label_col])
        class_names = list(le.classes_)
    X = df.drop(columns=[label_col])
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    missing_ratio = X.isna().mean()
    X = X.loc[:, missing_ratio < 0.5]
    X = X.fillna(X.median(numeric_only=True))
    nunique = X.nunique()
    X = X.loc[:, nunique > 1]
    print("Final feature shape:", X.shape)
    print("Class distribution:")
    print(pd.Series(y).value_counts())
    return X, y, class_names
def evaluate_model(model, X_train, X_test, y_train, y_test, average="binary"):
    start_train = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_train
    start_pred = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start_pred
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average=average, zero_division=0)
    rec = recall_score(y_test, y_pred, average=average, zero_division=0)
    f1 = f1_score(y_test, y_pred, average=average, zero_division=0)
    latency_ms = (pred_time / len(X_test)) * 1000
    return {
        "Train_time_seconds": train_time,
        "Prediction_time_seconds": pred_time,
        "Inference_latency_ms_per_sample": latency_ms,
        "Accuracy": acc * 100,
        "Precision": prec * 100,
        "Recall": rec * 100,
        "F1_score": f1 * 100
    }
def add_gaussian_noise(X, noise_level, random_state=42):
    if noise_level == 0:
        return X.copy()
    rng = np.random.default_rng(random_state)
    X_noisy = X.copy().astype(float)
    stds = X_noisy.std(axis=0).replace(0, 1)
    noise = rng.normal(
        loc=0,
        scale=noise_level,
        size=X_noisy.shape
    )
    X_noisy = X_noisy + noise * stds.values
    return X_noisy
def save_line_plot(df, x_col, y_col, group_col, filename, xlabel, ylabel):
    plt.figure(figsize=(8, 5))
    for group in df[group_col].unique():
        temp = df[df[group_col] == group]
        plt.plot(temp[x_col], temp[y_col], marker="o", label=group)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    png_path = OUTPUT_DIR / f"{filename}.png"
    svg_path = OUTPUT_DIR / f"{filename}.svg"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()
df = load_dataset(csv_files, max_rows=MAX_ROWS)
print("Loaded shape:", df.shape)
X, y, class_names = preprocess_dataset(df, task=TASK)
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)
print("Train full:", X_train_full.shape)
print("Test:", X_test.shape)
models = {
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1))
    ]),
    "RandomForest": RandomForestClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        random_state=RANDOM_STATE,
        max_iter=150
    )
}
average = "binary" if TASK == "binary" else "weighted"
training_sizes = [0.20, 0.40, 0.60, 0.80, 1.00]
training_size_results = []
for train_ratio in training_sizes:
    print("\nTraining-size experiment:", train_ratio)
    if train_ratio < 1.0:
        X_train_sub, _, y_train_sub, _ = train_test_split(
            X_train_full,
            y_train_full,
            train_size=train_ratio,
            random_state=RANDOM_STATE,
            stratify=y_train_full
        )
    else:
        X_train_sub = X_train_full.copy()
        y_train_sub = y_train_full.copy()
    for model_name, model in models.items():
        print("Model:", model_name)
        metrics = evaluate_model(
            model,
            X_train_sub,
            X_test,
            y_train_sub,
            y_test,
            average=average
        )
        row = {
            "Experiment": "Training_Size_Robustness",
            "Model": model_name,
            "Training_Size_Percent": int(train_ratio * 100),
            "Training_Samples": len(X_train_sub),
            **metrics
        }
        training_size_results.append(row)
training_size_df = pd.DataFrame(training_size_results)
training_size_df.to_csv(OUTPUT_DIR / "training_size_robustness_results.csv", index=False)
noise_levels = [0.00, 0.05, 0.10, 0.15, 0.20]
noise_results = []
for noise_level in noise_levels:
    print("\nNoise robustness experiment:", noise_level)
    X_test_noisy = add_gaussian_noise(
        X_test,
        noise_level=noise_level,
        random_state=RANDOM_STATE
    )
    for model_name, model in models.items():
        print("Model:", model_name)
        metrics = evaluate_model(
            model,
            X_train_full,
            X_test_noisy,
            y_train_full,
            y_test,
            average=average
        )
        row = {
            "Experiment": "Noise_Robustness",
            "Model": model_name,
            "Noise_Level_Percent": int(noise_level * 100),
            **metrics
        }
        noise_results.append(row)
noise_df = pd.DataFrame(noise_results)
noise_df.to_csv(OUTPUT_DIR / "noise_robustness_results.csv", index=False)
ablation_results = []
for model_name, model in models.items():
    print("\nAblation full model:", model_name)
    metrics = evaluate_model(
        model,
        X_train_full,
        X_test,
        y_train_full,
        y_test,
        average=average
    )
    ablation_results.append({
        "Variant": "Full_Features",
        "Model": model_name,
        "Number_of_Features": X_train_full.shape[1],
        **metrics
    })
feature_variance = X_train_full.var().sort_values(ascending=False)
top_features = feature_variance.head(max(1, int(len(feature_variance) * 0.5))).index.tolist()
X_train_top = X_train_full[top_features]
X_test_top = X_test[top_features]
for model_name, model in models.items():
    print("\nAblation top variance features:", model_name)
    metrics = evaluate_model(
        model,
        X_train_top,
        X_test_top,
        y_train_full,
        y_test,
        average=average
    )
    ablation_results.append({
        "Variant": "Top_50_Percent_Variance_Features",
        "Model": model_name,
        "Number_of_Features": X_train_top.shape[1],
        **metrics
    })
lr_no_scaling = LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1)
metrics = evaluate_model(
    lr_no_scaling,
    X_train_full,
    X_test,
    y_train_full,
    y_test,
    average=average
)
ablation_results.append({
    "Variant": "LogisticRegression_No_Scaling",
    "Model": "LogisticRegression",
    "Number_of_Features": X_train_full.shape[1],
    **metrics
})
reduced_models = {
    "RandomForest_Reduced": RandomForestClassifier(
        n_estimators=50,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "ExtraTrees_Reduced": ExtraTreesClassifier(
        n_estimators=50,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "HistGradientBoosting_Reduced": HistGradientBoostingClassifier(
        random_state=RANDOM_STATE,
        max_iter=50
    )
}
for model_name, model in reduced_models.items():
    print("\nAblation reduced model:", model_name)
    metrics = evaluate_model(
        model,
        X_train_full,
        X_test,
        y_train_full,
        y_test,
        average=average
    )
    ablation_results.append({
        "Variant": "Reduced_Model_Complexity",
        "Model": model_name,
        "Number_of_Features": X_train_full.shape[1],
        **metrics
    })
ablation_df = pd.DataFrame(ablation_results)
ablation_df.to_csv(OUTPUT_DIR / "ablation_results.csv", index=False)
save_line_plot(
    training_size_df,
    x_col="Training_Size_Percent",
    y_col="F1_score",
    group_col="Model",
    filename="training_size_robustness_f1",
    xlabel="Training size (%)",
    ylabel="F1-score (%)"
)
save_line_plot(
    noise_df,
    x_col="Noise_Level_Percent",
    y_col="F1_score",
    group_col="Model",
    filename="noise_robustness_f1",
    xlabel="Noise level (%)",
    ylabel="F1-score (%)"
)
save_line_plot(
    training_size_df,
    x_col="Training_Size_Percent",
    y_col="Accuracy",
    group_col="Model",
    filename="training_size_robustness_accuracy",
    xlabel="Training size (%)",
    ylabel="Accuracy (%)"
)
save_line_plot(
    noise_df,
    x_col="Noise_Level_Percent",
    y_col="Accuracy",
    group_col="Model",
    filename="noise_robustness_accuracy",
    xlabel="Noise level (%)",
    ylabel="Accuracy (%)"
)
metadata = {
    "dataset": KAGGLE_DATASET,
    "task": TASK,
    "max_rows": MAX_ROWS,
    "n_samples_total": int(len(X)),
    "n_train_full": int(len(X_train_full)),
    "n_test": int(len(X_test)),
    "n_features": int(X.shape[1]),
    "class_names": class_names,
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE,
    "experiments": [
        "Training-size robustness",
        "Noise robustness",
        "Ablation study"
    ]
}
with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)
print("\nTraining-size robustness results:")
display(training_size_df)
print("\nNoise robustness results:")
display(noise_df)
print("\nAblation results:")
display(ablation_df)
zip_name = "agentshield_robustness_ablation_results.zip"
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file in OUTPUT_DIR.rglob("*"):
        zipf.write(file, arcname=file.name)
files.download(zip_name)
print("\nDone. Downloaded:", zip_name)

import os
import re
import json
import time
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import kagglehub
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from google.colab import files
warnings.filterwarnings("ignore")
KAGGLE_DATASET = "dhoogla/csecicids2018"
MAX_ROWS = 250000
RANDOM_STATE = 42
TEST_SIZE = 0.15
TASK = "binary"   # keep binary for robustness; change to multiclass if needed
OUTPUT_DIR = Path("agentshield_robustness_results")
OUTPUT_DIR.mkdir(exist_ok=True)
print("Downloading Kaggle dataset...")
dataset_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
print("Dataset path:", dataset_path)
def find_data_files(search_path: Path):
    found = []
    for f in search_path.rglob("*"):
        if f.is_file() and f.suffix.lower() in [".csv", ".parquet"]:
            found.append(f)
    return found
data_files = find_data_files(dataset_path)
print("Number of data files found:", len(data_files))
if len(data_files) == 0:
    raise FileNotFoundError("No data files (.csv or .parquet) found in the dataset folder.")
def clean_column_name(col):
    col = str(col).strip()
    col = re.sub(r"\s+", "_", col)
    col = col.replace("/", "_")
    return col
def find_label_column(df):
    possible = ["Label", "label", "LABEL", "Class", "class", "Attack", "attack"]
    for c in possible:
        if c in df.columns:
            return c
    for c in df.columns:
        if "label" in c.lower() or "attack" in c.lower() or "class" in c.lower():
            return c
    raise ValueError("Could not find label column.")
def load_dataset(data_files, max_rows=None):
    frames = []
    rows_loaded = 0
    for file in data_files:
        try:
            print("Reading:", file.name)
            if file.suffix.lower() == ".csv":
                df_part = pd.read_csv(file, low_memory=False)
            elif file.suffix.lower() == ".parquet":
                df_part = pd.read_parquet(file)
            else:
                print(f"Skipped unsupported file type: {file.name}")
                continue
            df_part.columns = [clean_column_name(c) for c in df_part.columns]
            find_label_column(df_part)
            df_part = df_part.dropna(axis=1, how="all")
            frames.append(df_part)
            rows_loaded += len(df_part)
            if max_rows is not None and rows_loaded >= max_rows:
                break
        except Exception as e:
            print("Skipped:", file.name, "| Reason:", e)
    if len(frames) == 0:
        raise RuntimeError("No readable data files were loaded.")
    df = pd.concat(frames, axis=0, ignore_index=True)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=RANDOM_STATE).reset_index(drop=True)
    return df
def preprocess_dataset(df, task="binary"):
    label_col = find_label_column(df)
    print("Detected label column:", label_col)
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.dropna(subset=[label_col])
    df[label_col] = df[label_col].astype(str).str.strip()
    if task == "binary":
        y = df[label_col].apply(lambda x: 0 if x.lower() == "benign" else 1).values
        class_names = ["Benign", "Attack"]
    else:
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y = le.fit_transform(df[label_col])
        class_names = list(le.classes_)
    X = df.drop(columns=[label_col])
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    missing_ratio = X.isna().mean()
    X = X.loc[:, missing_ratio < 0.5]
    X = X.fillna(X.median(numeric_only=True))
    nunique = X.nunique()
    X = X.loc[:, nunique > 1]
    print("Final feature shape:", X.shape)
    print("Class distribution:")
    print(pd.Series(y).value_counts())
    return X, y, class_names
def evaluate_model(model, X_train, X_test, y_train, y_test, average="binary"):
    start_train = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_train
    start_pred = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start_pred
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average=average, zero_division=0)
    rec = recall_score(y_test, y_pred, average=average, zero_division=0)
    f1 = f1_score(y_test, y_pred, average=average, zero_division=0)
    latency_ms = (pred_time / len(X_test)) * 1000
    return {
        "Train_time_seconds": train_time,
        "Prediction_time_seconds": pred_time,
        "Inference_latency_ms_per_sample": latency_ms,
        "Accuracy": acc * 100,
        "Precision": prec * 100,
        "Recall": rec * 100,
        "F1_score": f1 * 100
    }
def add_gaussian_noise(X, noise_level, random_state=42):
    if noise_level == 0:
        return X.copy()
    rng = np.random.default_rng(random_state)
    X_noisy = X.copy().astype(float)
    stds = X_noisy.std(axis=0).replace(0, 1)
    noise = rng.normal(
        loc=0,
        scale=noise_level,
        size=X_noisy.shape
    )
    X_noisy = X_noisy + noise * stds.values
    return X_noisy
def save_line_plot(df, x_col, y_col, group_col, filename, xlabel, ylabel):
    plt.figure(figsize=(8, 5))
    for group in df[group_col].unique():
        temp = df[df[group_col] == group]
        plt.plot(temp[x_col], temp[y_col], marker="o", label=group)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    png_path = OUTPUT_DIR / f"{filename}.png"
    svg_path = OUTPUT_DIR / f"{filename}.svg"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()
df = load_dataset(data_files, max_rows=MAX_ROWS)
print("Loaded shape:", df.shape)
X, y, class_names = preprocess_dataset(df, task=TASK)
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)
print("Train full:", X_train_full.shape)
print("Test:", X_test.shape)
models = {
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1))
    ]),
    "RandomForest": RandomForestClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        random_state=RANDOM_STATE,
        max_iter=150
    )
}
average = "binary" if TASK == "binary" else "weighted"
training_sizes = [0.20, 0.40, 0.60, 0.80, 1.00]
training_size_results = []
for train_ratio in training_sizes:
    print("\nTraining-size experiment:", train_ratio)
    if train_ratio < 1.0:
        X_train_sub, _, y_train_sub, _ = train_test_split(
            X_train_full,
            y_train_full,
            train_size=train_ratio,
            random_state=RANDOM_STATE,
            stratify=y_train_full
        )
    else:
        X_train_sub = X_train_full.copy()
        y_train_sub = y_train_full.copy()
    for model_name, model in models.items():
        print("Model:", model_name)
        metrics = evaluate_model(
            model,
            X_train_sub,
            X_test,
            y_train_sub,
            y_test,
            average=average
        )
        row = {
            "Experiment": "Training_Size_Robustness",
            "Model": model_name,
            "Training_Size_Percent": int(train_ratio * 100),
            "Training_Samples": len(X_train_sub),
            **metrics
        }
        training_size_results.append(row)
training_size_df = pd.DataFrame(training_size_results)
training_size_df.to_csv(OUTPUT_DIR / "training_size_robustness_results.csv", index=False)
noise_levels = [0.00, 0.05, 0.10, 0.15, 0.20]
noise_results = []
for noise_level in noise_levels:
    print("\nNoise robustness experiment:", noise_level)
    X_test_noisy = add_gaussian_noise(
        X_test,
        noise_level=noise_level,
        random_state=RANDOM_STATE
    )
    for model_name, model in models.items():
        print("Model:", model_name)
        metrics = evaluate_model(
            model,
            X_train_full,
            X_test_noisy,
            y_train_full,
            y_test,
            average=average
        )
        row = {
            "Experiment": "Noise_Robustness",
            "Model": model_name,
            "Noise_Level_Percent": int(noise_level * 100),
            **metrics
        }
        noise_results.append(row)
noise_df = pd.DataFrame(noise_results)
noise_df.to_csv(OUTPUT_DIR / "noise_robustness_results.csv", index=False)
ablation_results = []
for model_name, model in models.items():
    print("\nAblation full model:", model_name)
    metrics = evaluate_model(
        model,
        X_train_full,
        X_test,
        y_train_full,
        y_test,
        average=average
    )
    ablation_results.append({
        "Variant": "Full_Features",
        "Model": model_name,
        "Number_of_Features": X_train_full.shape[1],
        **metrics
    })
feature_variance = X_train_full.var().sort_values(ascending=False)
top_features = feature_variance.head(max(1, int(len(feature_variance) * 0.5))).index.tolist()
X_train_top = X_train_full[top_features]
X_test_top = X_test[top_features]
for model_name, model in models.items():
    print("\nAblation top variance features:", model_name)
    metrics = evaluate_model(
        model,
        X_train_top,
        X_test_top,
        y_train_full,
        y_test,
        average=average
    )
    ablation_results.append({
        "Variant": "Top_50_Percent_Variance_Features",
        "Model": model_name,
        "Number_of_Features": X_train_top.shape[1],
        **metrics
    })
lr_no_scaling = LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1)
metrics = evaluate_model(
    lr_no_scaling,
    X_train_full,
    X_test,
    y_train_full,
    y_test,
    average=average
)
ablation_results.append({
    "Variant": "LogisticRegression_No_Scaling",
    "Model": "LogisticRegression",
    "Number_of_Features": X_train_full.shape[1],
    **metrics
})
reduced_models = {
    "RandomForest_Reduced": RandomForestClassifier(
        n_estimators=50,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "ExtraTrees_Reduced": ExtraTreesClassifier(
        n_estimators=50,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "HistGradientBoosting_Reduced": HistGradientBoostingClassifier(
        random_state=RANDOM_STATE,
        max_iter=50
    )
}
for model_name, model in reduced_models.items():
    print("\nAblation reduced model:", model_name)
    metrics = evaluate_model(
        model,
        X_train_full,
        X_test,
        y_train_full,
        y_test,
        average=average
    )
    ablation_results.append({
        "Variant": "Reduced_Model_Complexity",
        "Model": model_name,
        "Number_of_Features": X_train_full.shape[1],
        **metrics
    })
ablation_df = pd.DataFrame(ablation_results)
ablation_df.to_csv(OUTPUT_DIR / "ablation_results.csv", index=False)
save_line_plot(
    training_size_df,
    x_col="Training_Size_Percent",
    y_col="F1_score",
    group_col="Model",
    filename="training_size_robustness_f1",
    xlabel="Training size (%)",
    ylabel="F1-score (%)"
)
save_line_plot(
    noise_df,
    x_col="Noise_Level_Percent",
    y_col="F1_score",
    group_col="Model",
    filename="noise_robustness_f1",
    xlabel="Noise level (%)",
    ylabel="F1-score (%)"
)
save_line_plot(
    training_size_df,
    x_col="Training_Size_Percent",
    y_col="Accuracy",
    group_col="Model",
    filename="training_size_robustness_accuracy",
    xlabel="Training size (%)",
    ylabel="Accuracy (%)"
)
save_line_plot(
    noise_df,
    x_col="Noise_Level_Percent",
    y_col="Accuracy",
    group_col="Model",
    filename="noise_robustness_accuracy",
    xlabel="Noise level (%)",
    ylabel="Accuracy (%)"
)
metadata = {
    "dataset": KAGGLE_DATASET,
    "task": TASK,
    "max_rows": MAX_ROWS,
    "n_samples_total": int(len(X)),
    "n_train_full": int(len(X_train_full)),
    "n_test": int(len(X_test)),
    "n_features": int(X.shape[1]),
    "class_names": class_names,
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE,
    "experiments": [
        "Training-size robustness",
        "Noise robustness",
        "Ablation study"
    ]
}
with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)
print("\nTraining-size robustness results:")
display(training_size_df)
print("\nNoise robustness results:")
display(noise_df)
print("\nAblation results:")
display(ablation_df)
zip_name = "agentshield_robustness_ablation_results.zip"
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file in OUTPUT_DIR.rglob("*"):
        zipf.write(file, arcname=file.name)
files.download(zip_name)
print("\nDone. Downloaded:", zip_name)

import os
import re
import json
import time
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import kagglehub
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from google.colab import files
warnings.filterwarnings("ignore")
KAGGLE_DATASET = "dhoogla/csecicids2018"
TASK = "multiclass"
MAX_ROWS = 250000
RANDOM_STATE = 42
TEST_SIZE = 0.15
OUTPUT_DIR = Path("agentshield_multiclass_results")
OUTPUT_DIR.mkdir(exist_ok=True)
print("Downloading Kaggle dataset...")
dataset_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
print("Dataset path:", dataset_path)
def find_data_files(search_path: Path):
    found = []
    for f in search_path.rglob("*"):
        if f.is_file() and f.suffix.lower() in [".csv", ".parquet"]:
            found.append(f)
    return found
data_files = find_data_files(dataset_path)
print("Number of data files found:", len(data_files))
if len(data_files) == 0:
    raise FileNotFoundError("No data files (.csv or .parquet) found in the dataset folder.")
def clean_column_name(col):
    col = str(col).strip()
    col = re.sub(r"\s+", "_", col)
    col = col.replace("/", "_")
    return col
def find_label_column(df):
    possible = ["Label", "label", "LABEL", "Class", "class", "Attack", "attack"]
    for c in possible:
        if c in df.columns:
            return c
    for c in df.columns:
        if "label" in c.lower() or "attack" in c.lower() or "class" in c.lower():
            return c
    raise ValueError("Could not find a label column.")
def load_dataset(data_files, max_rows=None):
    frames = []
    rows_loaded = 0
    for file in data_files:
        try:
            print("Reading:", file.name)
            if file.suffix.lower() == ".csv":
                df_part = pd.read_csv(file, low_memory=False)
            elif file.suffix.lower() == ".parquet":
                df_part = pd.read_parquet(file)
            else:
                print(f"Skipped unsupported file type: {file.name}")
                continue
            df_part.columns = [clean_column_name(c) for c in df_part.columns]
            find_label_column(df_part)
            df_part = df_part.dropna(axis=1, how="all")
            frames.append(df_part)
            rows_loaded += len(df_part)
            if max_rows is not None and rows_loaded >= max_rows:
                break
        except Exception as e:
            print("Skipped:", file.name, "| Reason:", e)
    if len(frames) == 0:
        raise RuntimeError("No readable data files were loaded.")
    df = pd.concat(frames, axis=0, ignore_index=True)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=RANDOM_STATE).reset_index(drop=True)
    return df
def preprocess_dataset(df):
    label_col = find_label_column(df)
    print("Detected label column:", label_col)
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.dropna(subset=[label_col])
    df[label_col] = df[label_col].astype(str).str.strip()
    class_counts = df[label_col].value_counts()
    valid_classes = class_counts[class_counts >= 5].index
    df = df[df[label_col].isin(valid_classes)].reset_index(drop=True)
    le = LabelEncoder()
    y = le.fit_transform(df[label_col])
    class_names = list(le.classes_)
    X = df.drop(columns=[label_col])
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    missing_ratio = X.isna().mean()
    X = X.loc[:, missing_ratio < 0.5]
    X = X.fillna(X.median(numeric_only=True))
    nunique = X.nunique()
    X = X.loc[:, nunique > 1]
    print("Final feature shape:", X.shape)
    print("Class names:", class_names)
    print("Class distribution:")
    print(pd.Series(y).value_counts().sort_index())
    return X, y, class_names, le
def compute_metrics(y_true, y_pred, y_proba=None):
    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec_weighted = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec_weighted = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    auc = np.nan
    if y_proba is not None:
        try:
            auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
        except Exception:
            auc = np.nan
    return {
        "Accuracy": acc,
        "Macro_Precision": prec_macro,
        "Macro_Recall": rec_macro,
        "Macro_F1": f1_macro,
        "Weighted_Precision": prec_weighted,
        "Weighted_Recall": rec_weighted,
        "Weighted_F1": f1_weighted,
        "AUC_weighted_OVR": auc
    }
def save_confusion_matrix(y_true, y_pred, class_names, model_name):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm[i, j]
            if value > 0:
                ax.text(j, i, str(value), ha="center", va="center", fontsize=7)
    plt.tight_layout()
    png_path = OUTPUT_DIR / f"confusion_matrix_{model_name}.png"
    svg_path = OUTPUT_DIR / f"confusion_matrix_{model_name}.svg"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()
def save_normalized_confusion_matrix(y_true, y_pred, class_names, model_name):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-12)
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm_norm)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            value = cm_norm[i, j]
            if value >= 0.01:
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7)
    plt.tight_layout()
    png_path = OUTPUT_DIR / f"normalized_confusion_matrix_{model_name}.png"
    svg_path = OUTPUT_DIR / f"normalized_confusion_matrix_{model_name}.svg"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()
df = load_dataset(data_files, max_rows=MAX_ROWS)
print("Loaded dataset shape:", df.shape)
X, y, class_names, label_encoder = preprocess_dataset(df)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
models = {
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            n_jobs=-1,
            multi_class="auto"
        ))
    ]),
    "RandomForest": RandomForestClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        random_state=RANDOM_STATE,
        max_iter=150
    )
}
results = []
for model_name, model in models.items():
    print("\nTraining:", model_name)
    start_train = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_train
    start_pred = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start_pred
    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
        except Exception:
            y_proba = None
    metrics = compute_metrics(y_test, y_pred, y_proba=y_proba)
    latency_ms = (pred_time / len(X_test)) * 1000
    row = {
        "Model": model_name,
        "Task": TASK,
        "Train_time_seconds": train_time,
        "Prediction_time_seconds": pred_time,
        "Inference_latency_ms_per_sample": latency_ms,
        **metrics
    }
    results.append(row)
    report = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        zero_division=0
    )
    with open(OUTPUT_DIR / f"classification_report_{model_name}.txt", "w", encoding="utf-8") as f:
        f.write(report)
    save_confusion_matrix(y_test, y_pred, class_names, model_name)
    save_normalized_confusion_matrix(y_test, y_pred, class_names, model_name)
    print(pd.Series(row))
results_df = pd.DataFrame(results)
percent_cols = [
    "Accuracy",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1",
    "Weighted_Precision",
    "Weighted_Recall",
    "Weighted_F1",
    "AUC_weighted_OVR"
]
results_percent = results_df.copy()
for c in percent_cols:
    if c in results_percent.columns:
        results_percent[c] = results_percent[c] * 100
results_df.to_csv(OUTPUT_DIR / "multiclass_results_raw.csv", index=False)
results_percent.to_csv(OUTPUT_DIR / "multiclass_results_percent_for_manuscript.csv", index=False)
class_distribution = pd.DataFrame({
    "Class": class_names,
    "Encoded_Label": list(range(len(class_names))),
    "Total_Count": pd.Series(y).value_counts().sort_index().values
})
class_distribution.to_csv(OUTPUT_DIR / "class_distribution.csv", index=False)
metadata = {
    "dataset": KAGGLE_DATASET,
    "task": TASK,
    "max_rows": MAX_ROWS,
    "n_samples_total": int(len(X)),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "n_features": int(X.shape[1]),
    "class_names": class_names,
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE
}
with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)
print("\nManuscript-ready multiclass results:")
display(results_percent)
print("\nClass distribution:")
display(class_distribution)
zip_name = "agentshield_multiclass_colab_results.zip"
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file in OUTPUT_DIR.rglob("*"):
        zipf.write(file, arcname=file.name)
files.download(zip_name)
print("\nDone. Downloaded:", zip_name)

import os
import re
import json
import time
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import kagglehub
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from google.colab import files
warnings.filterwarnings("ignore")
KAGGLE_DATASET = "dhoogla/csecicids2018"
SAMPLING_MODE = "balanced_per_class"   # options: "balanced_per_class", "all"
MAX_PER_CLASS = 30000
MIN_CLASS_COUNT = 10
TEST_SIZE = 0.15
RANDOM_STATE = 42
OUTPUT_DIR = Path("agentshield_full_multiclass_results")
OUTPUT_DIR.mkdir(exist_ok=True)
print("Downloading Kaggle dataset...")
dataset_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
print("Dataset path:", dataset_path)
csv_files = sorted(list(dataset_path.rglob("*.csv")))
print("Number of CSV files found:", len(csv_files))
if len(csv_files) == 0:
    raise FileNotFoundError("No CSV files found in the dataset folder.")
for f in csv_files:
    print(" -", f.name)
def clean_column_name(col):
    col = str(col).strip()
    col = re.sub(r"\s+", "_", col)
    col = col.replace("/", "_")
    col = col.replace("-", "_")
    return col
def find_label_column(df):
    possible = ["Label", "label", "LABEL", "Class", "class", "Attack", "attack"]
    for c in possible:
        if c in df.columns:
            return c
    for c in df.columns:
        c_low = c.lower()
        if "label" in c_low or "attack" in c_low or "class" in c_low:
            return c
    raise ValueError("Could not find a label column.")
def normalize_label_name(x):
    x = str(x).strip()
    x = re.sub(r"\s+", " ", x)
    replacements = {
        "Benign": "Benign",
        "BENIGN": "Benign",
        "benign": "Benign",
        "DoS attacks-Hulk": "DoS attacks-Hulk",
        "DoS attacks-SlowHTTPTest": "DoS attacks-SlowHTTPTest",
        "DoS attacks-Slowloris": "DoS attacks-Slowloris",
        "DDOS attack-HOIC": "DDoS attack-HOIC",
        "DDoS attacks-LOIC-HTTP": "DDoS attacks-LOIC-HTTP",
        "DDOS attack-LOIC-UDP": "DDoS attack-LOIC-UDP"
    }
    return replacements.get(x, x)
def read_one_csv(file):
    df = pd.read_csv(file, low_memory=False)
    df.columns = [clean_column_name(c) for c in df.columns]
    label_col = find_label_column(df)
    df = df.dropna(axis=1, how="all")
    df[label_col] = df[label_col].astype(str).apply(normalize_label_name)
    return df, label_col
def load_all_csvs(csv_files):
    frames = []
    all_labels = []
    for file in csv_files:
        try:
            print("\nReading:", file.name)
            df_part, label_col = read_one_csv(file)
            print("Shape:", df_part.shape)
            print("Label column:", label_col)
            print(df_part[label_col].value_counts().head(20))
            frames.append(df_part)
            all_labels.append(label_col)
        except Exception as e:
            print("Skipped:", file.name, "| Reason:", e)
    if len(frames) == 0:
        raise RuntimeError("No readable CSV files were loaded.")
    unified_frames = []
    for df_part, label_col in zip(frames, all_labels):
        if label_col != "Label":
            df_part = df_part.rename(columns={label_col: "Label"})
        unified_frames.append(df_part)
    df = pd.concat(unified_frames, axis=0, ignore_index=True, sort=False)
    df = df.loc[:, ~df.columns.duplicated()]
    return df
def class_aware_sample(df, label_col="Label", max_per_class=30000, min_class_count=10):
    counts = df[label_col].value_counts()
    valid_classes = counts[counts >= min_class_count].index.tolist()
    print("\nClasses before filtering:")
    print(counts)
    df = df[df[label_col].isin(valid_classes)].copy()
    sampled_parts = []
    for cls, group in df.groupby(label_col):
        n = min(len(group), max_per_class)
        sampled = group.sample(n=n, random_state=RANDOM_STATE)
        sampled_parts.append(sampled)
    sampled_df = pd.concat(sampled_parts, axis=0, ignore_index=True)
    sampled_df = sampled_df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
    print("\nClass distribution after class-aware sampling:")
    print(sampled_df[label_col].value_counts())
    return sampled_df
def preprocess_multiclass(df):
    label_col = "Label"
    if label_col not in df.columns:
        label_col = find_label_column(df)
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.dropna(subset=[label_col])
    df[label_col] = df[label_col].astype(str).apply(normalize_label_name)
    class_counts = df[label_col].value_counts()
    valid_classes = class_counts[class_counts >= MIN_CLASS_COUNT].index
    df = df[df[label_col].isin(valid_classes)].reset_index(drop=True)
    le = LabelEncoder()
    y = le.fit_transform(df[label_col])
    class_names = list(le.classes_)
    X = df.drop(columns=[label_col])
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    missing_ratio = X.isna().mean()
    X = X.loc[:, missing_ratio < 0.5]
    X = X.fillna(X.median(numeric_only=True))
    nunique = X.nunique(dropna=True)
    X = X.loc[:, nunique > 1]
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))
    print("\nFinal dataset shape:", X.shape)
    print("Number of classes:", len(class_names))
    print("Class names:")
    for i, c in enumerate(class_names):
        print(i, ":", c)
    print("\nEncoded class distribution:")
    print(pd.Series(y).value_counts().sort_index())
    return X, y, class_names, le, df[label_col].value_counts()
def compute_metrics(y_true, y_pred, y_proba=None):
    acc = accuracy_score(y_true, y_pred)
    macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    weighted_recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    auc = np.nan
    if y_proba is not None:
        try:
            auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
        except Exception:
            auc = np.nan
    return {
        "Accuracy": acc,
        "Macro_Precision": macro_precision,
        "Macro_Recall": macro_recall,
        "Macro_F1": macro_f1,
        "Weighted_Precision": weighted_precision,
        "Weighted_Recall": weighted_recall,
        "Weighted_F1": weighted_f1,
        "AUC_weighted_OVR": auc
    }
def save_confusion_matrix(y_true, y_pred, class_names, model_name, normalized=False):
    cm = confusion_matrix(y_true, y_pred)
    if normalized:
        cm_display = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-12)
        filename_prefix = "normalized_confusion_matrix"
        value_format = ".2f"
    else:
        cm_display = cm
        filename_prefix = "confusion_matrix"
        value_format = "d"
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm_display)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    if len(class_names) <= 15:
        for i in range(cm_display.shape[0]):
            for j in range(cm_display.shape[1]):
                value = cm_display[i, j]
                if normalized:
                    if value >= 0.01:
                        ax.text(j, i, format(value, value_format),
                                ha="center", va="center", fontsize=7)
                else:
                    if value > 0:
                        ax.text(j, i, format(int(value), value_format),
                                ha="center", va="center", fontsize=7)
    plt.tight_layout()
    png_path = OUTPUT_DIR / f"{filename_prefix}_{model_name}.png"
    svg_path = OUTPUT_DIR / f"{filename_prefix}_{model_name}.svg"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()
def save_class_distribution_plot(class_distribution):
    plot_df = class_distribution.sort_values("Total_Count", ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(6, len(plot_df) * 0.45)))
    ax.barh(plot_df["Class"], plot_df["Total_Count"])
    ax.set_xlabel("Number of samples")
    ax.set_ylabel("Class")
    plt.tight_layout()
    png_path = OUTPUT_DIR / "class_distribution.png"
    svg_path = OUTPUT_DIR / "class_distribution.svg"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()
df_all = load_all_csvs(csv_files)
print("\nCombined raw shape:", df_all.shape)
if "Label" not in df_all.columns:
    detected_label = find_label_column(df_all)
    df_all = df_all.rename(columns={detected_label: "Label"})
df_all["Label"] = df_all["Label"].astype(str).apply(normalize_label_name)
print("\nCombined class distribution before sampling:")
print(df_all["Label"].value_counts())
if SAMPLING_MODE == "balanced_per_class":
    df_work = class_aware_sample(
        df_all,
        label_col="Label",
        max_per_class=MAX_PER_CLASS,
        min_class_count=MIN_CLASS_COUNT
    )
elif SAMPLING_MODE == "all":
    df_work = df_all.copy()
else:
    raise ValueError("SAMPLING_MODE must be 'balanced_per_class' or 'all'.")
print("\nWorking dataset shape:", df_work.shape)
X, y, class_names, label_encoder, original_class_counts = preprocess_multiclass(df_work)
encoded_counts = pd.Series(y).value_counts()
if encoded_counts.min() < 2:
    raise ValueError("At least one class has fewer than 2 samples. Increase MIN_CLASS_COUNT or adjust sampling.")
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)
print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)
models = {
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            n_jobs=-1
        ))
    ]),
    "RandomForest": RandomForestClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        random_state=RANDOM_STATE,
        max_iter=150
    )
}
results = []
for model_name, model in models.items():
    print("\n=================================================")
    print("Training:", model_name)
    print("=================================================")
    start_train = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_train
    start_pred = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start_pred
    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
        except Exception:
            y_proba = None
    metrics = compute_metrics(y_test, y_pred, y_proba=y_proba)
    latency_ms = (pred_time / len(X_test)) * 1000
    row = {
        "Model": model_name,
        "Task": "multiclass_all_classes",
        "Sampling_Mode": SAMPLING_MODE,
        "Max_Per_Class": MAX_PER_CLASS,
        "Train_time_seconds": train_time,
        "Prediction_time_seconds": pred_time,
        "Inference_latency_ms_per_sample": latency_ms,
        **metrics
    }
    results.append(row)
    report = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        zero_division=0
    )
    with open(OUTPUT_DIR / f"classification_report_{model_name}.txt", "w", encoding="utf-8") as f:
        f.write(report)
    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
    pd.DataFrame(report_dict).transpose().to_csv(
        OUTPUT_DIR / f"classification_report_{model_name}.csv"
    )
    save_confusion_matrix(y_test, y_pred, class_names, model_name, normalized=False)
    save_confusion_matrix(y_test, y_pred, class_names, model_name, normalized=True)
    print(pd.Series(row))
results_df = pd.DataFrame(results)
percent_cols = [
    "Accuracy",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1",
    "Weighted_Precision",
    "Weighted_Recall",
    "Weighted_F1",
    "AUC_weighted_OVR"
]
results_percent = results_df.copy()
for c in percent_cols:
    if c in results_percent.columns:
        results_percent[c] = results_percent[c] * 100
results_df.to_csv(OUTPUT_DIR / "full_multiclass_results_raw.csv", index=False)
results_percent.to_csv(OUTPUT_DIR / "full_multiclass_results_percent_for_manuscript.csv", index=False)
class_distribution = pd.DataFrame({
    "Class": class_names,
    "Encoded_Label": list(range(len(class_names))),
    "Total_Count": pd.Series(y).value_counts().sort_index().values,
    "Train_Count": pd.Series(y_train).value_counts().sort_index().values,
    "Test_Count": pd.Series(y_test).value_counts().sort_index().values
})
class_distribution.to_csv(OUTPUT_DIR / "class_distribution.csv", index=False)
save_class_distribution_plot(class_distribution)
pd.DataFrame({"Feature": X.columns}).to_csv(OUTPUT_DIR / "features_used.csv", index=False)
metadata = {
    "dataset": KAGGLE_DATASET,
    "sampling_mode": SAMPLING_MODE,
    "max_per_class": MAX_PER_CLASS,
    "min_class_count": MIN_CLASS_COUNT,
    "n_samples_total": int(len(X)),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "n_features": int(X.shape[1]),
    "n_classes": int(len(class_names)),
    "class_names": class_names,
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE,
    "csv_files_loaded": [str(f.name) for f in csv_files]
}
with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)
print("\n=================================================")
print("Manuscript-ready full multiclass results")
print("=================================================")
display(results_percent)
print("\n=================================================")
print("Class distribution")
print("=================================================")
display(class_distribution)
zip_name = "agentshield_full_multiclass_all_classes_results.zip"
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file in OUTPUT_DIR.rglob("*"):
        zipf.write(file, arcname=file.name)
files.download(zip_name)
print("\nDone. Downloaded:", zip_name)

import os
import re
import json
import time
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import kagglehub
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from google.colab import files
warnings.filterwarnings("ignore")
KAGGLE_DATASET = "dhoogla/csecicids2018"
SAMPLING_MODE = "balanced_per_class"   # options: "balanced_per_class", "all"
MAX_PER_CLASS = 30000
MIN_CLASS_COUNT = 10
TEST_SIZE = 0.15
RANDOM_STATE = 42
OUTPUT_DIR = Path("agentshield_full_multiclass_results")
OUTPUT_DIR.mkdir(exist_ok=True)
print("Downloading Kaggle dataset...")
dataset_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
print("Dataset path:", dataset_path)
def find_data_files(search_path: Path):
    found = []
    for f in search_path.rglob("*"):
        if f.is_file() and f.suffix.lower() in [".csv", ".parquet"]:
            found.append(f)
    return found
data_files = find_data_files(dataset_path)
print("Number of data files found:", len(data_files))
if len(data_files) == 0:
    raise FileNotFoundError("No data files (.csv or .parquet) found in the dataset folder.")
for f in data_files:
    print(" -", f.name)
def clean_column_name(col):
    col = str(col).strip()
    col = re.sub(r"\s+", "_", col)
    col = col.replace("/", "_")
    col = col.replace("-", "_")
    return col
def find_label_column(df):
    possible = ["Label", "label", "LABEL", "Class", "class", "Attack", "attack"]
    for c in possible:
        if c in df.columns:
            return c
    for c in df.columns:
        c_low = c.lower()
        if "label" in c_low or "attack" in c_low or "class" in c_low:
            return c
    raise ValueError("Could not find a label column.")
def normalize_label_name(x):
    x = str(x).strip()
    x = re.sub(r"\s+", " ", x)
    replacements = {
        "Benign": "Benign",
        "BENIGN": "Benign",
        "benign": "Benign",
        "DoS attacks-Hulk": "DoS attacks-Hulk",
        "DoS attacks-SlowHTTPTest": "DoS attacks-SlowHTTPTest",
        "DoS attacks-Slowloris": "DoS attacks-Slowloris",
        "DDOS attack-HOIC": "DDoS attack-HOIC",
        "DDoS attacks-LOIC-HTTP": "DDoS attacks-LOIC-HTTP",
        "DDOS attack-LOIC-UDP": "DDoS attack-LOIC-UDP"
    }
    return replacements.get(x, x)
def read_one_data_file(file): # Renamed function
    if file.suffix.lower() == ".csv":
        df = pd.read_csv(file, low_memory=False)
    elif file.suffix.lower() == ".parquet":
        df = pd.read_parquet(file)
    else:
        raise ValueError(f"Unsupported file type: {file.name}")
    df.columns = [clean_column_name(c) for c in df.columns]
    label_col = find_label_column(df)
    df = df.dropna(axis=1, how="all")
    df[label_col] = df[label_col].astype(str).apply(normalize_label_name)
    return df, label_col
def load_all_data_files(data_files): # Renamed function and parameter
    frames = []
    all_labels = []
    for file in data_files:
        try:
            print("\nReading:", file.name)
            df_part, label_col = read_one_data_file(file) # Call read_one_data_file
            print("Shape:", df_part.shape)
            print("Label column:", label_col)
            print(df_part[label_col].value_counts().head(20))
            frames.append(df_part)
            all_labels.append(label_col)
        except Exception as e:
            print("Skipped:", file.name, "| Reason:", e)
    if len(frames) == 0:
        raise RuntimeError("No readable data files were loaded.")
    unified_frames = []
    for df_part, label_col in zip(frames, all_labels):
        if label_col != "Label":
            df_part = df_part.rename(columns={label_col: "Label"})
        unified_frames.append(df_part)
    df = pd.concat(unified_frames, axis=0, ignore_index=True, sort=False)
    df = df.loc[:, ~df.columns.duplicated()]
    return df
def class_aware_sample(df, label_col="Label", max_per_class=30000, min_class_count=10):
    counts = df[label_col].value_counts()
    valid_classes = counts[counts >= min_class_count].index.tolist()
    print("\nClasses before filtering:")
    print(counts)
    df = df[df[label_col].isin(valid_classes)].copy()
    sampled_parts = []
    for cls, group in df.groupby(label_col):
        n = min(len(group), max_per_class)
        sampled = group.sample(n=n, random_state=RANDOM_STATE)
        sampled_parts.append(sampled)
    sampled_df = pd.concat(sampled_parts, axis=0, ignore_index=True)
    sampled_df = sampled_df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
    print("\nClass distribution after class-aware sampling:")
    print(sampled_df[label_col].value_counts())
    return sampled_df
def preprocess_multiclass(df):
    label_col = "Label"
    if label_col not in df.columns:
        label_col = find_label_column(df)
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.dropna(subset=[label_col])
    df[label_col] = df[label_col].astype(str).apply(normalize_label_name)
    class_counts = df[label_col].value_counts()
    valid_classes = class_counts[class_counts >= MIN_CLASS_COUNT].index
    df = df[df[label_col].isin(valid_classes)].reset_index(drop=True)
    le = LabelEncoder()
    y = le.fit_transform(df[label_col])
    class_names = list(le.classes_)
    X = df.drop(columns=[label_col])
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    missing_ratio = X.isna().mean()
    X = X.loc[:, missing_ratio < 0.5]
    X = X.fillna(X.median(numeric_only=True))
    nunique = X.nunique(dropna=True)
    X = X.loc[:, nunique > 1]
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))
    print("\nFinal dataset shape:", X.shape)
    print("Number of classes:", len(class_names))
    print("Class names:")
    for i, c in enumerate(class_names):
        print(i, ":", c)
    print("\nEncoded class distribution:")
    print(pd.Series(y).value_counts().sort_index())
    return X, y, class_names, le, df[label_col].value_counts()
def compute_metrics(y_true, y_pred, y_proba=None):
    acc = accuracy_score(y_true, y_pred)
    macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    weighted_recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    auc = np.nan
    if y_proba is not None:
        try:
            auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
        except Exception:
            auc = np.nan
    return {
        "Accuracy": acc,
        "Macro_Precision": macro_precision,
        "Macro_Recall": macro_recall,
        "Macro_F1": macro_f1,
        "Weighted_Precision": weighted_precision,
        "Weighted_Recall": weighted_recall,
        "Weighted_F1": weighted_f1,
        "AUC_weighted_OVR": auc
    }
def save_confusion_matrix(y_true, y_pred, class_names, model_name, normalized=False):
    cm = confusion_matrix(y_true, y_pred)
    if normalized:
        cm_display = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-12)
        filename_prefix = "normalized_confusion_matrix"
        value_format = ".2f"
    else:
        cm_display = cm
        filename_prefix = "confusion_matrix"
        value_format = "d"
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm_display)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    if len(class_names) <= 15:
        for i in range(cm_display.shape[0]):
            for j in range(cm_display.shape[1]):
                value = cm_display[i, j]
                if normalized:
                    if value >= 0.01:
                        ax.text(j, i, format(value, value_format),
                                ha="center", va="center", fontsize=7)
                else:
                    if value > 0:
                        ax.text(j, i, format(int(value), value_format),
                                ha="center", va="center", fontsize=7)
    plt.tight_layout()
    png_path = OUTPUT_DIR / f"{filename_prefix}_{model_name}.png"
    svg_path = OUTPUT_DIR / f"{filename_prefix}_{model_name}.svg"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()
def save_class_distribution_plot(class_distribution):
    plot_df = class_distribution.sort_values("Total_Count", ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(6, len(plot_df) * 0.45)))
    ax.barh(plot_df["Class"], plot_df["Total_Count"])
    ax.set_xlabel("Number of samples")
    ax.set_ylabel("Class")
    plt.tight_layout()
    png_path = OUTPUT_DIR / "class_distribution.png"
    svg_path = OUTPUT_DIR / "class_distribution.svg"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()
df_all = load_all_data_files(data_files)
print("\nCombined raw shape:", df_all.shape)
if "Label" not in df_all.columns:
    detected_label = find_label_column(df_all)
    df_all = df_all.rename(columns={detected_label: "Label"})
df_all["Label"] = df_all["Label"].astype(str).apply(normalize_label_name)
print("\nCombined class distribution before sampling:")
print(df_all["Label"].value_counts())
if SAMPLING_MODE == "balanced_per_class":
    df_work = class_aware_sample(
        df_all,
        label_col="Label",
        max_per_class=MAX_PER_CLASS,
        min_class_count=MIN_CLASS_COUNT
    )
elif SAMPLING_MODE == "all":
    df_work = df_all.copy()
else:
    raise ValueError("SAMPLING_MODE must be 'balanced_per_class' or 'all'.")
print("\nWorking dataset shape:", df_work.shape)
X, y, class_names, label_encoder, original_class_counts = preprocess_multiclass(df_work)
encoded_counts = pd.Series(y).value_counts()
if encoded_counts.min() < 2:
    raise ValueError("At least one class has fewer than 2 samples. Increase MIN_CLASS_COUNT or adjust sampling.")
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)
print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)
models = {
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            n_jobs=-1
        ))
    ]),
    "RandomForest": RandomForestClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=150,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        random_state=RANDOM_STATE,
        max_iter=150
    )
}
results = []
for model_name, model in models.items():
    print("\n=================================================")
    print("Training:", model_name)
    print("=================================================")
    start_train = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_train
    start_pred = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start_pred
    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
        except Exception:
            y_proba = None
    metrics = compute_metrics(y_test, y_pred, y_proba=y_proba)
    latency_ms = (pred_time / len(X_test)) * 1000
    row = {
        "Model": model_name,
        "Task": "multiclass_all_classes",
        "Sampling_Mode": SAMPLING_MODE,
        "Max_Per_Class": MAX_PER_CLASS,
        "Train_time_seconds": train_time,
        "Prediction_time_seconds": pred_time,
        "Inference_latency_ms_per_sample": latency_ms,
        **metrics
    }
    results.append(row)
    report = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        zero_division=0
    )
    with open(OUTPUT_DIR / f"classification_report_{model_name}.txt", "w", encoding="utf-8") as f:
        f.write(report)
    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
    pd.DataFrame(report_dict).transpose().to_csv(
        OUTPUT_DIR / f"classification_report_{model_name}.csv"
    )
    save_confusion_matrix(y_test, y_pred, class_names, model_name, normalized=False)
    save_confusion_matrix(y_test, y_pred, class_names, model_name, normalized=True)
    print(pd.Series(row))
results_df = pd.DataFrame(results)
percent_cols = [
    "Accuracy",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1",
    "Weighted_Precision",
    "Weighted_Recall",
    "Weighted_F1",
    "AUC_weighted_OVR"
]
results_percent = results_df.copy()
for c in percent_cols:
    if c in results_percent.columns:
        results_percent[c] = results_percent[c] * 100
results_df.to_csv(OUTPUT_DIR / "full_multiclass_results_raw.csv", index=False)
results_percent.to_csv(OUTPUT_DIR / "full_multiclass_results_percent_for_manuscript.csv", index=False)
class_distribution = pd.DataFrame({
    "Class": class_names,
    "Encoded_Label": list(range(len(class_names))),
    "Total_Count": pd.Series(y).value_counts().sort_index().values,
    "Train_Count": pd.Series(y_train).value_counts().sort_index().values,
    "Test_Count": pd.Series(y_test).value_counts().sort_index().values
})
class_distribution.to_csv(OUTPUT_DIR / "class_distribution.csv", index=False)
save_class_distribution_plot(class_distribution)
pd.DataFrame({"Feature": X.columns}).to_csv(OUTPUT_DIR / "features_used.csv", index=False)
metadata = {
    "dataset": KAGGLE_DATASET,
    "sampling_mode": SAMPLING_MODE,
    "max_per_class": MAX_PER_CLASS,
    "min_class_count": MIN_CLASS_COUNT,
    "n_samples_total": int(len(X)),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "n_features": int(X.shape[1]),
    "n_classes": int(len(class_names)),
    "class_names": class_names,
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE,
    "csv_files_loaded": [str(f.name) for f in data_files] # Changed from csv_files to data_files
}
with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)
print("\n=================================================")
print("Manuscript-ready full multiclass results")
print("=================================================")
display(results_percent)
print("\n=================================================")
print("Class distribution")
print("=================================================")
display(class_distribution)
zip_name = "agentshield_full_multiclass_all_classes_results.zip"
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file in OUTPUT_DIR.rglob("*"):
        zipf.write(file, arcname=file.name)
files.download(zip_name)
print("\nDone. Downloaded:", zip_name)

from IPython.display import Image
rf_confusion_matrix_path = OUTPUT_DIR / "confusion_matrix_RandomForest.png"
Image(filename=rf_confusion_matrix_path)

from IPython.display import Image
ext_confusion_matrix_path = OUTPUT_DIR / "confusion_matrix_ExtraTrees.png"
Image(filename=ext_confusion_matrix_path)

from IPython.display import Image
logistic_regression_confusion_matrix_path = OUTPUT_DIR / "confusion_matrix_LogisticRegression.png"
Image(filename=logistic_regression_confusion_matrix_path)

extra_trees_report_path = OUTPUT_DIR / "classification_report_ExtraTrees.txt"
with open(extra_trees_report_path, "r", encoding="utf-8") as f:
    report_content = f.read()
print(report_content)

logistic_regression_report_path = OUTPUT_DIR / "classification_report_LogisticRegression.txt"
with open(logistic_regression_report_path, "r", encoding="utf-8") as f:
    report_content = f.read()
print(report_content)

plt.figure(figsize=(14, 8))
sns.barplot(x='Model', y='F1_score', hue='Variant', data=ablation_df, palette='viridis')
plt.title('F1-score Performance Across Ablation Variants')
plt.xlabel('Model')
plt.ylabel('F1-score (%)')
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(title='Ablation Variant', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

from IPython.display import Image
hist_normalized_confusion_matrix_path = OUTPUT_DIR / "normalized_confusion_matrix_HistGradientBoosting.png"
Image(filename=hist_normalized_confusion_matrix_path)

plt.figure(figsize=(14, 8))
sns.barplot(x='Model', y='Accuracy', hue='Variant', data=ablation_df, palette='viridis')
plt.title('Accuracy Performance Across Ablation Variants')
plt.xlabel('Model')
plt.ylabel('Accuracy (%)')
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(title='Ablation Variant', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
sns.barplot(x='Model', y='Accuracy', data=results_percent, palette='viridis')
plt.title('Multiclass Model Accuracy Comparison')
plt.xlabel('Model')
plt.ylabel('Accuracy (%)')
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
sns.barplot(x='Model', y='Macro_F1', data=results_percent, palette='magma')
plt.title('Multiclass Model Macro F1-score Comparison')
plt.xlabel('Model')
plt.ylabel('Macro F1-score (%)')
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
sns.barplot(x='Model', y='Weighted_F1', data=results_percent, palette='plasma')
plt.title('Multiclass Model Weighted F1-score Comparison')
plt.xlabel('Model')
plt.ylabel('Weighted F1-score (%)')
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
sns.barplot(x='Model', y='AUC_weighted_OVR', data=results_percent, palette='cividis')
plt.title('Multiclass Model AUC (Weighted OvR) Comparison')
plt.xlabel('Model')
plt.ylabel('AUC (Weighted OvR) (%)')
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(18, 12))
axes = axes.flatten() # Flatten the 2x2 array of axes for easy iteration
metrics_to_plot = {
    'Accuracy': 'viridis',
    'Macro_F1': 'magma',
    'Weighted_F1': 'plasma',
    'AUC_weighted_OVR': 'cividis'
}
plot_titles = {
    'Accuracy': 'Accuracy Comparison',
    'Macro_F1': 'Macro F1-score Comparison',
    'Weighted_F1': 'Weighted F1-score Comparison',
    'AUC_weighted_OVR': 'AUC (Weighted OvR) Comparison'
}
plot_ylabels = {
    'Accuracy': 'Accuracy (%)',
    'Macro_F1': 'Macro F1-score (%)',
    'Weighted_F1': 'Weighted F1-score (%)',
    'AUC_weighted_OVR': 'AUC (Weighted OvR) (%)'
}
for i, (metric, palette_name) in enumerate(metrics_to_plot.items()):
    sns.barplot(x='Model', y=metric, data=results_percent, palette=palette_name, ax=axes[i])
    axes[i].set_title(f'Multiclass Model {plot_titles[metric]}')
    axes[i].set_xlabel('Model')
    axes[i].set_ylabel(plot_ylabels[metric])
    axes[i].tick_params(axis='x', rotation=45, ha='right')
    axes[i].grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(18, 12))
axes = axes.flatten() # Flatten the 2x2 array of axes for easy iteration
metrics_to_plot = {
    'Accuracy': 'viridis',
    'Macro_F1': 'magma',
    'Weighted_F1': 'plasma',
    'AUC_weighted_OVR': 'cividis'
}
plot_titles = {
    'Accuracy': 'Accuracy Comparison',
    'Macro_F1': 'Macro F1-score Comparison',
    'Weighted_F1': 'Weighted F1-score Comparison',
    'AUC_weighted_OVR': 'AUC (Weighted OvR) Comparison'
}
plot_ylabels = {
    'Accuracy': 'Accuracy (%)',
    'Macro_F1': 'Macro F1-score (%)',
    'Weighted_F1': 'Weighted F1-score (%)',
    'AUC_weighted_OVR': 'AUC (Weighted OvR) (%)'
}
for i, (metric, palette_name) in enumerate(metrics_to_plot.items()):
    sns.barplot(x='Model', y=metric, data=results_percent, palette=palette_name, ax=axes[i])
    axes[i].set_title(f'Multiclass Model {plot_titles[metric]}')
    axes[i].set_xlabel('Model')
    axes[i].set_ylabel(plot_ylabels[metric])
    axes[i].tick_params(axis='x', rotation=45)
    axes[i].grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

figure_path = OUTPUT_DIR / "combined_model_performance.png"
fig.savefig(figure_path, dpi=300, bbox_inches='tight')
files.download(figure_path)

fig, axes = plt.subplots(2, 2, figsize=(18, 12))
axes = axes.flatten() # Flatten the 2x2 array of axes for easy iteration
metrics_to_plot = {
    'Accuracy': 'viridis',
    'Macro_F1': 'magma',
    'Weighted_F1': 'plasma',
    'AUC_weighted_OVR': 'cividis'
}
plot_titles = {
    'Accuracy': '(a) Accuracy',
    'Macro_F1': '(b) Macro F1-score',
    'Weighted_F1': '(c) Weighted F1-score',
    'AUC_weighted_OVR': '(d) Weighted AUC'
}
plot_ylabels = {
    'Accuracy': 'Accuracy (%)',
    'Macro_F1': 'Macro F1-score (%)',
    'Weighted_F1': 'Weighted F1-score (%)',
    'AUC_weighted_OVR': 'AUC (%)' # Simplified as per request
}
for i, (metric, palette_name) in enumerate(metrics_to_plot.items()):
    sns.barplot(x='Model', y=metric, data=results_percent, palette=palette_name, ax=axes[i])
    axes[i].set_title(plot_titles[metric], fontsize=16) # Use updated titles
    axes[i].set_xlabel('Model')
    axes[i].set_ylabel(plot_ylabels[metric]) # Use updated y-labels
    axes[i].tick_params(axis='x', rotation=45)
    axes[i].grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

import inspect
python_code_cells = []
for cell_id, cell_data in inspect.getmoduleinfo('__main__').cells.items():
    if cell_data['cell_type'] == 'python':
        python_code_cells.append(cell_data['code'])
combined_code = "\n\n".join(python_code_cells)
filename = "full_notebook_code.py"
with open(filename, "w", encoding="utf-8") as f:
    f.write(combined_code)
print(f"All Python code cells saved to {filename}")

from google.colab import files
files.download(filename)
print(f"Downloaded: {filename}")