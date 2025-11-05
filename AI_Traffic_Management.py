"""
AI-Driven Traffic Management using RandomForest, DNN & Hybrid Models
Combines EDA, Feature Analysis, and Model Evaluation for SDR-based Traffic Classification.

Author: Sritha Manasa K
Description:
    - Implements RandomForest, DNN, and Hybrid (RF → DNN) models for network type classification
    - Includes full Exploratory Data Analysis (EDA)
    - Visualizations: Confusion Matrices, PCA, Feature Correlation, and Distributions
    - Safe environment key handling for SDR_AI_API_KEY

"""

# ------------------------------- IMPORTS -------------------------------
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tabulate import tabulate
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.decomposition import PCA
from scipy.stats import randint

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ------------------------------- CONFIG -------------------------------
RNG_SEED = 42
np.random.seed(RNG_SEED)
tf.random.set_seed(RNG_SEED)

DATA_CSV = "signal_metrics.csv"
FEATURE_COLS = ["Signal Strength (dBm)", "Signal Quality (%)", "Data Throughput (Mbps)", "Latency (ms)"]
LABEL_COL = "Network Type"

DNN_N_ITER = 20
DNN_EPOCHS = 150
DNN_PATIENCE_RANGE = (8, 14)
CV_FOLDS = 5
RF_N_ITER = 60
N_JOBS = -1
HYBRID_TOP_PERCENT = 0.6

# ✅ Safe environment variable setup (GitHub Safe)
os.environ["SDR_AI_API_KEY"] = os.getenv("SDR_AI_API_KEY", "your_api_key_here")

# ------------------------------- UTILITIES -------------------------------
def check_api_key():
    api_key = os.getenv("SDR_AI_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        print("⚠️ Warning: No API key found. Please set SDR_AI_API_KEY in your environment.")
    else:
        print("✅ API Key verified.")
    return api_key


def load_data(csv_path, feature_cols, label_col):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File not found: {csv_path}")
    df = pd.read_csv(csv_path)
    missing = [c for c in feature_cols + [label_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = df.dropna(subset=feature_cols + [label_col])
    X = df[feature_cols].values.astype(np.float32)
    y_raw = df[label_col].astype(str).str.strip().values
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    df["y_int"] = y
    return X, y, le, df


def compute_class_weights_vec(y):
    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    return {i: w for i, w in zip(classes, weights)}

# ------------------------------- PLOTTING FUNCTIONS -------------------------------
def plot_confusion_matrix(cm, class_names, title="Confusion Matrix", normalize=False):
    if normalize:
        cm = cm.astype("float") / (cm.sum(axis=1)[:, np.newaxis] + 1e-6)
    fig, ax = plt.subplots(figsize=(6,5))
    im = ax.imshow(cm, cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set_xticks(np.arange(cm.shape[1]))
    ax.set_yticks(np.arange(cm.shape[0]))
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_yticklabels(class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i,j]:.2f}" if normalize else int(cm[i,j]),
                    ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()/2 else "black")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


def evaluate_and_log(name, y_true, y_pred, class_names, metrics_dict):
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names, title=f"{name} - Confusion Matrix", normalize=False)
    plot_confusion_matrix(cm, class_names, title=f"{name} - Confusion Matrix (normalized)", normalize=True)
    print(f"{name} Classification Report:\n")
    print(classification_report(y_true, y_pred, target_names=class_names))
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    metrics_dict[name] = {
        "accuracy": acc,
        "precision_macro": report["macro avg"]["precision"],
        "recall_macro": report["macro avg"]["recall"],
        "f1_macro": report["macro avg"]["f1-score"]
    }
    print(f"\n[{name}] Test Accuracy: {acc:.4f} | F1-Macro: {f1_macro:.4f}")


def plot_feature_importance(model, feature_names, title="Feature Importance"):
    if not hasattr(model, "feature_importances_"): return
    importances = model.feature_importances_
    idxs = np.argsort(importances)[::-1]
    plt.figure(figsize=(8,5))
    plt.bar(range(len(idxs)), importances[idxs])
    plt.xticks(range(len(idxs)), [feature_names[i] for i in idxs], rotation=45, ha='right')
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_dnn_history(history, title_prefix="DNN"):
    hist = history.history
    fig, ax = plt.subplots(1,2, figsize=(12,5))
    ax[0].plot(hist.get("accuracy",[]), label="Train Acc")
    ax[0].plot(hist.get("val_accuracy",[]), label="Val Acc")
    ax[0].set_title(f"{title_prefix}: Accuracy vs Epochs")
    ax[0].legend(); ax[0].grid(True)
    ax[1].plot(hist.get("loss",[]), label="Train Loss")
    ax[1].plot(hist.get("val_loss",[]), label="Val Loss")
    ax[1].set_title(f"{title_prefix}: Loss vs Epochs")
    ax[1].legend(); ax[1].grid(True)
    plt.tight_layout(); plt.show()


def plot_feature_correlation_heatmap(df):
    corr = df[FEATURE_COLS].corr()
    plt.figure(figsize=(6,5))
    sns.heatmap(corr, annot=True, cmap='coolwarm', square=True)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.show()


def plot_pca_projection(X, y, class_names):
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    plt.figure(figsize=(7,6))
    for idx, cls in enumerate(np.unique(y)):
        plt.scatter(X_pca[y==cls,0], X_pca[y==cls,1], label=class_names[cls], alpha=0.5, s=40)
    plt.legend()
    plt.title("PCA projection (2D)")
    plt.tight_layout()
    plt.show()


def plot_distributions_by_class(df):
    fig, axs = plt.subplots(3,1, figsize=(8,12))
    # Signal Strength
    for cls in np.unique(df['y_int']):
        axs[0].hist(df[df['y_int']==cls]["Signal Strength (dBm)"], bins=30, alpha=0.6, label=df[df['y_int']==cls][LABEL_COL].iloc[0])
    axs[0].set_title("Distribution of Signal Strength (dBm) by class")
    axs[0].legend()
    # Data Throughput
    for cls in np.unique(df['y_int']):
        axs[1].hist(df[df['y_int']==cls]["Data Throughput (Mbps)"], bins=30, alpha=0.6, label=df[df['y_int']==cls][LABEL_COL].iloc[0])
    axs[1].set_title("Distribution of Data Throughput (Mbps) by class")
    axs[1].legend()
    # Latency
    for cls in np.unique(df['y_int']):
        axs[2].hist(df[df['y_int']==cls]["Latency (ms)"], bins=30, alpha=0.6, label=df[df['y_int']==cls][LABEL_COL].iloc[0])
    axs[2].set_title("Distribution of Latency (ms) by class")
    axs[2].legend()
    plt.tight_layout()
    plt.show()

# ------------------------------- DNN -------------------------------
def build_dnn(input_dim, num_classes, params):
    model = keras.Sequential()
    model.add(layers.Input(shape=(input_dim,)))
    for i in range(params["n_hidden"]):
        model.add(layers.Dense(params["units"][i], kernel_regularizer=regularizers.l2(params["l2"])))
        model.add(layers.LeakyReLU(alpha=params["leaky_alpha"]))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(params["dropout"][i]))
    model.add(layers.Dense(num_classes, activation="softmax"))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=params["lr"]),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def _sample_dnn_params(rng):
    n_hidden = rng.choice([2,3,4])
    units = [rng.choice([128,256,384,512]) for _ in range(n_hidden)]
    dropout = [rng.choice([0.2,0.3,0.4,0.5]) for _ in range(n_hidden)]
    lr = float(np.exp(rng.uniform(np.log(1e-4), np.log(5e-3))))
    l2 = float(np.exp(rng.uniform(np.log(1e-6), np.log(1e-3))))
    leaky_alpha = rng.choice([0.05,0.1])
    batch_size = rng.choice([32,64,128])
    patience = rng.integers(DNN_PATIENCE_RANGE[0], DNN_PATIENCE_RANGE[1]+1)
    return {"n_hidden":n_hidden,"units":units,"dropout":dropout,"lr":lr,
            "l2":l2,"leaky_alpha":leaky_alpha,"batch_size":batch_size,"patience":patience}


def tune_dnn_with_cv(X_train, y_train, n_classes, n_iter=DNN_N_ITER, folds=CV_FOLDS, max_epochs=DNN_EPOCHS):
    rng = np.random.default_rng(RNG_SEED)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RNG_SEED)
    best_score = -np.inf; best_params = None
    class_w = compute_class_weights_vec(y_train)
    for t in range(n_iter):
        params = _sample_dnn_params(rng)
        fold_scores = []
        for tr_idx, val_idx in skf.split(X_train, y_train):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_train[tr_idx])
            X_val = scaler.transform(X_train[val_idx])
            y_tr, y_val = y_train[tr_idx], y_train[val_idx]
            model = build_dnn(X_tr.shape[1], n_classes, params)
            callbacks = [
                EarlyStopping(monitor="val_accuracy", patience=params["patience"], restore_best_weights=True, verbose=0),
                ReduceLROnPlateau(monitor="val_accuracy", factor=0.5, patience=max(3,params["patience"]//3), min_lr=1e-6, verbose=0)
            ]
            model.fit(X_tr, y_tr, epochs=max_epochs, batch_size=params["batch_size"],
                      validation_data=(X_val, y_val), class_weight=class_w, verbose=0, callbacks=callbacks)
            y_pred_val = np.argmax(model.predict(X_val, verbose=0), axis=1)
            fold_scores.append(f1_score(y_val, y_pred_val, average='macro'))
        mean_score = np.mean(fold_scores)
        if mean_score > best_score:
            best_score = mean_score
            best_params = params
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    best_model = build_dnn(X_train_s.shape[1], n_classes, best_params)
    history = best_model.fit(X_train_s, y_train, epochs=max_epochs, batch_size=best_params["batch_size"],
                             validation_split=0.15, class_weight=class_w, verbose=1,
                             callbacks=[
                                 EarlyStopping(monitor="val_accuracy", patience=best_params["patience"], restore_best_weights=True),
                                 ReduceLROnPlateau(monitor="val_accuracy", factor=0.5, patience=max(3,best_params["patience"]//3), min_lr=1e-6)
                             ])
    plot_dnn_history(history, title_prefix="DNN (Tuned Best)")
    return best_model, scaler, best_params

# ------------------------------- RANDOM FOREST -------------------------------
def tune_random_forest(X_train, y_train):
    rf = RandomForestClassifier(random_state=RNG_SEED, n_jobs=N_JOBS)
    param_dist = {
        "n_estimators": randint(200,1500),
        "max_depth":[None]+list(range(10,101,10)),
        "min_samples_split":randint(2,11),
        "min_samples_leaf":randint(1,5),
        "max_features":["sqrt","log2",None],
        "bootstrap":[True,False],
        "class_weight":[None,"balanced"]
    }
    rf_cv = RandomizedSearchCV(rf, param_distributions=param_dist, n_iter=RF_N_ITER,
                              scoring="f1_macro", cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RNG_SEED),
                              n_jobs=N_JOBS, verbose=1, random_state=RNG_SEED)
    rf_cv.fit(X_train, y_train)
    print("Best RF params:", rf_cv.best_params_)
    return rf_cv.best_estimator_


# ------------------------------- HYBRID -------------------------------
def rf_feature_select_topk_by_percent(rf_model, X_train, X_test, feature_names, top_percent=0.6):
    importances = rf_model.feature_importances_
    n_keep = max(1,int(len(importances)*top_percent))
    idxs = np.argsort(importances)[::-1][:n_keep]
    return X_train[:,idxs], X_test[:,idxs], [feature_names[i] for i in idxs]


def run_hybrid_rf_dnn(rf_model, X_train, y_train, X_test, y_test, feature_names, class_names, metrics_dict):
    X_tr_sel, X_te_sel, selected = rf_feature_select_topk_by_percent(rf_model, X_train, X_test, feature_names, HYBRID_TOP_PERCENT)
    scaler = StandardScaler().fit(X_tr_sel)
    X_tr_sel_s = scaler.transform(X_tr_sel)
    X_te_sel_s = scaler.transform(X_te_sel)
    dnn_model, dnn_scaler, _ = tune_dnn_with_cv(X_tr_sel_s, y_train, n_classes=len(class_names), n_iter=max(8,DNN_N_ITER//2), max_epochs=min(100,DNN_EPOCHS))
    y_pred = np.argmax(dnn_model.predict(X_te_sel_s, verbose=0), axis=1)
    evaluate_and_log("Hybrid (RF->DNN)", y_test, y_pred, class_names, metrics_dict)
    plot_feature_importance(rf_model, feature_names, title="RF Feature Importance (global)")
    return dnn_model, scaler, selected

# ------------------------------- MAIN -------------------------------
def main():
    start_total = time.time()
    check_api_key()
    X, y, le, df = load_data(DATA_CSV, FEATURE_COLS, LABEL_COL)
    class_names = le.classes_
    n_classes = len(class_names)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RNG_SEED)
    metrics_dict = {}

    # Feature Correlation Heatmap
    plot_feature_correlation_heatmap(df)

    # PCA projection (2D)
    plot_pca_projection(X, y, class_names)

    # Per-class feature distributions
    plot_distributions_by_class(df)

    # Random Forest
    rf_best = tune_random_forest(X_train, y_train)
    y_pred_rf = rf_best.predict(X_test)
    evaluate_and_log("RandomForest", y_test, y_pred_rf, class_names, metrics_dict)
    plot_feature_importance(rf_best, FEATURE_COLS, title="RandomForest Feature Importance")

    # DNN
    dnn_model, dnn_scaler, _ = tune_dnn_with_cv(X_train, y_train, n_classes)
    X_test_s = dnn_scaler.transform(X_test)
    y_pred_dnn = np.argmax(dnn_model.predict(X_test_s, verbose=0), axis=1)
    evaluate_and_log("DNN", y_test, y_pred_dnn, class_names, metrics_dict)

    # Hybrid
    hybrid_model, hybrid_scaler, _ = run_hybrid_rf_dnn(rf_best, X_train, y_train, X_test, y_test, FEATURE_COLS, class_names, metrics_dict)

    # Comparison Table
    rows = [[k, f"{v['accuracy']:.4f}", f"{v['precision_macro']:.4f}", f"{v['recall_macro']:.4f}", f"{v['f1_macro']:.4f}"] for k,v in metrics_dict.items()]
    print(tabulate(sorted(rows, key=lambda x: float(x[4]), reverse=True), headers=["Model","Accuracy","Precision","Recall","F1"], tablefmt="fancy_grid"))
    print("\n🏆 Best model by F1-macro:", sorted(rows, key=lambda x: float(x[4]), reverse=True)[0][0],
          "(F1-Macro =", sorted(rows, key=lambda x: float(x[4]), reverse=True)[0][4] + ")")

    elapsed_total = time.time() - start_total
    print(f"✅ Completed in {elapsed_total/60:.2f} minutes")

if __name__ == "__main__":
    main()
