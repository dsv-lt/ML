"""
Лабораторная работа №4: сравнение 4 семейств моделей на 3 разнородных датасетах.
Датасеты:
  1) Таблица: sklearn load_breast_cancer (569 x 30, 2 класса)
  2) Картинки: sklearn load_digits (1797 x 8x8, 10 классов)
  3) Текст: 20 Newsgroups (4 класса, кэшируется в data/newsgroups4.csv.gz)

Модели на каждом датасете:
  1) Бустинг (HistGradientBoostingClassifier)
  2) SVM (SVC linear/rbf или CalibratedClassifierCV(LinearSVC) для текста)
  3) Логистическая регрессия (LogisticRegression)
  4) Нейронная сеть до 4 обучаемых слоёв (PyTorch: TabularMLP / DigitsCNN / TextMLP)
"""

import copy
import os
import random
import shutil
import tempfile
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import fetch_20newsgroups, load_breast_cancer, load_digits
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC


# Фиксация генераторов случайных чисел и ограничение потоков
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "newsgroups4.csv.gz")
OUT_DIR = os.path.join(BASE_DIR, "outputs", "lab4")
os.makedirs(OUT_DIR, exist_ok=True)


# ----------------------------------------------------------------------
# Нейросети на PyTorch (строго до 4 обучаемых слоёв)
# ----------------------------------------------------------------------
class TabularMLP(nn.Module):
    """3 обучаемых линейных слоя для табличных данных."""

    def __init__(self, in_features=30, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class DigitsCNN(nn.Module):
    """4 обучаемых слоя (2 Conv2d + 2 Linear) для изображений 8x8."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 8x8 -> 4x4
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 4x4 -> 2x2
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 2 * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class TextMLP(nn.Module):
    """3 обучаемых линейных слоя для разреженных TF-IDF признаков текста."""

    def __init__(self, in_features, num_classes=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class SparseBatchDataset(Dataset):
    """Ленивая обёртка над scipy.sparse-матрицей: переводит в float32 только текущий объект/батч."""

    def __init__(self, X_sparse, y):
        self.X = X_sparse
        self.y = np.asarray(y, dtype=np.int64)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x_dense = self.X[idx].toarray().ravel().astype(np.float32)
        return torch.from_numpy(x_dense), torch.tensor(self.y[idx], dtype=torch.long)


# ----------------------------------------------------------------------
# Загрузка датасетов
# ----------------------------------------------------------------------
def load_text_dataset():
    """Загружает кэшированный 4-классовый 20 Newsgroups (или скачивает при отсутствии)."""
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        texts = df["text"].astype(str).tolist()
        y = df["target"].to_numpy(dtype=np.int64)
        class_names = (
            df[["target", "target_name"]]
            .drop_duplicates()
            .sort_values("target")["target_name"]
            .tolist()
        )
        return texts, y, class_names

    cats = [
        "comp.graphics",
        "rec.sport.baseball",
        "sci.space",
        "talk.politics.mideast",
    ]
    data = fetch_20newsgroups(
        subset="all",
        categories=cats,
        remove=("headers", "footers", "quotes"),
        shuffle=True,
        random_state=SEED,
    )
    df = pd.DataFrame(
        {
            "text": data.data,
            "target": data.target,
            "target_name": [data.target_names[t] for t in data.target],
        }
    )
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() >= 20].reset_index(drop=True)
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    df.to_csv(DATA_PATH, index=False, compression="gzip")
    return df["text"].tolist(), df["target"].to_numpy(dtype=np.int64), list(data.target_names)


# ----------------------------------------------------------------------
# Вспомогательные функции оценки и обучения
# ----------------------------------------------------------------------
def compute_metrics(y_true, y_pred, y_prob, num_classes):
    """Считает Accuracy, Precision/Recall/F1 (macro) и ROC-AUC."""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    if num_classes == 2:
        auc = roc_auc_score(y_true, y_prob[:, 1])
    else:
        auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
    return {
        "Accuracy": acc,
        "Precision_macro": prec,
        "Recall_macro": rec,
        "F1_macro": f1,
        "ROC_AUC": auc,
    }


def run_grid_model(name, dataset_label, estimator, param_grid, X_tr, y_tr, X_te, y_te, num_classes, cv_splits=5):
    """Подбирает гиперпараметры по StratifiedKFold и оценивает лучшую модель на test."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=SEED)
    gs = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=2,
        refit=True,
    )
    t0 = time.perf_counter()
    gs.fit(X_tr, y_tr)
    fit_time = time.perf_counter() - t0

    y_pred = gs.predict(X_te)
    y_prob = gs.predict_proba(X_te)
    metrics = compute_metrics(y_te, y_pred, y_prob, num_classes)
    best_params_str = ", ".join(f"{k}={v}" for k, v in gs.best_params_.items())
    row = {
        "Dataset": dataset_label,
        "Model": name,
        **metrics,
        "Fit_Time_s": fit_time,
        "Best_Params": best_params_str,
    }
    print(
        f"  [{dataset_label}] {name:22s} | Acc={metrics['Accuracy']:.4f} | "
        f"F1={metrics['F1_macro']:.4f} | AUC={metrics['ROC_AUC']:.4f} | "
        f"Time={fit_time:.2f}s | {best_params_str}"
    )
    return row, y_pred


def train_pytorch_model(
    model,
    train_loader,
    val_loader,
    test_loader,
    optimizer,
    scheduler,
    max_epochs,
    patience,
):
    """Обучает PyTorch-модель с ранней остановкой по val_loss и возвращает историю и test-логиты."""
    criterion = nn.CrossEntropyLoss()
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    best_epoch = 1

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            tr_loss_sum += loss.item() * bx.size(0)
            tr_n += bx.size(0)

        if scheduler is not None:
            scheduler.step()

        train_loss = tr_loss_sum / tr_n

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_n = 0
        with torch.no_grad():
            for bx, by in val_loader:
                logits = model(bx)
                loss = criterion(logits, by)
                val_loss_sum += loss.item() * bx.size(0)
                val_correct += (logits.argmax(dim=1) == by).sum().item()
                val_n += bx.size(0)

        val_loss = val_loss_sum / val_n
        val_acc = val_correct / val_n
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
            best_epoch = epoch
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    fit_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()

    probs_list = []
    preds_list = []
    with torch.no_grad():
        for bx, _ in test_loader:
            logits = model(bx)
            probs = torch.softmax(logits, dim=1)
            probs_list.append(probs.numpy())
            preds_list.append(probs.argmax(dim=1).numpy())

    y_prob = np.vstack(probs_list)
    y_pred = np.concatenate(preds_list)
    return y_pred, y_prob, fit_time, best_epoch, history


# ----------------------------------------------------------------------
# Эксперименты на 3 датасетах
# ----------------------------------------------------------------------
def run_tabular_experiments(results, best_preds):
    label = "Таблица (Breast Cancer)"
    print(f"\n=== 1. {label} ===")
    data = load_breast_cancer()
    X, y = data.data, data.target
    class_names = list(data.target_names)
    num_classes = len(class_names)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    # 1) Бустинг
    r_gb, p_gb = run_grid_model(
        "Boosting (HistGB)",
        label,
        HistGradientBoostingClassifier(random_state=SEED),
        {
            "learning_rate": [0.05, 0.1],
            "max_iter": [150, 250],
            "max_leaf_nodes": [15, 31],
            "l2_regularization": [0.0, 1.0],
        },
        X_tr, y_tr, X_te, y_te, num_classes,
    )

    # 2) SVM
    r_svm, p_svm = run_grid_model(
        "SVM",
        label,
        Pipeline([("scaler", StandardScaler()), ("clf", SVC(probability=True, random_state=SEED))]),
        [
            {"clf__kernel": ["linear"], "clf__C": [0.1, 1.0, 10.0]},
            {"clf__kernel": ["rbf"], "clf__C": [0.1, 1.0, 10.0], "clf__gamma": ["scale", 0.01]},
        ],
        X_tr, y_tr, X_te, y_te, num_classes,
    )

    # 3) Логистическая регрессия
    r_lr, p_lr = run_grid_model(
        "LogisticRegression",
        label,
        Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, random_state=SEED))]),
        {"clf__C": [0.01, 0.1, 1.0, 10.0]},
        X_tr, y_tr, X_te, y_te, num_classes,
    )

    # 4) Нейросеть до 4 слоёв (TabularMLP, 3 Linear слоя)
    X_tr_nn, X_val_nn, y_tr_nn, y_val_nn = train_test_split(
        X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=SEED
    )
    scaler = StandardScaler().fit(X_tr_nn)
    X_tr_s = scaler.transform(X_tr_nn).astype(np.float32)
    X_val_s = scaler.transform(X_val_nn).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    gen = torch.Generator().manual_seed(SEED)
    bs = 32
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr_nn.astype(np.int64))),
        batch_size=bs, shuffle=True, generator=gen, drop_last=(len(y_tr_nn) % bs == 1)
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val_s), torch.from_numpy(y_val_nn.astype(np.int64))),
        batch_size=64, shuffle=False
    )
    te_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_te_s), torch.from_numpy(y_te.astype(np.int64))),
        batch_size=64, shuffle=False
    )

    torch.manual_seed(SEED)
    mlp = TabularMLP(in_features=X.shape[1], num_classes=num_classes)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-3)
    p_nn, prob_nn, t_nn, best_ep, hist = train_pytorch_model(
        mlp, tr_loader, val_loader, te_loader, opt, None, max_epochs=120, patience=20
    )
    m_nn = compute_metrics(y_te, p_nn, prob_nn, num_classes)
    r_nn = {
        "Dataset": label,
        "Model": "NeuralNet (<=4 layers)",
        **m_nn,
        "Fit_Time_s": t_nn,
        "Best_Params": f"TabularMLP 3 Linear (30->64->32->2), best_epoch={best_ep}",
    }
    print(
        f"  [{label}] {'NeuralNet (<=4 layers)':22s} | Acc={m_nn['Accuracy']:.4f} | "
        f"F1={m_nn['F1_macro']:.4f} | AUC={m_nn['ROC_AUC']:.4f} | "
        f"Time={t_nn:.2f}s | {r_nn['Best_Params']}"
    )

    rows = [r_gb, r_svm, r_lr, r_nn]
    preds = [p_gb, p_svm, p_lr, p_nn]
    results.extend(rows)
    best_idx = int(np.argmax([r["F1_macro"] for r in rows]))
    best_preds[label] = (y_te, preds[best_idx], class_names, rows[best_idx]["Model"])
    return hist, data


def run_image_experiments(results, best_preds):
    label = "Картинки (Digits 8x8)"
    print(f"\n=== 2. {label} ===")
    data = load_digits()
    X, y = data.data, data.target
    class_names = [str(c) for c in data.target_names]
    num_classes = len(class_names)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    # 1) Бустинг
    r_gb, p_gb = run_grid_model(
        "Boosting (HistGB)",
        label,
        HistGradientBoostingClassifier(random_state=SEED),
        {
            "learning_rate": [0.05, 0.1],
            "max_iter": [150, 250],
            "max_leaf_nodes": [15, 31],
            "l2_regularization": [0.0, 1.0],
        },
        X_tr, y_tr, X_te, y_te, num_classes,
    )

    # 2) SVM
    r_svm, p_svm = run_grid_model(
        "SVM",
        label,
        Pipeline([("scaler", StandardScaler()), ("clf", SVC(probability=True, random_state=SEED))]),
        [
            {"clf__kernel": ["linear"], "clf__C": [0.1, 1.0, 10.0]},
            {"clf__kernel": ["rbf"], "clf__C": [0.1, 1.0, 10.0], "clf__gamma": ["scale", 0.01]},
        ],
        X_tr, y_tr, X_te, y_te, num_classes,
    )

    # 3) Логистическая регрессия
    r_lr, p_lr = run_grid_model(
        "LogisticRegression",
        label,
        Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, random_state=SEED))]),
        {"clf__C": [0.01, 0.1, 1.0, 10.0]},
        X_tr, y_tr, X_te, y_te, num_classes,
    )

    # 4) Нейросеть до 4 слоёв (DigitsCNN: 2 Conv2d + 2 Linear = 4 слоя)
    X_tr_nn, X_val_nn, y_tr_nn, y_val_nn = train_test_split(
        X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=SEED
    )
    mean_px = X_tr_nn.mean()
    std_px = X_tr_nn.std() + 1e-6

    def to_img_tensor(arr):
        normed = ((arr - mean_px) / std_px).astype(np.float32)
        return torch.from_numpy(normed.reshape(-1, 1, 8, 8))

    gen = torch.Generator().manual_seed(SEED)
    tr_loader = DataLoader(
        TensorDataset(to_img_tensor(X_tr_nn), torch.from_numpy(y_tr_nn.astype(np.int64))),
        batch_size=64, shuffle=True, generator=gen
    )
    val_loader = DataLoader(
        TensorDataset(to_img_tensor(X_val_nn), torch.from_numpy(y_val_nn.astype(np.int64))),
        batch_size=64, shuffle=False
    )
    te_loader = DataLoader(
        TensorDataset(to_img_tensor(X_te), torch.from_numpy(y_te.astype(np.int64))),
        batch_size=64, shuffle=False
    )

    torch.manual_seed(SEED)
    cnn = DigitsCNN(num_classes=num_classes)
    opt = torch.optim.AdamW(cnn.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)
    p_nn, prob_nn, t_nn, best_ep, hist = train_pytorch_model(
        cnn, tr_loader, val_loader, te_loader, opt, sched, max_epochs=80, patience=15
    )
    m_nn = compute_metrics(y_te, p_nn, prob_nn, num_classes)
    r_nn = {
        "Dataset": label,
        "Model": "NeuralNet (<=4 layers)",
        **m_nn,
        "Fit_Time_s": t_nn,
        "Best_Params": f"DigitsCNN 2 Conv2d + 2 Linear (4 слоя), best_epoch={best_ep}",
    }
    print(
        f"  [{label}] {'NeuralNet (<=4 layers)':22s} | Acc={m_nn['Accuracy']:.4f} | "
        f"F1={m_nn['F1_macro']:.4f} | AUC={m_nn['ROC_AUC']:.4f} | "
        f"Time={t_nn:.2f}s | {r_nn['Best_Params']}"
    )

    rows = [r_gb, r_svm, r_lr, r_nn]
    preds = [p_gb, p_svm, p_lr, p_nn]
    results.extend(rows)
    best_idx = int(np.argmax([r["F1_macro"] for r in rows]))
    best_preds[label] = (y_te, preds[best_idx], class_names, rows[best_idx]["Model"])
    return hist, data


def run_text_experiments(results, best_preds):
    label = "Текст (20 Newsgroups 4 кл.)"
    print(f"\n=== 3. {label} ===")
    texts, y, class_names = load_text_dataset()
    num_classes = len(class_names)
    print(f"Загружено текстов: {len(texts)}, классов: {num_classes} ({class_names})")

    X_tr, X_te, y_tr, y_te = train_test_split(
        texts, y, test_size=0.2, stratify=y, random_state=SEED
    )

    # 1) Бустинг на TF-IDF + TruncatedSVD (150 компонент) с кэшированием фолдов
    cache_dir = tempfile.mkdtemp(prefix="lab4_cache_")
    try:
        pipe_gb = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=5000,
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        stop_words="english",
                        min_df=2,
                    ),
                ),
                ("svd", TruncatedSVD(n_components=150, random_state=SEED)),
                ("clf", HistGradientBoostingClassifier(random_state=SEED)),
            ],
            memory=cache_dir,
        )
        r_gb, p_gb = run_grid_model(
            "Boosting (HistGB)",
            label,
            pipe_gb,
            {
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_iter": [150, 250],
                "clf__max_leaf_nodes": [15, 31],
            },
            X_tr, y_tr, X_te, y_te, num_classes, cv_splits=3,
        )
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    # 2) SVM (LinearSVC + CalibratedClassifierCV)
    pipe_svm = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=5000,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    stop_words="english",
                    min_df=2,
                ),
            ),
            ("clf", CalibratedClassifierCV(estimator=LinearSVC(random_state=SEED), cv=3)),
        ]
    )
    r_svm, p_svm = run_grid_model(
        "SVM",
        label,
        pipe_svm,
        {"clf__estimator__C": [0.1, 0.5, 1.0, 5.0]},
        X_tr, y_tr, X_te, y_te, num_classes, cv_splits=5,
    )

    # 3) Логистическая регрессия
    pipe_lr = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=5000,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    stop_words="english",
                    min_df=2,
                ),
            ),
            ("clf", LogisticRegression(max_iter=2000, random_state=SEED)),
        ]
    )
    r_lr, p_lr = run_grid_model(
        "LogisticRegression",
        label,
        pipe_lr,
        {"clf__C": [0.1, 1.0, 5.0, 10.0]},
        X_tr, y_tr, X_te, y_te, num_classes, cv_splits=5,
    )

    # 4) Нейросеть до 4 слоёв (TextMLP: 3 Linear слоя)
    X_tr_nn, X_val_nn, y_tr_nn, y_val_nn = train_test_split(
        X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=SEED
    )
    vec = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english",
        min_df=2,
    )
    X_tr_sp = vec.fit_transform(X_tr_nn)
    X_val_sp = vec.transform(X_val_nn)
    X_te_sp = vec.transform(X_te)
    vocab_size = X_tr_sp.shape[1]

    gen = torch.Generator().manual_seed(SEED)
    tr_loader = DataLoader(SparseBatchDataset(X_tr_sp, y_tr_nn), batch_size=64, shuffle=True, generator=gen)
    val_loader = DataLoader(SparseBatchDataset(X_val_sp, y_val_nn), batch_size=64, shuffle=False)
    te_loader = DataLoader(SparseBatchDataset(X_te_sp, y_te), batch_size=64, shuffle=False)

    torch.manual_seed(SEED)
    text_mlp = TextMLP(in_features=vocab_size, num_classes=num_classes)
    opt = torch.optim.AdamW(text_mlp.parameters(), lr=1e-3, weight_decay=1e-2)
    p_nn, prob_nn, t_nn, best_ep, hist = train_pytorch_model(
        text_mlp, tr_loader, val_loader, te_loader, opt, None, max_epochs=40, patience=8
    )
    m_nn = compute_metrics(y_te, p_nn, prob_nn, num_classes)
    r_nn = {
        "Dataset": label,
        "Model": "NeuralNet (<=4 layers)",
        **m_nn,
        "Fit_Time_s": t_nn,
        "Best_Params": f"TextMLP 3 Linear ({vocab_size}->128->64->4), best_epoch={best_ep}",
    }
    print(
        f"  [{label}] {'NeuralNet (<=4 layers)':22s} | Acc={m_nn['Accuracy']:.4f} | "
        f"F1={m_nn['F1_macro']:.4f} | AUC={m_nn['ROC_AUC']:.4f} | "
        f"Time={t_nn:.2f}s | {r_nn['Best_Params']}"
    )

    rows = [r_gb, r_svm, r_lr, r_nn]
    preds = [p_gb, p_svm, p_lr, p_nn]
    results.extend(rows)
    best_idx = int(np.argmax([r["F1_macro"] for r in rows]))
    short_names = [c.split(".")[-1] for c in class_names]
    best_preds[label] = (y_te, preds[best_idx], short_names, rows[best_idx]["Model"])
    return hist, (texts, y, class_names)


# ----------------------------------------------------------------------
# Графики
# ----------------------------------------------------------------------
def plot_dataset_overview(bc_data, digits_data, text_tuple):
    _, y_txt, txt_names = text_tuple
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.0))

    # 1) Breast cancer class balance
    vals_bc, cnts_bc = np.unique(bc_data.target, return_counts=True)
    axes[0].bar(bc_data.target_names, cnts_bc, color=["#d95f02", "#1b9e77"])
    axes[0].set_title("Таблица: Breast Cancer (n=569)")
    axes[0].set_ylabel("Число объектов")
    axes[0].grid(axis="y", alpha=0.3)

    # 2) Digits class balance
    vals_dg, cnts_dg = np.unique(digits_data.target, return_counts=True)
    axes[1].bar(vals_dg.astype(str), cnts_dg, color="#377eb8")
    axes[1].set_title("Картинки: Digits 8x8 (n=1797)")
    axes[1].set_xlabel("Цифра")
    axes[1].grid(axis="y", alpha=0.3)

    # 3) 20 Newsgroups class balance
    vals_tx, cnts_tx = np.unique(y_txt, return_counts=True)
    short_lbls = [txt_names[i].split(".")[-1] for i in vals_tx]
    axes[2].bar(short_lbls, cnts_tx, color="#7570b3")
    axes[2].set_title(f"Текст: 20 Newsgroups (n={len(y_txt)})")
    axes[2].tick_params(axis="x", rotation=18)
    axes[2].grid(axis="y", alpha=0.3)

    # 4) Mosaic of 10 sample digits (2x5)
    mosaic = np.ones((2 * 8 + 1, 5 * 8 + 4)) * 16.0
    for d in range(10):
        idx = int(np.where(digits_data.target == d)[0][0])
        r, c = divmod(d, 5)
        mosaic[r * 9 : r * 9 + 8, c * 9 : c * 9 + 8] = digits_data.images[idx]
    axes[3].imshow(mosaic, cmap="gray_r")
    axes[3].set_title("Примеры цифр 0..9 (8x8)")
    axes[3].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "dataset_overview.png"), dpi=150)
    plt.close()


def plot_comparison_by_dataset(df):
    ds_order = [
        "Таблица (Breast Cancer)",
        "Картинки (Digits 8x8)",
        "Текст (20 Newsgroups 4 кл.)",
    ]
    model_order = [
        "Boosting (HistGB)",
        "SVM",
        "LogisticRegression",
        "NeuralNet (<=4 layers)",
    ]
    short_models = ["Boosting", "SVM", "LogReg", "NN (<=4 layers)"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True)
    for ax, ds_name in zip(axes, ds_order):
        sub = df[df["Dataset"] == ds_name].set_index("Model").loc[model_order]
        x = np.arange(len(model_order))
        w = 0.25
        ax.bar(x - w, sub["Accuracy"], width=w, label="Accuracy", color="#4c72b0")
        ax.bar(x, sub["F1_macro"], width=w, label="F1-macro", color="#55a868")
        ax.bar(x + w, sub["ROC_AUC"], width=w, label="ROC-AUC", color="#c44e52")
        ax.set_xticks(x)
        ax.set_xticklabels(short_models, rotation=15, ha="right")
        ax.set_ylim(0.75, 1.02)
        ax.set_title(ds_name)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)

    axes[0].set_ylabel("Значение метрики (test)")
    plt.suptitle("Сравнение 4 семейств моделей на 3 типах данных", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "comparison_by_dataset.png"), dpi=150)
    plt.close()


def plot_heatmaps(df):
    ds_order = [
        "Таблица (Breast Cancer)",
        "Картинки (Digits 8x8)",
        "Текст (20 Newsgroups 4 кл.)",
    ]
    model_order = [
        "Boosting (HistGB)",
        "SVM",
        "LogisticRegression",
        "NeuralNet (<=4 layers)",
    ]
    piv_f1 = df.pivot(index="Dataset", columns="Model", values="F1_macro").loc[ds_order, model_order]
    piv_time = df.pivot(index="Dataset", columns="Model", values="Fit_Time_s").loc[ds_order, model_order]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.5))
    im0 = axes[0].imshow(piv_f1.values, cmap="YlGn", vmin=0.80, vmax=1.0)
    axes[0].set_title("Test F1-macro (выше — лучше)")
    axes[0].set_xticks(range(len(model_order)))
    axes[0].set_xticklabels(["Boosting", "SVM", "LogReg", "NN (<=4)"], rotation=15)
    axes[0].set_yticks(range(len(ds_order)))
    axes[0].set_yticklabels(ds_order)
    for i in range(len(ds_order)):
        for j in range(len(model_order)):
            val = piv_f1.values[i, j]
            axes[0].text(j, i, f"{val:.4f}", ha="center", va="center", color="black", fontweight="bold")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(piv_time.values, cmap="OrRd")
    axes[1].set_title("Время обучения / CV (сек., ниже — быстрее)")
    axes[1].set_xticks(range(len(model_order)))
    axes[1].set_xticklabels(["Boosting", "SVM", "LogReg", "NN (<=4)"], rotation=15)
    axes[1].set_yticks(range(len(ds_order)))
    axes[1].set_yticklabels(ds_order)
    for i in range(len(ds_order)):
        for j in range(len(model_order)):
            val = piv_time.values[i, j]
            axes[1].text(j, i, f"{val:.2f}s", ha="center", va="center", color="black", fontweight="bold")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "heatmap_f1_time.png"), dpi=150)
    plt.close()


def plot_nn_curves(histories):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    for ax, (title, hist) in zip(axes, histories):
        epochs = np.arange(1, len(hist["train_loss"]) + 1)
        ax.plot(epochs, hist["train_loss"], label="Train Loss", color="#4c72b0", lw=1.8)
        ax.plot(epochs, hist["val_loss"], label="Val Loss", color="#dd8452", lw=1.8)
        ax.set_xlabel("Эпоха")
        ax.set_ylabel("CrossEntropy Loss")
        ax.set_title(title)
        ax.grid(alpha=0.3)

        ax2 = ax.twinx()
        ax2.plot(epochs, hist["val_acc"], label="Val Acc", color="#55a868", linestyle="--", lw=1.6)
        ax2.set_ylabel("Val Accuracy", color="#55a868")
        ax2.set_ylim(0.5, 1.02)

        lines1, lbls1 = ax.get_legend_handles_labels()
        lines2, lbls2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, lbls1 + lbls2, loc="center right", fontsize=8)

    plt.suptitle("Кривые обучения нейросетей (до 4 слоёв) с Early Stopping", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "nn_learning_curves.png"), dpi=150)
    plt.close()


def plot_confusion_matrices(best_preds):
    ds_order = [
        "Таблица (Breast Cancer)",
        "Картинки (Digits 8x8)",
        "Текст (20 Newsgroups 4 кл.)",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    for ax, ds_name in zip(axes, ds_order):
        y_te, y_pred, labels, best_model = best_preds[ds_name]
        cm = confusion_matrix(y_te, y_pred)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{ds_name}\nЛучшая: {best_model}")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=20 if len(labels) <= 4 else 0, fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Предсказание")
        ax.set_ylabel("Истина")
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=8,
                )
        fig.colorbar(im, ax=ax, fraction=0.046)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "confusion_matrices.png"), dpi=150)
    plt.close()


def main():
    print("=" * 78)
    print("ЛАБОРАТОРНАЯ РАБОТА №4: 3 ДАТАСЕТА (ТАБЛИЦА, КАРТИНКИ, ТЕКСТ) x 4 МОДЕЛИ")
    print("=" * 78)

    results = []
    best_preds = {}

    hist_tab, bc_data = run_tabular_experiments(results, best_preds)
    hist_img, digits_data = run_image_experiments(results, best_preds)
    hist_txt, text_tuple = run_text_experiments(results, best_preds)

    df_res = pd.DataFrame(results)
    csv_path = os.path.join(OUT_DIR, "all_results.csv")
    df_res.to_csv(csv_path, index=False, float_format="%.4f")

    print("\n--- Итоговая сводная таблица (test) ---")
    cols_show = [
        "Dataset", "Model", "Accuracy", "Precision_macro",
        "Recall_macro", "F1_macro", "ROC_AUC", "Fit_Time_s"
    ]
    print(df_res[cols_show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    plot_dataset_overview(bc_data, digits_data, text_tuple)
    plot_comparison_by_dataset(df_res)
    plot_heatmaps(df_res)
    plot_nn_curves([
        ("TabularMLP (3 Linear)", hist_tab),
        ("DigitsCNN (2 Conv2d + 2 Linear)", hist_img),
        ("TextMLP (3 Linear)", hist_txt),
    ])
    plot_confusion_matrices(best_preds)

    print(f"\nРезультаты и графики сохранены в: {OUT_DIR}")


if __name__ == "__main__":
    main()
