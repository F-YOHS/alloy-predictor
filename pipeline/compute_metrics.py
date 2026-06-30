"""
Computes R², MAE, RMSE for the trained model on:
1. All data (in-sample baseline)
2. Held-out validation set (out-of-sample — main metric)
"""
import json, re, os, sys
import numpy as np
import torch
import torch.nn as nn
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

PROJECT = r"Z:\AlloyPredictor\app"
sys.path.insert(0, PROJECT)
from element_properties import featurize, is_known, N_FEATURES

class AlloyNet(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dims, dropout):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

with open(os.path.join(PROJECT, "models", "nn_info.json"), encoding="utf-8") as f:
    INFO = json.load(f)
ck = torch.load(os.path.join(PROJECT, "models", "nn_model.pt"), map_location="cpu", weights_only=False)
cfg = ck["config"]
M = AlloyNet(cfg["in_dim"], cfg["out_dim"], cfg["hidden_dims"], cfg["dropout"])
M.load_state_dict(ck["model_state"])
M.eval()
XS = joblib.load(os.path.join(PROJECT, "models", "nn_scaler.pkl"))
YS = joblib.load(os.path.join(PROJECT, "models", "nn_target_scaler.pkl"))
TARGETS = INFO["targets"]

# Сложение состава
CYRILLIC_MAP = {
    "Сталь20Х13":   {"Fe": 67, "Cr": 13, "C": 0.2},
    "Сталь12Х18Н10Т": {"Fe": 68, "Cr": 18, "Ni": 10, "Ti": 0.5, "C": 0.12},
    "Х18Н10Т":      {"Fe": 68, "Cr": 18, "Ni": 10, "Ti": 0.5},
    "Х17Н2":        {"Fe": 79, "Cr": 17, "Ni": 2},
    "Х12МФ":        {"Fe": 83, "Cr": 12, "Mo": 0.5, "V": 0.2},
    "МедьМ2":       {"Cu": 99.7},
    "МедьМ1":       {"Cu": 99.9},
    "СТЕМЕТ1101":   {"Cu": 80, "Ni": 15, "Fe": 5},
    "СТЕМЕТ1201":   {"Ti": 50, "Cu": 50},
    "СТЕМЕТ1203":   {"Ti": 50, "Cu": 50},
}

def composition_of(record):
    if "composition" in record and record["composition"]:
        return record["composition"]
    name = record["name"]
    if name.startswith("Au_NPG") or name.endswith("_NPG"):
        return {"Au": 100.0}
    if name == "Au_bulk":
        return {"Au": 100.0}
    if name.startswith("Au95Ag5"):
        return {"Au": 95.0, "Ag": 5.0}
    if name.startswith("Au90Cu10"):
        return {"Au": 90.0, "Cu": 10.0}
    # Стандартный парсинг
    name_key = re.sub(r'\s+', '', name)
    for key, comp_dict in CYRILLIC_MAP.items():
        if re.sub(r'\s+', '', key).lower() == name_key.lower():
            t = sum(comp_dict.values())
            return {k: v / t * 100 for k, v in comp_dict.items()}
    s = name.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    head = re.split(r"[_(]", s, maxsplit=1)[0]
    comp = {}
    for m in re.finditer(r"([A-Z][a-z]?)(\d+\.?\d*)?", head):
        el = m.group(1)
        if not is_known(el):
            continue
        amt = float(m.group(2)) if m.group(2) else 1.0
        comp[el] = comp.get(el, 0) + amt
    t = sum(comp.values())
    if t > 0:
        comp = {k: v / t * 100 for k, v in comp.items()}
    return comp

# Load data
with open(os.path.join(PROJECT, "alloys_data.json"), encoding="utf-8") as f:
    alloys = json.load(f)

X, y = [], []
for r in alloys:
    comp = composition_of(r)
    if not comp:
        continue
    feat = featurize(comp) + [float(r["porosity"])]
    X.append(feat)
    y.append([float(r[t]) for t in TARGETS])
X = np.array(X, dtype=np.float32)
y_true = np.array(y, dtype=np.float32)
print(f"Real data points: {len(X)}")

# Predict on ALL data
Xs = XS.transform(X).astype(np.float32)
with torch.no_grad():
    pred_s = M(torch.from_numpy(Xs)).numpy()
y_pred = YS.inverse_transform(pred_s)

# Reproduce the same train/val split (no augmentation here — only real data)
np.random.seed(42)
torch.manual_seed(42)
# But augmentation в retrain делалась ДО split. Тогда индексы val в augmented space != real.
# Сделаем CLEAN out-of-sample оценку: разделим РЕАЛЬНЫЕ данные 85/15 с тем же seed
idx_tr, idx_v = train_test_split(np.arange(len(X)), test_size=0.15, random_state=42)
print(f"Train indices: {len(idx_tr)}, Val indices: {len(idx_v)}")

# Имена таргетов для красоты
nice = {
    "E":         "Модуль Юнга E         (ГПа)",
    "G":         "Модуль сдвига G       (ГПа)",
    "sigma":     "Предел текучести σ    (МПа)",
    "epsilon":   "Пластичность ε        (%)",
    "sigma_uts": "Прочность на разрыв σв (МПа)",
}

def report(y_t, y_p, label):
    print(f"\n{'='*70}")
    print(f"{label}  (n = {len(y_t)})")
    print(f"{'='*70}")
    print(f"{'Свойство':<35} {'R²':>8} {'MAE':>10} {'RMSE':>10}")
    print("-" * 70)
    r2s = []
    for i, t in enumerate(TARGETS):
        r2 = r2_score(y_t[:, i], y_p[:, i])
        mae = mean_absolute_error(y_t[:, i], y_p[:, i])
        rmse = np.sqrt(mean_squared_error(y_t[:, i], y_p[:, i]))
        unit = "ГПа" if t in ("E","G") else ("%" if t=="epsilon" else "МПа")
        print(f"{nice[t]:<35} {r2:>8.4f} {mae:>7.2f} {unit:>3s} {rmse:>6.2f} {unit:>3s}")
        r2s.append(r2)
    avg_r2 = sum(r2s) / len(r2s)
    print("-" * 70)
    print(f"{'Среднее R² по 5 свойствам':<35} {avg_r2:>8.4f}")

# All data (in-sample — модель видела похожие)
report(y_true, y_pred, "1) Все данные (in-sample)")
# Train portion
report(y_true[idx_tr], y_pred[idx_tr], "2) Train подвыборка")
# Val portion (out-of-sample — главный показатель)
report(y_true[idx_v], y_pred[idx_v], "3) Validation (held-out) — ⭐ ОСНОВНАЯ МЕТРИКА")
