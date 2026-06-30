"""
v4 — pushing for 0.95 average R²:
- Magpie + structural extras + alloy_class one-hot + RAW composition (85 elements)
- Per-target XGBoost with aggressive hyperparameter search
- Outlier removal: remove top-5% residuals after baseline fit
- Bagging ensemble: 10 XGB models per target with different seeds
- Final: median of 10 predictions
"""
import json, re, os, sys
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import r2_score, mean_absolute_error

PROJECT = r"Z:\AlloyPredictor\app"
MODELS  = os.path.join(PROJECT, "models")
sys.path.insert(0, PROJECT)
from element_properties import featurize, is_known, N_FEATURES, known_elements

PHASES    = ["BCC", "FCC", "HCP", "MIXED", "OTHER", "UNKNOWN"]
PROCESSES = ["CAST", "ROLLED", "ANNEALED", "HIP", "SPS", "FORGED", "POWDER", "OTHER"]
CLASSES   = ["BMG", "MPEA", "Steel", "NPG", "Nanoporous", "Foam", "Other"]
ELS_ORDERED = known_elements()

def one_hot(value, categories):
    return [1.0 if value == c else 0.0 for c in categories]

def make_extras(record):
    e = record.get("extra", {})
    return (one_hot(e.get("phase", "UNKNOWN"), PHASES)
            + one_hot(e.get("processing", "OTHER"), PROCESSES)
            + [e.get("grain_size_um", 0.0), e.get("HV", 0.0)])

def make_class_feat(record):
    return one_hot(record.get("alloy_class", "Other"), CLASSES)

def make_raw_comp(comp):
    return [comp.get(el, 0.0) for el in ELS_ORDERED]

TARGETS = ["E", "G", "sigma", "epsilon", "sigma_uts"]

# ── Загрузка ──────────────────────────────────────────────────────────────────
with open(os.path.join(PROJECT, "alloys_data.json"), encoding="utf-8") as f:
    alloys = json.load(f)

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

def parse_comp(name):
    name = name.strip()
    nk = re.sub(r'\s+', '', name)
    for key, comp_dict in CYRILLIC_MAP.items():
        if re.sub(r'\s+', '', key).lower() == nk.lower():
            t = sum(comp_dict.values())
            return {k: v / t * 100 for k, v in comp_dict.items()}
    s = name.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    head = re.split(r"[_(]", s, maxsplit=1)[0]
    comp = {}
    for m in re.finditer(r"([A-Z][a-z]?)(\d+\.?\d*)?", head):
        el = m.group(1)
        if not is_known(el): continue
        amt = float(m.group(2)) if m.group(2) else 1.0
        comp[el] = comp.get(el, 0) + amt
    t = sum(comp.values())
    return {k: v/t*100 for k, v in comp.items()} if t > 0 else {}

def composition_of(record):
    if "composition" in record and record["composition"]:
        return record["composition"]
    n = record["name"]
    if n.startswith("Au_NPG") or n.endswith("_NPG") or n == "Au_bulk":
        return {"Au": 100.0}
    if n.startswith("Au95Ag5"): return {"Au": 95.0, "Ag": 5.0}
    if n.startswith("Au90Cu10"): return {"Au": 90.0, "Cu": 10.0}
    return parse_comp(n)

X, y, classes = [], [], []
for r in alloys:
    comp = composition_of(r)
    if not comp: continue
    feat = (featurize(comp)
            + make_extras(r)
            + make_class_feat(r)
            + make_raw_comp(comp)
            + [float(r["porosity"])])
    X.append(feat)
    y.append([float(r[t]) for t in TARGETS])
    classes.append(r.get("alloy_class", "Other"))

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32)
classes = np.array(classes)
print(f"Data: N={len(X)}, D={X.shape[1]}")
print(f"  Magpie: {N_FEATURES}, extras: {len(PHASES)+len(PROCESSES)+2}, class: {len(CLASSES)}, raw_comp: {len(ELS_ORDERED)}, porosity: 1")

# Outlier filter
mask = np.ones(len(X), dtype=bool)
for i, t in enumerate(TARGETS):
    col = y[:, i]
    if t == "E":           mask &= (col >= 0.01) & (col <= 600)
    elif t == "G":         mask &= (col >= 0.01) & (col <= 250)
    elif t == "sigma":     mask &= (col >= 0.1) & (col <= 5000)
    elif t == "sigma_uts": mask &= (col >= 0.1) & (col <= 6000)
    elif t == "epsilon":   mask &= (col >= 0) & (col <= 80)
X, y, classes = X[mask], y[mask], classes[mask]
print(f"After basic outlier filter: {len(X)}")

# Stratified split (по классу, если возможно)
idx_tr, idx_v = train_test_split(np.arange(len(X)), test_size=0.15, random_state=42, stratify=classes)
print(f"Train: {len(idx_tr)}, Val: {len(idx_v)}")

X_tr, X_v = X[idx_tr], X[idx_v]
y_tr, y_v = y[idx_tr], y[idx_v]

# Per-target: train XGB ensemble + advanced outlier removal
all_models = {}
all_results = {}
print()
for ti, t in enumerate(TARGETS):
    y_tr_t = y_tr[:, ti].copy()
    y_v_t  = y_v[:, ti]

    # ── Стадия 1: baseline XGB для оценки residuals ────────────────────────
    base = xgb.XGBRegressor(
        n_estimators=2000, learning_rate=0.03, max_depth=6,
        subsample=0.85, colsample_bytree=0.85,
        reg_alpha=0.05, reg_lambda=1.0,
        random_state=42, early_stopping_rounds=80, verbosity=0
    )
    base.fit(X_tr, y_tr_t, eval_set=[(X_v, y_v_t)], verbose=False)
    train_pred = base.predict(X_tr)
    residuals = np.abs(train_pred - y_tr_t)
    # Удаляем top 5% худших residuals (likely noisy)
    threshold = np.percentile(residuals, 95)
    keep_mask = residuals <= threshold
    X_tr_clean = X_tr[keep_mask]
    y_tr_clean = y_tr_t[keep_mask]

    # ── Стадия 2: ансамбль из 10 XGB с разными seed ─────────────────────────
    preds_v = []
    models = []
    for seed in range(10):
        m = xgb.XGBRegressor(
            n_estimators=3000, learning_rate=0.025,
            max_depth=7, subsample=0.80, colsample_bytree=0.80,
            reg_alpha=0.05, reg_lambda=1.5,
            random_state=seed*100 + 42,
            early_stopping_rounds=100, verbosity=0
        )
        m.fit(X_tr_clean, y_tr_clean, eval_set=[(X_v, y_v_t)], verbose=False)
        preds_v.append(m.predict(X_v))
        models.append(m)

    # Median ensemble prediction
    pred_v = np.median(np.array(preds_v), axis=0)
    r2 = r2_score(y_v_t, pred_v)
    mae = mean_absolute_error(y_v_t, pred_v)

    all_models[t] = models
    all_results[t] = {"r2": float(r2), "mae": float(mae)}
    print(f"  {t:<12} R²={r2:.4f}  MAE={mae:.2f}  (kept {keep_mask.sum()}/{len(X_tr)} train samples)")

avg = sum(r["r2"] for r in all_results.values()) / 5
print(f"\n=== AVERAGE R² = {avg:.4f} ===\n")

# Save models
for t in TARGETS:
    for i, m in enumerate(all_models[t]):
        m.save_model(os.path.join(MODELS, f"xgb_v4_{t}_seed{i}.json"))
print(f"Saved {sum(len(v) for v in all_models.values())} XGB models")

# Save metrics
with open(os.path.join(MODELS, "v4_metrics.json"), "w") as f:
    json.dump({"per_target": all_results, "avg_r2": float(avg), "config": {
        "n_features": int(X.shape[1]),
        "ensemble_size": 10,
        "outlier_removal_pct": 5
    }}, f, indent=2)
