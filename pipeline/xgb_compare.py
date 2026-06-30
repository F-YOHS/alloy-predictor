"""
Trains XGBoost on the same Magpie+structural features and compares R² with the NN ensemble.
Goal: see if XGBoost can do better on sigma, epsilon, sigma_uts.
"""
import json, re, os, sys
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

PROJECT = r"Z:\AlloyPredictor\app"
sys.path.insert(0, PROJECT)
from element_properties import featurize, is_known, N_FEATURES, known_elements

PHASES    = ["BCC", "FCC", "HCP", "MIXED", "OTHER", "UNKNOWN"]
PROCESSES = ["CAST", "ROLLED", "ANNEALED", "HIP", "SPS", "FORGED", "POWDER", "OTHER"]

def one_hot(value, categories):
    return [1.0 if value == c else 0.0 for c in categories]

def make_extras(record):
    e = record.get("extra", {})
    return (one_hot(e.get("phase", "UNKNOWN"), PHASES)
            + one_hot(e.get("processing", "OTHER"), PROCESSES)
            + [e.get("grain_size_um", 0.0), e.get("HV", 0.0)])

TARGETS = ["E", "G", "sigma", "epsilon", "sigma_uts"]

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

def norm_sub(s):
    return s.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))

def parse_comp(name):
    name = name.strip()
    nk = re.sub(r'\s+', '', name)
    for key, comp_dict in CYRILLIC_MAP.items():
        if re.sub(r'\s+', '', key).lower() == nk.lower():
            t = sum(comp_dict.values())
            return {k: v / t * 100 for k, v in comp_dict.items()}
    s = norm_sub(str(name))
    head = re.split(r"[_(]", s, maxsplit=1)[0]
    comp = {}
    for m in re.finditer(r"([A-Z][a-z]?)(\d+\.?\d*)?", head):
        el = m.group(1)
        if not is_known(el): continue
        amt = float(m.group(2)) if m.group(2) else 1.0
        comp[el] = comp.get(el, 0) + amt
    t = sum(comp.values())
    return {k: v/t*100 for k,v in comp.items()} if t > 0 else {}

def composition_of(record):
    if "composition" in record and record["composition"]:
        return record["composition"]
    n = record["name"]
    if n.startswith("Au_NPG") or n.endswith("_NPG") or n == "Au_bulk":
        return {"Au": 100.0}
    if n.startswith("Au95Ag5"): return {"Au": 95.0, "Ag": 5.0}
    if n.startswith("Au90Cu10"): return {"Au": 90.0, "Cu": 10.0}
    return parse_comp(n)

with open(os.path.join(PROJECT, "alloys_data.json"), encoding="utf-8") as f:
    alloys = json.load(f)

X, y = [], []
for r in alloys:
    comp = composition_of(r)
    if not comp: continue
    feat = featurize(comp) + make_extras(r) + [float(r["porosity"])]
    X.append(feat)
    y.append([float(r[t]) for t in TARGETS])
X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32)

# Same outlier filter
mask = np.ones(len(X), dtype=bool)
for i, t in enumerate(TARGETS):
    col = y[:, i]
    if t == "E":           mask &= (col >= 0.01) & (col <= 600)
    elif t == "G":         mask &= (col >= 0.01) & (col <= 250)
    elif t == "sigma":     mask &= (col >= 0.1) & (col <= 5000)
    elif t == "sigma_uts": mask &= (col >= 0.1) & (col <= 6000)
    elif t == "epsilon":   mask &= (col >= 0) & (col <= 80)
X, y = X[mask], y[mask]
print(f"Data: N={len(X)}, D={X.shape[1]}")

idx_tr, idx_v = train_test_split(np.arange(len(X)), test_size=0.15, random_state=42)
print(f"Train: {len(idx_tr)}, Val: {len(idx_v)}")

X_tr, X_v = X[idx_tr], X[idx_v]
y_tr, y_v = y[idx_tr], y[idx_v]

# XGBoost per target
print("\nXGBoost per target:")
print(f"{'Target':<12} {'R^2':>10} {'MAE':>12}")
xgb_results = {}
for i, t in enumerate(TARGETS):
    model = xgb.XGBRegressor(
        n_estimators=2000,
        learning_rate=0.03,
        max_depth=7,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=1.0,
        random_state=42,
        early_stopping_rounds=80,
        verbosity=0
    )
    model.fit(X_tr, y_tr[:, i], eval_set=[(X_v, y_v[:, i])], verbose=False)
    pred = model.predict(X_v)
    r2 = r2_score(y_v[:, i], pred)
    mae = mean_absolute_error(y_v[:, i], pred)
    xgb_results[t] = (r2, mae)
    print(f"  {t:<12} {r2:>10.4f} {mae:>10.2f}")

avg = sum(r[0] for r in xgb_results.values()) / 5
print(f"\nAverage R^2: {avg:.4f}")

# Save XGB results
import pickle
with open(os.path.join(PROJECT, "models", "xgb_metrics.json"), "w") as f:
    json.dump({t: {"r2": float(xgb_results[t][0]), "mae": float(xgb_results[t][1])} for t in TARGETS}, f, indent=2)
print("\nSaved XGB metrics to models/xgb_metrics.json")
