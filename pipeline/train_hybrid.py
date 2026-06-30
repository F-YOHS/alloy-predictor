"""
Trains XGBoost models for sigma, epsilon, sigma_uts and saves them.
NN ensemble (already trained) handles E and G.
Hybrid inference: NN for E,G, XGB for the rest.
"""
import json, re, os, sys
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

PROJECT = r"Z:\AlloyPredictor\app"
MODELS  = os.path.join(PROJECT, "models")
sys.path.insert(0, PROJECT)
from element_properties import featurize, is_known, N_FEATURES, known_elements, feature_names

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
XGB_TARGETS = ["sigma", "epsilon", "sigma_uts"]   # эти будем учить XGB-моделями
NN_TARGETS  = ["E", "G"]                            # эти остаются за нейросетью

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
X_tr, X_v = X[idx_tr], X[idx_v]
y_tr, y_v = y[idx_tr], y[idx_v]

print(f"Training XGBoost models for {XGB_TARGETS}...\n")
xgb_models = {}
results = {}
for t in XGB_TARGETS:
    i = TARGETS.index(t)
    model = xgb.XGBRegressor(
        n_estimators=3000,
        learning_rate=0.025,
        max_depth=7,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=1.0,
        random_state=42,
        early_stopping_rounds=100,
        verbosity=0
    )
    model.fit(X_tr, y_tr[:, i], eval_set=[(X_v, y_v[:, i])], verbose=False)
    pred = model.predict(X_v)
    r2 = r2_score(y_v[:, i], pred)
    mae = mean_absolute_error(y_v[:, i], pred)
    xgb_models[t] = model
    results[t] = {"r2": float(r2), "mae": float(mae)}
    print(f"  {t:<12} R^2={r2:.4f}  MAE={mae:.2f}  n_trees={model.best_iteration+1}")

# Сохраняем XGB модели
for t, m in xgb_models.items():
    m.save_model(os.path.join(MODELS, f"xgb_{t}.json"))
print(f"\nSaved {len(xgb_models)} XGB models to models/xgb_*.json")

# Подгружаем уже сохранённые метрики NN из nn_info.json
with open(os.path.join(MODELS, "nn_info.json"), encoding="utf-8") as f:
    nn_info = json.load(f)
nn_metrics = nn_info["metrics_val"]

# Гибридные метрики (NN для E, G; XGB для остальных)
hybrid = {}
for t in TARGETS:
    if t in NN_TARGETS:
        hybrid[t] = float(nn_metrics[t])
    else:
        hybrid[t] = results[t]["r2"]

avg = sum(hybrid.values()) / len(hybrid)
print(f"\n=== Hybrid metrics (NN E,G + XGB σ,ε,σв) ===")
for t, r in hybrid.items():
    icon = "✓" if r >= 0.95 else ("○" if r >= 0.85 else "△")
    print(f"  {icon} {t:<12} R^2={r:.4f}")
print(f"\n  AVERAGE R^2 = {avg:.4f}")

# Обновляем nn_info.json
nn_info["model_type"] = "Hybrid: PyTorch MLP ensemble + XGBoost"
nn_info["hybrid_routing"] = {
    "nn_targets":  NN_TARGETS,
    "xgb_targets": XGB_TARGETS
}
nn_info["xgb_metrics"] = results
nn_info["metrics_val_hybrid"] = {k: float(v) for k, v in hybrid.items()}
nn_info["avg_r2_hybrid"] = float(avg)
with open(os.path.join(MODELS, "nn_info.json"), "w", encoding="utf-8") as f:
    json.dump(nn_info, f, ensure_ascii=False, indent=2)
print(f"\nUpdated nn_info.json with hybrid metrics")
