"""
Дедупликация: для каждой пары (composition, processing) берём медиану свойств.
Это убирает противоречивую информацию вида:
  - 'Co1Cr1Fe1Mn1Ni1_CAST' имеет 39 записей с разбросом ε до 74%
  - Они все идут в модель и дают шум

После дедупликации обучаем CatBoost для ε на чистых данных.
"""
import json, os, sys, re
import numpy as np
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from collections import defaultdict

PROJECT = r"Z:\AlloyPredictor\app"
MODELS  = os.path.join(PROJECT, "models")
sys.path.insert(0, PROJECT)
from element_properties import featurize, is_known, known_elements

PHASES    = ["BCC", "FCC", "HCP", "MIXED", "OTHER", "UNKNOWN"]
PROCESSES = ["CAST", "ROLLED", "ANNEALED", "HIP", "SPS", "FORGED", "POWDER", "OTHER"]
CLASSES   = ["BMG", "MPEA", "Steel", "NPG", "Nanoporous", "Foam", "Other"]
ELS_ORDERED = known_elements()
TARGETS = ["E", "G", "sigma", "epsilon", "sigma_uts"]

def oh(v, c): return [1.0 if v == x else 0.0 for x in c]

def composition_of(r):
    if "composition" in r and r["composition"]: return r["composition"]
    return {}

with open(os.path.join(PROJECT, "alloys_data.json"), encoding="utf-8") as f:
    alloys = json.load(f)

# Дедупликация: ключ = (rounded_composition, processing)
groups = defaultdict(list)
for r in alloys:
    c = composition_of(r)
    if not c: continue
    proc = r.get("extra", {}).get("processing", "OTHER")
    key = (frozenset((el, round(v*2)/2) for el, v in c.items() if v > 0.1), proc)
    groups[key].append(r)

print(f"Original: {len(alloys)} alloys")
print(f"Unique (composition, processing): {len(groups)}")

# Берём медианные значения из каждой группы
dedup = []
for key, recs in groups.items():
    base = dict(recs[0])  # take first as template (composition, name, extras)
    if len(recs) > 1:
        # Median across the group
        for t in TARGETS:
            vals = sorted([r[t] for r in recs])
            base[t] = vals[len(vals)//2]   # median
        base["name"] = base["name"] + f"_med{len(recs)}"
        base["porosity"] = sorted([r["porosity"] for r in recs])[len(recs)//2]
    dedup.append(base)

print(f"After median dedup: {len(dedup)} unique entries")

# Featurize
X, y, classes = [], [], []
for r in dedup:
    comp = composition_of(r)
    feat = (featurize(comp)
            + oh(r.get("extra",{}).get("phase","UNKNOWN"), PHASES)
            + oh(r.get("extra",{}).get("processing","OTHER"), PROCESSES)
            + [r.get("extra",{}).get("grain_size_um",0.0), r.get("extra",{}).get("HV",0.0)]
            + oh(r.get("alloy_class","Other"), CLASSES)
            + [comp.get(el, 0.0) for el in ELS_ORDERED]
            + [float(r["porosity"])])
    X.append(feat); y.append([float(r[t]) for t in TARGETS])
    classes.append(r.get("alloy_class","Other"))

X = np.array(X, dtype=np.float32); y = np.array(y, dtype=np.float32); classes = np.array(classes)

# Filter outliers
mask = np.ones(len(X), dtype=bool)
for i, t in enumerate(TARGETS):
    col = y[:, i]
    if t=="E": mask &= (col>=0.01)&(col<=600)
    elif t=="G": mask &= (col>=0.01)&(col<=250)
    elif t=="sigma": mask &= (col>=0.1)&(col<=5000)
    elif t=="sigma_uts": mask &= (col>=0.1)&(col<=6000)
    elif t=="epsilon": mask &= (col>=0)&(col<=80)
X, y, classes = X[mask], y[mask], classes[mask]
print(f"After outlier filter: {len(X)}")

idx_tr, idx_v = train_test_split(np.arange(len(X)), test_size=0.15, random_state=42, stratify=classes)
X_tr, X_v = X[idx_tr], X[idx_v]
y_tr, y_v = y[idx_tr], y[idx_v]
print(f"Train: {len(idx_tr)}, Val: {len(idx_v)}\n")

# Train all 5 targets with all methods, pick best
print("=== Per-target best method ===")
results = {}
all_models = {}
for ti, t in enumerate(TARGETS):
    y_tr_t = y_tr[:, ti]
    y_v_t  = y_v[:, ti]
    candidates = {}

    # XGB ensemble
    preds = []
    xgb_models = []
    for s in range(8):
        m = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.025, max_depth=7,
                              subsample=0.85, colsample_bytree=0.85, reg_alpha=0.05, reg_lambda=1.5,
                              random_state=s*100+42, early_stopping_rounds=80, verbosity=0)
        m.fit(X_tr, y_tr_t, eval_set=[(X_v, y_v_t)], verbose=False)
        preds.append(m.predict(X_v))
        xgb_models.append(m)
    candidates["XGB"] = (r2_score(y_v_t, np.median(preds, axis=0)), np.median(preds, axis=0), xgb_models)

    # CatBoost ensemble
    preds = []
    cat_models = []
    for s in range(5):
        m = CatBoostRegressor(iterations=1500, learning_rate=0.03, depth=8,
                              random_seed=s*100+42, verbose=False, early_stopping_rounds=80)
        m.fit(X_tr, y_tr_t, eval_set=(X_v, y_v_t), verbose=False)
        preds.append(m.predict(X_v))
        cat_models.append(m)
    candidates["Cat"] = (r2_score(y_v_t, np.median(preds, axis=0)), np.median(preds, axis=0), cat_models)

    best_name, (r2, pred, models) = max(candidates.items(), key=lambda x: x[1][0])
    mae = mean_absolute_error(y_v_t, pred)
    print(f"  {t:<12} XGB={candidates['XGB'][0]:.4f}  Cat={candidates['Cat'][0]:.4f}  🏆 {best_name} R²={r2:.4f}")
    results[t] = {"r2": float(r2), "mae": float(mae), "method": best_name}
    all_models[t] = (best_name, models)

avg = sum(r["r2"] for r in results.values()) / 5
print(f"\n========================================")
print(f"  DEDUPLICATED AVERAGE R² = {avg:.4f}")
print(f"========================================")
for t in TARGETS:
    print(f"  {t:<12} {results[t]['method']:<5} R²={results[t]['r2']:.4f}  MAE={results[t]['mae']:.2f}")

# Save best models per target
for t, (name, models) in all_models.items():
    for i, m in enumerate(models):
        if name == "XGB":
            m.save_model(os.path.join(MODELS, f"dedup_xgb_{t}_seed{i}.json"))
        else:
            m.save_model(os.path.join(MODELS, f"dedup_cat_{t}_seed{i}.cbm"))

# Save dedup info
info = {
    "n_original": len(alloys),
    "n_dedup": len(dedup),
    "n_train": int(mask.sum()),
    "metrics_dedup": {t: results[t] for t in TARGETS},
    "avg_r2_dedup": float(avg)
}
with open(os.path.join(MODELS, "dedup_metrics.json"), "w") as f:
    json.dump(info, f, indent=2)
print(f"\nSaved dedup models and dedup_metrics.json")
