"""
Сохраняет финальный набор моделей для production:
- NN ensemble (уже есть) для E, G
- XGBoost v4 ensemble (уже есть, в файлах xgb_v4_*) для sigma и sigma_uts
- CatBoost ensemble для epsilon (новый)
Обновляет nn_info.json с финальными метриками.
"""
import json, os, sys, re
import numpy as np
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

PROJECT = r"Z:\AlloyPredictor\app"
MODELS  = os.path.join(PROJECT, "models")
sys.path.insert(0, PROJECT)
from element_properties import featurize, is_known, known_elements, N_FEATURES

PHASES    = ["BCC", "FCC", "HCP", "MIXED", "OTHER", "UNKNOWN"]
PROCESSES = ["CAST", "ROLLED", "ANNEALED", "HIP", "SPS", "FORGED", "POWDER", "OTHER"]
CLASSES   = ["BMG", "MPEA", "Steel", "NPG", "Nanoporous", "Foam", "Other"]
ELS_ORDERED = known_elements()

def oh(v, cats): return [1.0 if v == c else 0.0 for c in cats]

def make_extras(r):
    e = r.get("extra", {})
    return (oh(e.get("phase","UNKNOWN"), PHASES) + oh(e.get("processing","OTHER"), PROCESSES)
            + [e.get("grain_size_um",0.0), e.get("HV",0.0)])

def make_class_feat(r): return oh(r.get("alloy_class","Other"), CLASSES)
def make_raw_comp(c): return [c.get(el, 0.0) for el in ELS_ORDERED]

CYRILLIC_MAP = {
    "Сталь20Х13": {"Fe":67,"Cr":13,"C":0.2}, "Сталь12Х18Н10Т": {"Fe":68,"Cr":18,"Ni":10,"Ti":0.5,"C":0.12},
    "Х18Н10Т": {"Fe":68,"Cr":18,"Ni":10,"Ti":0.5}, "Х17Н2": {"Fe":79,"Cr":17,"Ni":2},
    "Х12МФ": {"Fe":83,"Cr":12,"Mo":0.5,"V":0.2}, "МедьМ2": {"Cu":99.7}, "МедьМ1": {"Cu":99.9},
    "СТЕМЕТ1101": {"Cu":80,"Ni":15,"Fe":5}, "СТЕМЕТ1201": {"Ti":50,"Cu":50}, "СТЕМЕТ1203": {"Ti":50,"Cu":50},
}
def parse_comp(name):
    name = name.strip(); nk = re.sub(r'\s+', '', name)
    for key, cd in CYRILLIC_MAP.items():
        if re.sub(r'\s+','',key).lower() == nk.lower():
            t = sum(cd.values()); return {k: v/t*100 for k,v in cd.items()}
    s = name.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉","0123456789"))
    head = re.split(r"[_(]", s, maxsplit=1)[0]
    comp = {}
    for m in re.finditer(r"([A-Z][a-z]?)(\d+\.?\d*)?", head):
        el = m.group(1)
        if not is_known(el): continue
        comp[el] = comp.get(el,0) + (float(m.group(2)) if m.group(2) else 1.0)
    t = sum(comp.values())
    return {k: v/t*100 for k,v in comp.items()} if t>0 else {}

def composition_of(r):
    if "composition" in r and r["composition"]: return r["composition"]
    n = r["name"]
    if "Au_NPG" in n or n == "Au_bulk": return {"Au":100.0}
    if n.startswith("Au95Ag5"): return {"Au":95,"Ag":5}
    if n.startswith("Au90Cu10"): return {"Au":90,"Cu":10}
    return parse_comp(n)

TARGETS = ["E", "G", "sigma", "epsilon", "sigma_uts"]

with open(os.path.join(PROJECT, "alloys_data.json"), encoding="utf-8") as f:
    alloys = json.load(f)

X, y, classes = [], [], []
for r in alloys:
    comp = composition_of(r)
    if not comp: continue
    feat = featurize(comp) + make_extras(r) + make_class_feat(r) + make_raw_comp(comp) + [float(r["porosity"])]
    X.append(feat); y.append([float(r[t]) for t in TARGETS])
    classes.append(r.get("alloy_class","Other"))

X = np.array(X, dtype=np.float32); y = np.array(y, dtype=np.float32); classes = np.array(classes)

# Outlier filter
mask = np.ones(len(X), dtype=bool)
for i, t in enumerate(TARGETS):
    col = y[:, i]
    if t=="E": mask &= (col>=0.01)&(col<=600)
    elif t=="G": mask &= (col>=0.01)&(col<=250)
    elif t=="sigma": mask &= (col>=0.1)&(col<=5000)
    elif t=="sigma_uts": mask &= (col>=0.1)&(col<=6000)
    elif t=="epsilon": mask &= (col>=0)&(col<=80)
X, y, classes = X[mask], y[mask], classes[mask]

idx_tr, idx_v = train_test_split(np.arange(len(X)), test_size=0.15, random_state=42, stratify=classes)
X_tr, X_v = X[idx_tr], X[idx_v]
y_tr, y_v = y[idx_tr], y[idx_v]
cls_tr, cls_v = classes[idx_tr], classes[idx_v]
print(f"D={X.shape[1]}, Train={len(idx_tr)}, Val={len(idx_v)}")

# ── CatBoost для epsilon (5 моделей, медиана) ──
print("\n=== CatBoost for epsilon (ensemble of 5) ===")
ti = TARGETS.index("epsilon")
y_tr_e = y_tr[:, ti].copy()
y_v_e  = y_v[:, ti]

# Per-class outlier removal
base = xgb.XGBRegressor(n_estimators=1500, learning_rate=0.03, max_depth=6,
                        random_state=42, early_stopping_rounds=80, verbosity=0)
base.fit(X_tr, y_tr_e, eval_set=[(X_v, y_v_e)], verbose=False)
resid = np.abs(base.predict(X_tr) - y_tr_e)
keep = np.ones(len(X_tr), dtype=bool)
for cls in np.unique(cls_tr):
    cls_idx = np.where(cls_tr == cls)[0]
    if len(cls_idx) < 5: continue
    thr = np.percentile(resid[cls_idx], 92)
    keep[cls_idx[resid[cls_idx] > thr]] = False
X_tr_c, y_tr_c = X_tr[keep], y_tr_e[keep]
print(f"Cleaned: {keep.sum()}/{len(X_tr)}")

cat_models = []
preds = []
for s in range(5):
    m = CatBoostRegressor(iterations=2000, learning_rate=0.03, depth=8,
                          random_seed=s*100+42, verbose=False, early_stopping_rounds=80)
    m.fit(X_tr_c, y_tr_c, eval_set=(X_v, y_v_e), verbose=False)
    preds.append(m.predict(X_v))
    cat_models.append(m)
pred = np.median(preds, axis=0)
eps_r2 = r2_score(y_v_e, pred)
eps_mae = mean_absolute_error(y_v_e, pred)
print(f"Epsilon CatBoost ensemble: R²={eps_r2:.4f}  MAE={eps_mae:.2f}")
for i, m in enumerate(cat_models):
    m.save_model(os.path.join(MODELS, f"cat_epsilon_seed{i}.cbm"))
print(f"Saved {len(cat_models)} CatBoost models")

# ── XGBoost v4 ensemble уже сохранён в xgb_v4_*. Проверим метрики ──
print("\n=== Verifying saved XGB v4 ensembles for sigma, sigma_uts ===")
final = {}
for tgt in ["sigma", "sigma_uts"]:
    tj = TARGETS.index(tgt)
    yv = y_v[:, tj]
    preds = []
    for s in range(10):
        m = xgb.XGBRegressor(); m.load_model(os.path.join(MODELS, f"xgb_v4_{tgt}_seed{s}.json"))
        preds.append(m.predict(X_v))
    p = np.median(preds, axis=0)
    r2 = r2_score(yv, p); mae = mean_absolute_error(yv, p)
    print(f"  {tgt}: R²={r2:.4f}  MAE={mae:.2f}")
    final[tgt] = {"r2": float(r2), "mae": float(mae)}

# NN metrics (E, G) — берём из существующего nn_info.json
with open(os.path.join(MODELS, "nn_info.json"), encoding="utf-8") as f:
    info = json.load(f)
nn_metrics = info.get("metrics_val", {})

hybrid = {
    "E":         {"r2": float(nn_metrics["E"]),         "method": "NN ensemble (5 MLPs)"},
    "G":         {"r2": float(nn_metrics["G"]),         "method": "NN ensemble (5 MLPs)"},
    "sigma":     {"r2": final["sigma"]["r2"],           "method": "XGBoost ensemble (10 models)"},
    "epsilon":   {"r2": float(eps_r2),                  "method": "CatBoost ensemble (5 models)"},
    "sigma_uts": {"r2": final["sigma_uts"]["r2"],       "method": "XGBoost ensemble (10 models)"},
}
avg = sum(v["r2"] for v in hybrid.values()) / 5
print(f"\n========================================")
print(f"  FINAL HYBRID R²:")
for t in TARGETS:
    print(f"    {t:<12} {hybrid[t]['r2']:.4f}  ({hybrid[t]['method']})")
print(f"  AVERAGE = {avg:.4f}")
print(f"========================================")

# Update nn_info.json with final routing
info["model_type"] = "Hybrid: MLP ensemble (E,G) + XGBoost (σ,σв) + CatBoost (ε)"
info["hybrid_routing"] = {
    "nn_targets":   ["E", "G"],
    "xgb_targets":  ["sigma", "sigma_uts"],
    "cat_targets":  ["epsilon"]
}
info["metrics_val_final"] = {t: float(hybrid[t]["r2"]) for t in TARGETS}
info["method_final"]     = {t: hybrid[t]["method"] for t in TARGETS}
info["avg_r2_final"]     = float(avg)
info["classes"]          = CLASSES
info["xgb_v4_ensemble_size"] = 10
info["cat_ensemble_size"]    = 5
info["n_features_final"]     = int(X.shape[1])

with open(os.path.join(MODELS, "nn_info.json"), "w", encoding="utf-8") as f:
    json.dump(info, f, ensure_ascii=False, indent=2)
print("\nUpdated nn_info.json")
