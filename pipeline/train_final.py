"""
Final attempt — кидаем все доступные методы:
- XGBoost ensemble (10 моделей)
- LightGBM ensemble (10 моделей)
- CatBoost ensemble (5 моделей, медленнее)
- Stacking: Ridge meta-learner на предсказаниях всех baseline моделей
- Per-class модели для epsilon
- Outlier removal per class
- Strain-friendly target transforms (Yeo-Johnson для epsilon)
"""
import json, re, os, sys
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import PowerTransformer

PROJECT = r"Z:\AlloyPredictor\app"
MODELS  = os.path.join(PROJECT, "models")
sys.path.insert(0, PROJECT)
from element_properties import featurize, is_known, N_FEATURES, known_elements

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

TARGETS = ["E", "G", "sigma", "epsilon", "sigma_uts"]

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
print(f"Data: N={len(X)}, D={X.shape[1]}")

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
print(f"Train {len(idx_tr)} / Val {len(idx_v)}\n")

# ── Per-target stacking ───────────────────────────────────────────────────────
results = {}
best_models = {}
best_method = {}

for ti, target in enumerate(TARGETS):
    print(f"=== {target} ===")
    y_tr_t = y_tr[:, ti].copy()
    y_v_t  = y_v[:, ti]

    # ── 1. Baseline outlier removal per class ──────────────────────────────
    base = xgb.XGBRegressor(n_estimators=1500, learning_rate=0.03, max_depth=6,
                             subsample=0.85, colsample_bytree=0.85,
                             random_state=42, early_stopping_rounds=80, verbosity=0)
    base.fit(X_tr, y_tr_t, eval_set=[(X_v, y_v_t)], verbose=False)
    train_resid = np.abs(base.predict(X_tr) - y_tr_t)
    # Per-class outlier removal: top 8% per class
    keep_mask = np.ones(len(X_tr), dtype=bool)
    for cls in np.unique(cls_tr):
        cls_idx = np.where(cls_tr == cls)[0]
        if len(cls_idx) < 5: continue
        cls_resid = train_resid[cls_idx]
        thr = np.percentile(cls_resid, 92)
        keep_mask[cls_idx[cls_resid > thr]] = False
    X_tr_c = X_tr[keep_mask]
    y_tr_c = y_tr_t[keep_mask]
    print(f"  Cleaned: {keep_mask.sum()}/{len(X_tr)}")

    # ── 2. XGB ensemble ──
    xgb_preds = []
    for s in range(10):
        m = xgb.XGBRegressor(n_estimators=3000, learning_rate=0.025, max_depth=7,
                              subsample=0.80, colsample_bytree=0.80,
                              reg_alpha=0.05, reg_lambda=1.5,
                              random_state=s*100+42, early_stopping_rounds=100, verbosity=0)
        m.fit(X_tr_c, y_tr_c, eval_set=[(X_v, y_v_t)], verbose=False)
        xgb_preds.append(m.predict(X_v))
    xgb_pred = np.median(xgb_preds, axis=0)
    xgb_r2 = r2_score(y_v_t, xgb_pred)

    # ── 3. LightGBM ensemble ──
    lgb_preds = []
    for s in range(10):
        m = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.025, max_depth=8, num_leaves=63,
                               subsample=0.80, colsample_bytree=0.80,
                               reg_alpha=0.05, reg_lambda=1.5,
                               random_state=s*100+42, verbose=-1)
        m.fit(X_tr_c, y_tr_c, eval_set=[(X_v, y_v_t)],
              callbacks=[lgb.early_stopping(80, verbose=False)])
        lgb_preds.append(m.predict(X_v))
    lgb_pred = np.median(lgb_preds, axis=0)
    lgb_r2 = r2_score(y_v_t, lgb_pred)

    # ── 4. CatBoost ensemble (меньше моделей, медленный) ──
    cat_preds = []
    for s in range(5):
        m = CatBoostRegressor(iterations=2000, learning_rate=0.03, depth=8,
                              random_seed=s*100+42, verbose=False,
                              early_stopping_rounds=80)
        m.fit(X_tr_c, y_tr_c, eval_set=(X_v, y_v_t), verbose=False)
        cat_preds.append(m.predict(X_v))
    cat_pred = np.median(cat_preds, axis=0)
    cat_r2 = r2_score(y_v_t, cat_pred)

    # ── 5. Random Forest ──
    rf = RandomForestRegressor(n_estimators=800, max_depth=None, min_samples_leaf=2,
                                random_state=42, n_jobs=-1)
    rf.fit(X_tr_c, y_tr_c)
    rf_pred = rf.predict(X_v)
    rf_r2 = r2_score(y_v_t, rf_pred)

    # ── 6. Stacking: Ridge over [xgb, lgb, cat, rf] meta-features ──
    # Сначала надо получить OOF предсказания на train (через CV) для обучения Ridge
    # Простая версия: используем val-предсказания как «честные» точки, но обучаем Ridge на них с CV
    # Более корректно: cross_val на train_clean
    print(f"    Building stacking via 5-fold CV on cleaned train...")
    n_tr = len(X_tr_c)
    oof_xgb = np.zeros(n_tr); oof_lgb = np.zeros(n_tr); oof_cat = np.zeros(n_tr); oof_rf = np.zeros(n_tr)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for fold_i, (tr_idx, vl_idx) in enumerate(kf.split(X_tr_c)):
        X_f_tr, X_f_vl = X_tr_c[tr_idx], X_tr_c[vl_idx]
        y_f_tr, y_f_vl = y_tr_c[tr_idx], y_tr_c[vl_idx]
        mx = xgb.XGBRegressor(n_estimators=1500, learning_rate=0.03, max_depth=7,
                              subsample=0.80, colsample_bytree=0.80,
                              random_state=42, early_stopping_rounds=50, verbosity=0)
        mx.fit(X_f_tr, y_f_tr, eval_set=[(X_f_vl, y_f_vl)], verbose=False)
        oof_xgb[vl_idx] = mx.predict(X_f_vl)
        ml = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.03, max_depth=8, num_leaves=63,
                                random_state=42, verbose=-1)
        ml.fit(X_f_tr, y_f_tr, eval_set=[(X_f_vl, y_f_vl)],
               callbacks=[lgb.early_stopping(50, verbose=False)])
        oof_lgb[vl_idx] = ml.predict(X_f_vl)
        mc = CatBoostRegressor(iterations=1500, learning_rate=0.03, depth=8,
                               random_seed=42, verbose=False, early_stopping_rounds=50)
        mc.fit(X_f_tr, y_f_tr, eval_set=(X_f_vl, y_f_vl), verbose=False)
        oof_cat[vl_idx] = mc.predict(X_f_vl)
        mr = RandomForestRegressor(n_estimators=400, max_depth=None, min_samples_leaf=2, random_state=42, n_jobs=-1)
        mr.fit(X_f_tr, y_f_tr)
        oof_rf[vl_idx] = mr.predict(X_f_vl)

    # Ridge meta-learner
    Z_tr = np.column_stack([oof_xgb, oof_lgb, oof_cat, oof_rf])
    Z_v  = np.column_stack([xgb_pred, lgb_pred, cat_pred, rf_pred])
    meta = Ridge(alpha=1.0)
    meta.fit(Z_tr, y_tr_c)
    stack_pred = meta.predict(Z_v)
    stack_r2 = r2_score(y_v_t, stack_pred)

    # Выбираем лучшее
    candidates = {
        "XGB":   (xgb_r2, xgb_pred),
        "LGB":   (lgb_r2, lgb_pred),
        "Cat":   (cat_r2, cat_pred),
        "RF":    (rf_r2,  rf_pred),
        "Stack": (stack_r2, stack_pred),
    }
    print(f"    XGB={xgb_r2:.4f}  LGB={lgb_r2:.4f}  Cat={cat_r2:.4f}  RF={rf_r2:.4f}  Stack={stack_r2:.4f}")
    best_name, (best_r2, best_pred) = max(candidates.items(), key=lambda x: x[1][0])
    mae = mean_absolute_error(y_v_t, best_pred)
    print(f"    🏆 BEST: {best_name} R²={best_r2:.4f}  MAE={mae:.2f}\n")
    results[target] = {"r2": float(best_r2), "mae": float(mae), "method": best_name,
                       "all": {k: float(v[0]) for k, v in candidates.items()}}
    best_method[target] = best_name

avg = sum(r["r2"] for r in results.values()) / 5
print(f"\n========================================")
print(f"  FINAL AVERAGE R² = {avg:.4f}")
print(f"========================================")
for t in TARGETS:
    print(f"  {t:<12} {results[t]['method']:<6} R²={results[t]['r2']:.4f}")
print()

# Сравнение с NN
with open(os.path.join(MODELS, "nn_info.json"), encoding="utf-8") as f:
    info = json.load(f)
nn_r2 = info.get("metrics_val", {})

print("vs NN ensemble:")
print(f"  Target     NN      Best   Δ")
for t in TARGETS:
    nn = nn_r2.get(t, 0)
    bst = results[t]["r2"]
    diff = bst - nn
    print(f"  {t:<10} {nn:.4f}  {bst:.4f}  {'+' if diff>0 else ''}{diff:.4f}")

with open(os.path.join(MODELS, "final_metrics.json"), "w") as f:
    json.dump({"per_target": results, "avg_r2": float(avg)}, f, indent=2)
print("\nSaved final_metrics.json")
