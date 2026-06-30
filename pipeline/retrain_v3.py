"""
v3: simpler architecture, MSE loss, ensemble, structural features, log on sigma/sigma_uts only.
Goal: keep R²=0.95 for E,G while restoring epsilon to ~0.75.
"""
import json, re, os, sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

PROJECT = r"Z:\AlloyPredictor\app"
MODELS  = os.path.join(PROJECT, "models")
sys.path.insert(0, PROJECT)
from element_properties import featurize, is_known, N_FEATURES, known_elements, feature_names

PHASES    = ["BCC", "FCC", "HCP", "MIXED", "OTHER", "UNKNOWN"]
PROCESSES = ["CAST", "ROLLED", "ANNEALED", "HIP", "SPS", "FORGED", "POWDER", "OTHER"]
EXTRA_LEN = len(PHASES) + len(PROCESSES) + 2

def one_hot(value, categories):
    return [1.0 if value == c else 0.0 for c in categories]

def make_extras(record):
    e = record.get("extra", {})
    return (one_hot(e.get("phase", "UNKNOWN"), PHASES)
            + one_hot(e.get("processing", "OTHER"), PROCESSES)
            + [e.get("grain_size_um", 0.0), e.get("HV", 0.0)])

class AlloyNet(nn.Module):
    """Простая полносвязная сеть (без per-target heads)."""
    def __init__(self, in_dim, out_dim, hidden_dims=[512, 256, 128, 64], dropout=0.25):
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

TARGETS = ["E", "G", "sigma", "epsilon", "sigma_uts"]
LOG_TARGETS = ["sigma", "sigma_uts"]   # только тяжёло-хвостовые напряжения

CFG = {
    "hidden_dims": [512, 256, 128, 64],
    "dropout":     0.25,
    "lr":          0.001,
    "weight_decay": 0.0001,
    "epochs":      2500,
    "patience":    200,
    "batch_size":  64,
    "aug_factor":  6,
    "aug_noise":   0.02,
    "val_split":   0.15,
    "n_models":    5,
}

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


# ── Load data ─────────────────────────────────────────────────────────────────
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
y_raw = np.array(y, dtype=np.float32)
print(f"Data: N={len(X)}, D={X.shape[1]}")

# Outlier filter
mask = np.ones(len(X), dtype=bool)
for i, t in enumerate(TARGETS):
    col = y_raw[:, i]
    if t == "E":         mask &= (col >= 0.01) & (col <= 600)
    elif t == "G":       mask &= (col >= 0.01) & (col <= 250)
    elif t == "sigma":   mask &= (col >= 0.1) & (col <= 5000)
    elif t == "sigma_uts": mask &= (col >= 0.1) & (col <= 6000)
    elif t == "epsilon":  mask &= (col >= 0) & (col <= 80)
print(f"After outlier filter: {mask.sum()}")
X, y_raw = X[mask], y_raw[mask]

# Log-transform только tail targets
y = y_raw.copy()
log_idx = [TARGETS.index(t) for t in LOG_TARGETS]
for i in log_idx:
    y[:, i] = np.log1p(y[:, i])

idx_tr, idx_v = train_test_split(np.arange(len(X)), test_size=CFG["val_split"], random_state=42)

X_tr_raw, y_tr_raw = X[idx_tr], y[idx_tr]
X_v_raw,  y_v_raw  = X[idx_v],  y[idx_v]
y_v_orig = y_raw[idx_v]  # для R²

# Augmentation
np.random.seed(42); torch.manual_seed(42)
X_aug = [X_tr_raw]; y_aug = [y_tr_raw]
for _ in range(CFG["aug_factor"] - 1):
    nx = np.random.normal(0, CFG["aug_noise"], X_tr_raw.shape).astype(np.float32) * np.maximum(np.abs(X_tr_raw), 1.0)
    ny = np.random.normal(0, CFG["aug_noise"], y_tr_raw.shape).astype(np.float32) * np.abs(y_tr_raw)
    X_aug.append(X_tr_raw + nx)
    y_aug.append(y_tr_raw + ny)
X_tr = np.concatenate(X_aug); y_tr = np.concatenate(y_aug)
print(f"Train (aug): {len(X_tr)}, Val: {len(X_v_raw)}")

x_scaler = StandardScaler().fit(X_tr)
y_scaler = StandardScaler().fit(y_tr)
X_tr_s = x_scaler.transform(X_tr).astype(np.float32)
X_v_s  = x_scaler.transform(X_v_raw).astype(np.float32)
y_tr_s = y_scaler.transform(y_tr).astype(np.float32)
y_v_s  = y_scaler.transform(y_v_raw).astype(np.float32)

train_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr_s)),
                          batch_size=CFG["batch_size"], shuffle=True, drop_last=True)
val_loader   = DataLoader(TensorDataset(torch.from_numpy(X_v_s),  torch.from_numpy(y_v_s)),
                          batch_size=CFG["batch_size"])

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Training {CFG['n_models']} models on {device}...")

loss_fn = nn.MSELoss()   # обратно MSE
D = X.shape[1]
ensemble_states = []

for seed in range(CFG["n_models"]):
    torch.manual_seed(seed * 100 + 42)
    np.random.seed(seed * 100 + 42)
    model = AlloyNet(D, len(TARGETS), CFG["hidden_dims"], CFG["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["epochs"])

    best_val = float("inf"); best_state = None; patience = 0
    for epoch in range(CFG["epochs"]):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        vloss = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                vloss += loss_fn(model(xb), yb).item() * len(xb)
        vloss /= len(val_loader.dataset)
        sched.step()

        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= CFG["patience"]:
                break
    print(f"  Model {seed+1}/{CFG['n_models']}  val={best_val:.4f}  epochs={epoch+1}")
    ensemble_states.append(best_state)

# Ensemble predict
def ensemble_predict(X_input):
    Xs = x_scaler.transform(X_input).astype(np.float32)
    preds = []
    for state in ensemble_states:
        m = AlloyNet(D, len(TARGETS), CFG["hidden_dims"], CFG["dropout"])
        m.load_state_dict(state); m.eval()
        with torch.no_grad():
            preds.append(m(torch.from_numpy(Xs)).numpy())
    avg = y_scaler.inverse_transform(np.mean(preds, axis=0))
    for i in log_idx:
        avg[:, i] = np.expm1(avg[:, i])
    return avg

print("\n=== Final R^2 (val held-out) ===")
pred_v = ensemble_predict(X_v_raw)
r2s = {}
for i, t in enumerate(TARGETS):
    r2 = r2_score(y_v_orig[:, i], pred_v[:, i])
    mae = mean_absolute_error(y_v_orig[:, i], pred_v[:, i])
    r2s[t] = r2
    print(f"  {t:12s} R^2={r2:.4f}  MAE={mae:.2f}")
avg = sum(r2s.values()) / len(r2s)
print(f"\n  AVERAGE R^2 = {avg:.4f}")

# Save
torch.save({
    "states": ensemble_states,
    "in_dim": D,
    "out_dim": len(TARGETS),
    "hidden_dims": CFG["hidden_dims"],
    "dropout": CFG["dropout"],
    "log_targets": LOG_TARGETS,
    "phases": PHASES,
    "processes": PROCESSES,
}, os.path.join(MODELS, "nn_ensemble.pt"))
joblib.dump(x_scaler, os.path.join(MODELS, "nn_scaler.pkl"))
joblib.dump(y_scaler, os.path.join(MODELS, "nn_target_scaler.pkl"))

total_params = sum(p.numel() for p in AlloyNet(D, len(TARGETS), CFG["hidden_dims"], CFG["dropout"]).parameters())
nn_info = {
    "model_type": "PyTorch MLP ensemble (Magpie + structural features)",
    "architecture": f"{D} -> {CFG['hidden_dims']} -> {len(TARGETS)}, ensemble x{CFG['n_models']}",
    "total_params_per_model": total_params,
    "ensemble_size": CFG["n_models"],
    "n_train": int(len(X)),
    "n_train_after_aug": int(len(X_tr)),
    "feature_type": "magpie+structural",
    "n_magpie_features": N_FEATURES,
    "n_extra_features": EXTRA_LEN,
    "phases": PHASES,
    "processes": PROCESSES,
    "log_targets": LOG_TARGETS,
    "feature_names": feature_names() + [f"phase_{p}" for p in PHASES] + [f"proc_{p}" for p in PROCESSES] + ["grain_size_um", "HV", "porosity"],
    "n_elements_supported": len(known_elements()),
    "elements": sorted(known_elements()),
    "targets": TARGETS,
    "target_labels": {
        "E":         "Модуль Юнга E (ГПа)",
        "G":         "Коэф. сдвиговой жёсткости G (ГПа)",
        "sigma":     "Предел прочности σ (МПа)",
        "epsilon":   "Пластичность ε (%)",
        "sigma_uts": "Прочность на разрыв σв (МПа)"
    },
    "metrics_val": {t: float(r2s[t]) for t in TARGETS},
    "avg_r2": float(avg),
    "config": CFG
}
with open(os.path.join(MODELS, "nn_info.json"), "w", encoding="utf-8") as f:
    json.dump(nn_info, f, ensure_ascii=False, indent=2)
print(f"Saved ensemble (x{CFG['n_models']} models, {total_params:,} params each)")
