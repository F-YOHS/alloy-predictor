"""
v2 retraining:
- Magpie features + extras (phase, processing, grain_size, HV)
- Log-transform skewed targets (sigma, sigma_uts, epsilon)
- Per-target output heads
- Ensemble of 5 models with different seeds
- Saves all models + meta for inference
"""
import json, re, os, sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

PROJECT = r"Z:\AlloyPredictor\app"
MODELS  = os.path.join(PROJECT, "models")
sys.path.insert(0, PROJECT)
from element_properties import featurize, is_known, N_FEATURES, known_elements, feature_names

# ── Категориальные значения (one-hot) ─────────────────────────────────────────
PHASES     = ["BCC", "FCC", "HCP", "MIXED", "OTHER", "UNKNOWN"]
PROCESSES  = ["CAST", "ROLLED", "ANNEALED", "HIP", "SPS", "FORGED", "POWDER", "OTHER"]

def one_hot(value, categories):
    return [1.0 if value == c else 0.0 for c in categories]

EXTRA_LEN = len(PHASES) + len(PROCESSES) + 2   # +grain_size, +HV
print(f"Magpie: {N_FEATURES}, extras: {EXTRA_LEN}, porosity: 1, total: {N_FEATURES + EXTRA_LEN + 1}")

def make_extras(record):
    e = record.get("extra", {})
    phase = e.get("phase", "UNKNOWN")
    proc  = e.get("processing", "OTHER")
    gs    = e.get("grain_size_um", 0.0)
    hv    = e.get("HV", 0.0)
    return one_hot(phase, PHASES) + one_hot(proc, PROCESSES) + [gs, hv]

class AlloyNetV2(nn.Module):
    """Per-target heads on top of shared trunk."""
    def __init__(self, in_dim, n_targets, trunk=[512, 256], head=[128, 64], dropout=0.30):
        super().__init__()
        trunk_layers = []
        prev = in_dim
        for h in trunk:
            trunk_layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        self.trunk = nn.Sequential(*trunk_layers)
        # Один head на каждый таргет
        self.heads = nn.ModuleList()
        for _ in range(n_targets):
            layers = []
            ph = prev
            for h in head:
                layers += [nn.Linear(ph, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout)]
                ph = h
            layers.append(nn.Linear(ph, 1))
            self.heads.append(nn.Sequential(*layers))

    def forward(self, x):
        h = self.trunk(x)
        outs = [head(h) for head in self.heads]
        return torch.cat(outs, dim=1)

TARGETS = ["E", "G", "sigma", "epsilon", "sigma_uts"]
# Какие таргеты лог-трансформировать (тяжёлые хвосты)
# epsilon имеет ограниченный диапазон 0-50%, log там вредит. Только напряжения.
LOG_TARGETS = ["sigma", "sigma_uts"]

CFG = {
    "trunk":    [512, 256],
    "head":     [128, 64],
    "dropout":  0.30,
    "lr":       0.0008,
    "weight_decay": 0.0001,
    "epochs":   3000,
    "patience": 300,
    "batch_size": 64,
    "aug_factor": 6,
    "aug_noise":  0.02,
    "val_split":  0.15,
    "n_models":   5,    # ensemble size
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
    return {k: v / t * 100 for k, v in comp.items()} if t > 0 else {}


def composition_of(record):
    if "composition" in record and record["composition"]:
        return record["composition"]
    n = record["name"]
    if n.startswith("Au_NPG") or n.endswith("_NPG") or n == "Au_bulk":
        return {"Au": 100.0}
    if n.startswith("Au95Ag5"): return {"Au": 95.0, "Ag": 5.0}
    if n.startswith("Au90Cu10"): return {"Au": 90.0, "Cu": 10.0}
    return parse_comp(n)


# ── Загрузка данных ───────────────────────────────────────────────────────────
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
N, D = X.shape
print(f"\nReal data: N={N}, D={D}")

# ── Удалим выбросы по IQR (физически невероятные значения) ───────────────────
def iqr_mask(arr, k=3.0):
    """True для значений в пределах ±k×IQR (умеренные хвосты ОК, экстремум — нет)."""
    q1, q3 = np.percentile(arr, [1, 99])
    return (arr >= q1 * 0.1) & (arr <= q3 * 5.0)

# Очень мягкая фильтрация: только совсем абсурдные значения
mask = np.ones(N, dtype=bool)
for i, t in enumerate(TARGETS):
    col = y_raw[:, i]
    # E > 600 GPa или sigma > 10000 MPa почти наверняка ошибка
    if t == "E":
        mask &= (col >= 0.01) & (col <= 600)
    elif t == "G":
        mask &= (col >= 0.01) & (col <= 250)
    elif t == "sigma":
        mask &= (col >= 0.1) & (col <= 5000)
    elif t == "sigma_uts":
        mask &= (col >= 0.1) & (col <= 6000)
    elif t == "epsilon":
        mask &= (col >= 0) & (col <= 80)

print(f"After outlier filter: {mask.sum()} / {N}  (removed {N - mask.sum()})")
X, y_raw = X[mask], y_raw[mask]
N = len(X)

# ── Log-трансформация для перекошенных таргетов ──────────────────────────────
y = y_raw.copy()
log_idx = [TARGETS.index(t) for t in LOG_TARGETS]
for i in log_idx:
    y[:, i] = np.log1p(y[:, i])   # log(1+x)

# ── train/val split на сырых данных ───────────────────────────────────────────
idx_tr, idx_v = train_test_split(np.arange(N), test_size=CFG["val_split"], random_state=42)
print(f"Train: {len(idx_tr)}, Val: {len(idx_v)}")

# ── Аугментация только train ─────────────────────────────────────────────────
np.random.seed(42)
torch.manual_seed(42)

X_tr_raw = X[idx_tr]
y_tr_raw = y[idx_tr]
X_v_raw  = X[idx_v]
y_v_raw  = y[idx_v]

X_aug = [X_tr_raw]; y_aug = [y_tr_raw]
for _ in range(CFG["aug_factor"] - 1):
    nx = np.random.normal(0, CFG["aug_noise"], X_tr_raw.shape).astype(np.float32) * np.maximum(np.abs(X_tr_raw), 1.0)
    ny = np.random.normal(0, CFG["aug_noise"], y_tr_raw.shape).astype(np.float32) * np.abs(y_tr_raw)
    X_aug.append(X_tr_raw + nx)
    y_aug.append(y_tr_raw + ny)
X_tr = np.concatenate(X_aug, axis=0)
y_tr = np.concatenate(y_aug, axis=0)
print(f"After augmentation: train={len(X_tr)}, val={len(X_v_raw)}")

# ── Scaling ───────────────────────────────────────────────────────────────────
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

# ── Train ensemble ────────────────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}, training {CFG['n_models']} models...")

ensemble_states = []
loss_fn = nn.SmoothL1Loss()  # Huber loss — устойчив к выбросам

for seed in range(CFG["n_models"]):
    torch.manual_seed(seed * 100 + 42)
    np.random.seed(seed * 100 + 42)
    model = AlloyNetV2(D, len(TARGETS), trunk=CFG["trunk"], head=CFG["head"], dropout=CFG["dropout"]).to(device)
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

# ── Compute ensemble R² on val ────────────────────────────────────────────────
def ensemble_predict(X_input):
    """Returns mean prediction in ORIGINAL space."""
    Xs = x_scaler.transform(X_input).astype(np.float32)
    preds_scaled = []
    for state in ensemble_states:
        m = AlloyNetV2(D, len(TARGETS), trunk=CFG["trunk"], head=CFG["head"], dropout=CFG["dropout"])
        m.load_state_dict(state); m.eval()
        with torch.no_grad():
            preds_scaled.append(m(torch.from_numpy(Xs)).numpy())
    avg_scaled = np.mean(preds_scaled, axis=0)
    avg = y_scaler.inverse_transform(avg_scaled)
    # Reverse log-transform
    for i in log_idx:
        avg[:, i] = np.expm1(avg[:, i])
    return avg

print("\n=== Final R² (val held-out) ===")
y_v_orig = y_raw[idx_v]
pred_v = ensemble_predict(X_v_raw)
r2s = {}
for i, t in enumerate(TARGETS):
    r2 = r2_score(y_v_orig[:, i], pred_v[:, i])
    mae = mean_absolute_error(y_v_orig[:, i], pred_v[:, i])
    r2s[t] = r2
    print(f"  {t:12s} R²={r2:.4f}  MAE={mae:.2f}")
avg = sum(r2s.values()) / len(r2s)
print(f"\n  AVERAGE R² = {avg:.4f}")

# ── Save best single model (smallest val_loss in ensemble = first usually) ───
# Save all models for ensemble inference
torch.save({
    "states":   ensemble_states,
    "in_dim":   D,
    "n_targets": len(TARGETS),
    "trunk":    CFG["trunk"],
    "head":     CFG["head"],
    "dropout":  CFG["dropout"],
    "log_targets": LOG_TARGETS,
}, os.path.join(MODELS, "nn_model_v2.pt"))

joblib.dump(x_scaler, os.path.join(MODELS, "nn_scaler_v2.pkl"))
joblib.dump(y_scaler, os.path.join(MODELS, "nn_target_scaler_v2.pkl"))

total_params = sum(p.numel() for p in AlloyNetV2(D, len(TARGETS), trunk=CFG["trunk"], head=CFG["head"], dropout=CFG["dropout"]).parameters())

nn_info = {
    "model_type": "PyTorch MLP ensemble (Magpie + structural features + log targets)",
    "architecture": f"{D} → trunk{CFG['trunk']} → 5×heads{CFG['head']}",
    "total_params": total_params,
    "ensemble_size": CFG["n_models"],
    "n_train": int(mask.sum()),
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

print(f"\nSaved ensemble ({CFG['n_models']} models × {total_params:,} params each)")
