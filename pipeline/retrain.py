"""
Retrains the AlloyNet on the updated alloys_data.json (with new Au/NPG entries).
Saves new nn_model.pt, nn_scaler.pkl, nn_target_scaler.pkl, nn_info.json
"""
import json, re, sys, os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib

PROJECT = r"Z:\AlloyPredictor\app"
MODELS  = os.path.join(PROJECT, "models")

# ── Same architecture ─────────────────────────────────────────────────────────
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

# ── Hyperparameters (same as previous) ───────────────────────────────────────
CFG = {
    "hidden_dims": [256, 128, 64],
    "dropout": 0.25,
    "lr": 0.001,
    "weight_decay": 0.0001,
    "epochs": 1000,
    "patience": 60,
    "batch_size": 32,
    "aug_factor": 8,
    "aug_noise": 0.02,
    "val_split": 0.15,
    "seed": 42
}

ELEMENTS = ["Fe","Co","Ni","Pd","Cu","Au","Pt","Ag","B","P","C","Si","S","Cr","Mo","W","V","Nb","Ta","Ti","Zr","Hf","Al","Ge","Mn","Zn","Mg","Ca","La","Ir","Re"]
TARGETS = ["E","G","sigma","epsilon","sigma_uts"]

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
    name_key = re.sub(r'\s+', '', name)
    for key, comp_dict in CYRILLIC_MAP.items():
        if re.sub(r'\s+', '', key).lower() == name_key.lower():
            total = sum(comp_dict.values())
            return {k: v / total * 100 for k, v in comp_dict.items()}
    # Standard parsing
    s = norm_sub(str(name))
    # Strip parenthetical / suffix tags like "_NPG_s200nm_l3600nm_1", "(Cu-основа)" etc
    # Only treat the leading element-formula part
    comp = {}
    # Match Au, AuAg patterns BEFORE any underscore or parenthesis
    # First try: parse leading sequence of [Element Number?] tokens
    head = re.split(r"[_(]", s, maxsplit=1)[0]
    for m in re.finditer(r"([A-Z][a-z]?)(\d+\.?\d*)?", head):
        el = m.group(1)
        if el not in ELEMENTS: continue
        comp[el] = float(m.group(2)) if m.group(2) else 1.0
    # If nothing matched in head, try the whole string
    if not comp:
        for m in re.finditer(r"([A-Z][a-z]?)(\d+\.?\d*)?", s):
            el = m.group(1)
            if el not in ELEMENTS: continue
            comp[el] = float(m.group(2)) if m.group(2) else 1.0
    total = sum(comp.values())
    if total > 0:
        comp = {k: v / total * 100 for k, v in comp.items()}
    return comp


def build_features(record):
    name = record["name"]
    # Special-case Au_NPG names → pure Au composition
    if name.startswith("Au_NPG") or name.endswith("_NPG"):
        comp = {"Au": 100.0}
    elif name.startswith("Au_bulk") or name.startswith("Au95") or name.startswith("Au90"):
        comp = parse_comp(name.split("_")[0])
    else:
        comp = parse_comp(name)
    if not comp:
        return None
    feat = [comp.get(el, 0.0) for el in ELEMENTS] + [float(record["porosity"])]
    return feat


# ── Load data ─────────────────────────────────────────────────────────────────
with open(os.path.join(PROJECT, "alloys_data.json"), encoding="utf-8") as f:
    alloys = json.load(f)

X, y, names = [], [], []
skipped = 0
for r in alloys:
    feat = build_features(r)
    if feat is None:
        skipped += 1
        print(f"  SKIP: {r['name']}")
        continue
    X.append(feat)
    y.append([float(r[t]) for t in TARGETS])
    names.append(r["name"])

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32)
print(f"\nTraining samples: {len(X)} (skipped {skipped})")
print(f"Input dim: {X.shape[1]}, output dim: {y.shape[1]}")

# Au count
au_count = sum(1 for n in names if "Au" in n)
print(f"Au-containing samples: {au_count}")

# ── Augment (Gaussian noise) ──────────────────────────────────────────────────
np.random.seed(CFG["seed"])
torch.manual_seed(CFG["seed"])
X_aug = [X]; y_aug = [y]
for _ in range(CFG["aug_factor"] - 1):
    noise_X = np.random.normal(0, CFG["aug_noise"], X.shape).astype(np.float32) * np.maximum(np.abs(X), 1.0)
    noise_y = np.random.normal(0, CFG["aug_noise"], y.shape).astype(np.float32) * np.abs(y)
    X_aug.append((X + noise_X).clip(min=0))
    y_aug.append((y + noise_y).clip(min=0))
Xa = np.concatenate(X_aug, axis=0)
ya = np.concatenate(y_aug, axis=0)
print(f"After augmentation: {len(Xa)} samples")

# ── Scale ──────────────────────────────────────────────────────────────────────
x_scaler = StandardScaler().fit(Xa)
y_scaler = StandardScaler().fit(ya)
Xs = x_scaler.transform(Xa).astype(np.float32)
ys = y_scaler.transform(ya).astype(np.float32)

# ── Split ──────────────────────────────────────────────────────────────────────
Xtr, Xv, ytr, yv = train_test_split(Xs, ys, test_size=CFG["val_split"], random_state=CFG["seed"])
print(f"Train: {len(Xtr)}  Val: {len(Xv)}")

train_loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                          batch_size=CFG["batch_size"], shuffle=True)
val_loader   = DataLoader(TensorDataset(torch.from_numpy(Xv),  torch.from_numpy(yv)),
                          batch_size=CFG["batch_size"])

# ── Train ──────────────────────────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
model = AlloyNet(Xs.shape[1], ys.shape[1], CFG["hidden_dims"], CFG["dropout"]).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["epochs"])
loss_fn = nn.MSELoss()

best_val = float("inf")
best_state = None
patience = 0
for epoch in range(CFG["epochs"]):
    model.train()
    tloss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        out = model(xb)
        loss = loss_fn(out, yb)
        loss.backward()
        opt.step()
        tloss += loss.item() * len(xb)
    tloss /= len(train_loader.dataset)

    model.eval()
    vloss = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            vloss += loss_fn(out, yb).item() * len(xb)
    vloss /= len(val_loader.dataset)
    sched.step()

    if vloss < best_val:
        best_val = vloss
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        patience = 0
    else:
        patience += 1
        if patience >= CFG["patience"]:
            print(f"Early stop at epoch {epoch+1}")
            break
    if (epoch + 1) % 50 == 0:
        print(f"  epoch {epoch+1:4d}  train={tloss:.4f}  val={vloss:.4f}  best={best_val:.4f}")

print(f"\nBest val loss: {best_val:.6f}")

# ── Save ───────────────────────────────────────────────────────────────────────
model.load_state_dict(best_state)
model.eval().cpu()

total_params = sum(p.numel() for p in model.parameters())

torch.save({
    "model_state": model.state_dict(),
    "config": {
        "in_dim": Xs.shape[1],
        "out_dim": ys.shape[1],
        "hidden_dims": CFG["hidden_dims"],
        "dropout": CFG["dropout"]
    }
}, os.path.join(MODELS, "nn_model.pt"))

joblib.dump(x_scaler, os.path.join(MODELS, "nn_scaler.pkl"))
joblib.dump(y_scaler, os.path.join(MODELS, "nn_target_scaler.pkl"))

nn_info = {
    "model_type": "PyTorch MLP",
    "architecture": f"{Xs.shape[1]} → {CFG['hidden_dims']} → {ys.shape[1]}".replace("[","[").replace("]","]"),
    "total_params": total_params,
    "n_train": len(X),
    "n_augmented": len(Xa),
    "elements": ELEMENTS,
    "feature_names": ELEMENTS + ["porosity"],
    "targets": TARGETS,
    "target_labels": {
        "E":         "Модуль Юнга E (ГПа)",
        "G":         "Коэф. сдвиговой жёсткости G (ГПа)",
        "sigma":     "Предел прочности σ (МПа)",
        "epsilon":   "Пластичность ε (%)",
        "sigma_uts": "Прочность на разрыв σв (МПа)"
    },
    "best_val_loss": float(best_val),
    "config": CFG
}
with open(os.path.join(MODELS, "nn_info.json"), "w", encoding="utf-8") as f:
    json.dump(nn_info, f, ensure_ascii=False, indent=2)

print(f"\nSaved: nn_model.pt ({total_params:,} params), nn_scaler.pkl, nn_target_scaler.pkl, nn_info.json")
