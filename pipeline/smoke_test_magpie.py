"""Smoke test for Magpie-based model."""
import sys, os, json, re
import numpy as np
import torch
import torch.nn as nn
import joblib

PROJECT = r"Z:\AlloyPredictor\app"
sys.path.insert(0, PROJECT)
from element_properties import featurize, is_known, known_elements, N_FEATURES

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
TG  = INFO["targets"]

def parse(name):
    s = name.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    head = re.split(r"[_(]", s, maxsplit=1)[0]
    comp, unknown = {}, []
    for m in re.finditer(r"([A-Z][a-z]?)(\d+\.?\d*)?", head):
        el = m.group(1)
        amt = float(m.group(2)) if m.group(2) else 1.0
        if is_known(el):
            comp[el] = comp.get(el,0) + amt
        else:
            unknown.append(el)
    t = sum(comp.values())
    if t > 0:
        comp = {k: v/t*100 for k,v in comp.items()}
    return comp, unknown

def predict(comp, por):
    feat = featurize(comp) + [float(por)]
    Xa = np.array([feat], dtype=np.float32)
    Xs = XS.transform(Xa).astype(np.float32)
    with torch.no_grad():
        out = M(torch.from_numpy(Xs)).numpy()
    Y = YS.inverse_transform(out)[0]
    mins = {"E":0.1,"G":0.1,"sigma":0.1,"epsilon":0.0,"sigma_uts":0.1}
    return {t: max(float(Y[i]), mins[t]) for i, t in enumerate(TG)}

print(f"Model loaded — supports {INFO['n_elements_supported']} elements, {INFO['n_magpie_features']} Magpie features")
print(f"Best val loss: {INFO['best_val_loss']:.4f}")
print()

tests = [
    ("Fe80B20", 2.5,   "BMG iron-boron"),
    ("Au",      70.0,  "Nanoporous gold"),
    ("Au",       0.0,  "Bulk gold (E_pure=78 GPa)"),
    ("Au95Ag5",  0.0,  "Au-Ag alloy bulk"),
    ("Cu",       0.0,  "Bulk copper (E_pure=130 GPa)"),
    ("Fe70Ni30", 0.0,  "Permalloy"),
    # Now elements NOT in original 31 — only Magpie can handle these:
    ("Sn50Pb50", 5.0,  "Tin-lead solder (NEW — was unknown before!)"),
    ("Sn50Bi50", 5.0,  "Tin-bismuth solder"),
    ("Pb",       0.0,  "Bulk lead"),
    ("In",       0.0,  "Bulk indium"),
    # Edge cases
    ("AuSn5",   50.0,  "Au with small Sn"),
    ("XyZ",      0.0,  "Garbage"),
]
for name, por, desc in tests:
    comp, unk = parse(name)
    if comp:
        res = predict(comp, por)
        print(f"  {name:14s} (por={por:5.1f}%) — {desc}")
        print(f"    -> {comp}")
        print(f"    -> E={res['E']:6.2f} GPa  σ={res['sigma']:6.1f} MPa  σв={res['sigma_uts']:6.1f} MPa  ε={res['epsilon']:5.2f}%")
    else:
        print(f"  {name:14s} — empty composition (unknown: {unk})")
    print()
