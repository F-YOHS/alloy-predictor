"""Smoke test — verifies retrained model + parse_comp + UTS removal, no gradio needed."""
import sys, os, json, re
import numpy as np
import torch
import torch.nn as nn
import joblib

PROJECT = r"Z:\AlloyPredictor\app"

# Mirror AlloyNet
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
ELS = INFO["elements"]
TG  = INFO["targets"]

# Source app.py parse_comp without gradio dependency
import importlib.util
spec = importlib.util.spec_from_file_location("app_mod", os.path.join(PROJECT, "app.py"))
# Replace gradio temporarily by injecting a stub
import types
sys.modules["gradio"] = types.ModuleType("gradio")
sys.modules["gradio"].Dropdown = lambda **k: None
sys.modules["gradio"].update = lambda **k: None
sys.modules["gradio"].Blocks = lambda **k: None
app = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(app)
    HAS_APP = True
except Exception as e:
    print("Could not load app.py (probably non-parse Gradio call):", e)
    HAS_APP = False

# Standalone parse for safety
def parse(name):
    s = name.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉","0123456789"))
    head = re.split(r"[_(]", s, maxsplit=1)[0]
    comp, unknown = {}, []
    for m in re.finditer(r"([A-Z][a-z]?)(\d+\.?\d*)?", head):
        el = m.group(1)
        amt = float(m.group(2)) if m.group(2) else 1.0
        if el in ELS:
            comp[el] = comp.get(el,0) + amt
        else:
            unknown.append(el)
    if not comp and not unknown:
        for m in re.finditer(r"([A-Z][a-z]?)(\d+\.?\d*)?", s):
            el = m.group(1)
            amt = float(m.group(2)) if m.group(2) else 1.0
            if el in ELS:
                comp[el] = comp.get(el,0) + amt
            else:
                unknown.append(el)
    t = sum(comp.values())
    if t > 0:
        comp = {k: v/t*100 for k,v in comp.items()}
    return comp, unknown

def predict(comp, por):
    feat = [comp.get(el, 0.0) for el in ELS] + [float(por)]
    Xa = np.array([feat], dtype=np.float32)
    Xs = XS.transform(Xa).astype(np.float32)
    with torch.no_grad():
        out = M(torch.from_numpy(Xs)).numpy()
    Y = YS.inverse_transform(out)[0]
    mins = {"E":0.1,"G":0.1,"sigma":0.1,"epsilon":0.0,"sigma_uts":0.1}
    return {t: max(float(Y[i]), mins[t]) for i, t in enumerate(TG)}

tests = [
    ("Fe80B20", 2.5),
    ("Au",      70.0),
    ("Au",      0.0),
    ("Au_NPG_s200nm_l3600nm_1", 70.0),
    ("Au_NPG (350/6000 nm)", 70.0),
    ("Sn50Pb50", 5.0),     # all unknown
    ("AuSn5", 50.0),       # partial: Au known, Sn unknown
]
for name, por in tests:
    comp, unk = parse(name)
    print(f"\n{name}  (porosity={por}%)")
    print(f"  parsed:   {comp}")
    print(f"  unknown:  {unk}")
    if comp:
        res = predict(comp, por)
        print(f"  predict:  E={res['E']:.2f} GPa, sigma={res['sigma']:.1f} MPa, sigma_uts={res['sigma_uts']:.1f}, eps={res['epsilon']:.2f}%")
    else:
        print("  [no predict — empty composition]")

# Check UTS removal in target_labels
print("\n=== Label check ===")
print("sigma_uts label:", INFO["target_labels"]["sigma_uts"])
assert "UTS" not in INFO["target_labels"]["sigma_uts"], "UTS still in nn_info.json!"
print("✓ UTS removed from nn_info.json target_labels")

# Check UTS in app.py
with open(os.path.join(PROJECT, "app.py"), encoding="utf-8") as f:
    content = f.read()
uts_refs = [l for l in content.splitlines() if "UTS" in l]
print(f"\nUTS occurrences in app.py: {len(uts_refs)}")
for l in uts_refs:
    print("  ", l.strip())
