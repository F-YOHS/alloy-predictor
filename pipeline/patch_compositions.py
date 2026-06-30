"""
Adds 'composition' field to entries in alloys_data.json that need it.
Re-parses steel CSV to get composition for Steel_* records.
Also adds composition for MPEA records (so we don't depend on name parsing).
"""
import csv
import json
import re
import sys

sys.path.insert(0, r"Z:\AlloyPredictor\app")
from element_properties import is_known

ALLOYS_PATH = r"Z:\AlloyPredictor\app\alloys_data.json"
STEELS_PATH = r"Z:\AlloyPredictor\data\steels.csv"
MPEA_PATH   = r"Z:\AlloyPredictor\data\mpea_dataset.csv"

with open(ALLOYS_PATH, encoding="utf-8") as fp:
    alloys = json.load(fp)
print(f"Total alloys: {len(alloys)}")

# Index by name
by_name = {a["name"]: a for a in alloys}

# ── Steels: read CSV, compute composition, attach to Steel_<code> entries ─────
ELEMENT_COLS = {
    " C": "C", " Si": "Si", " Mn": "Mn", " P": "P", " S": "S",
    " Ni": "Ni", " Cr": "Cr", " Mo": "Mo", " Cu": "Cu", "V": "V",
    " Al": "Al", " N": "N", "Nb + Ta": "Nb"
}

def f(v):
    v = v.strip() if v else ""
    if not v: return None
    try:
        return float(v)
    except ValueError:
        return None

patched_steels = 0
seen_codes = set()
with open(STEELS_PATH, encoding="utf-8") as fp:
    reader = csv.DictReader(fp)
    for row in reader:
        T = f(row.get(" Temperature (\xb0C)", "") or row.get(" Temperature (°C)", ""))
        if T is None or T > 30:
            continue
        ys  = f(row.get(" 0.2% Proof Stress (MPa)"))
        uts = f(row.get(" Tensile Strength (MPa)"))
        if ys is None or uts is None:
            continue

        comp = {}
        total_alloying = 0.0
        for csv_col, elem in ELEMENT_COLS.items():
            v = f(row.get(csv_col))
            if v and v > 0 and is_known(elem):
                comp[elem] = v
                total_alloying += v
        Fe_pct = max(0, 100 - total_alloying)
        comp["Fe"] = Fe_pct
        s = sum(comp.values())
        if abs(s - 100) > 5:
            comp = {k: v/s*100 for k, v in comp.items()}
        # Filter very small fractions
        comp = {k: round(v, 3) for k, v in comp.items() if v > 0.001}

        alloy_code = row.get("﻿Alloy code", "").strip() or row.get("Alloy code", "").strip()
        if not alloy_code:
            continue
        name = f"Steel_{alloy_code}"
        # Handle duplicates the same way as before
        idx = 1
        candidate = name
        while candidate in seen_codes:
            idx += 1
            candidate = f"{name}_v{idx}"
        seen_codes.add(candidate)

        if candidate in by_name:
            by_name[candidate]["composition"] = comp
            patched_steels += 1

print(f"Patched steels with composition: {patched_steels}")

# ── MPEA: parse formula → composition, attach ────────────────────────────────
def parse_mpea_formula(formula):
    parts = {}
    for m in re.finditer(r"([A-Z][a-z]?)\s*(\d+\.?\d*)?", formula):
        el = m.group(1)
        if not is_known(el):
            continue
        amt = float(m.group(2)) if m.group(2) else 1.0
        parts[el] = parts.get(el, 0) + amt
    total = sum(parts.values())
    if total > 0:
        parts = {k: round(v / total * 100, 3) for k, v in parts.items()}
    return parts

patched_mpea = 0
seen_mpea = set()
with open(MPEA_PATH, encoding="utf-8") as fp:
    reader = csv.DictReader(fp)
    for row in reader:
        formula = row["FORMULA"].strip()
        if not formula:
            continue
        comp = parse_mpea_formula(formula)
        if not comp:
            continue
        proc = row.get("PROPERTY: Processing method", "").strip()
        name_base = formula.replace(" ", "")
        name = f"{name_base}_{proc}" if proc else name_base
        idx = 1
        candidate = name
        while candidate in seen_mpea:
            idx += 1
            candidate = f"{name}_v{idx}"
        seen_mpea.add(candidate)
        if candidate in by_name:
            by_name[candidate]["composition"] = comp
            patched_mpea += 1

print(f"Patched MPEAs with composition: {patched_mpea}")

# ── Also patch old descriptive entries (NPG_Au, СТЕМЕТ, кириллица) ───────────
# Сделаем для Au_NPG_*, СТЕМЕТов и нескольких других опор
extra_compositions = {
    # NPG samples — pure Au
    "Au_NPG (200/3600 nm)": {"Au": 100.0},
    "Au_NPG (350/6000 nm)": {"Au": 100.0},
    "Au_NPG (400/8000 nm)": {"Au": 100.0},
    "Au_NPG_30%":  {"Au": 100.0},
    "Au_NPG_50%":  {"Au": 100.0},
    "Au_NPG_60%":  {"Au": 100.0},
    "Au_NPG_70%":  {"Au": 100.0},
    "Au_NPG_80%":  {"Au": 100.0},
    "Au_NPG_dealloy":     {"Au": 100.0},
    "Au_NPG_Briot_l40":   {"Au": 100.0},
    "Au_NPG_Briot_l100":  {"Au": 100.0},
    "Au_NPG_Briot_l250":  {"Au": 100.0},
    "AuAg_NPG_fine":      {"Au": 60.0, "Ag": 40.0},
    "Au_bulk":            {"Au": 100.0},
    "Au95Ag5_bulk":       {"Au": 95.0, "Ag": 5.0},
    "Au90Cu10_bulk":      {"Au": 90.0, "Cu": 10.0},
}
# Add Au_NPG_s*** templated names
for name, alloy in by_name.items():
    if name.startswith("Au_NPG_s") and "_l" in name:
        extra_compositions[name] = {"Au": 100.0}
    elif name in ("СТЕМЕТ1101", "СТЕМЕТ 1101 (Cu-основа)"):
        extra_compositions[name] = {"Cu": 80, "Ni": 15, "Fe": 5}
    elif name in ("СТЕМЕТ1201", "СТЕМЕТ 1201 (Ti-основа)"):
        extra_compositions[name] = {"Ti": 50, "Cu": 50}
    elif name == "СТЕМЕТ1203" or "СТЕМЕТ 1203" in name:
        extra_compositions[name] = {"Ti": 50, "Cu": 50}

patched_extras = 0
for name, comp in extra_compositions.items():
    if name in by_name:
        by_name[name]["composition"] = comp
        patched_extras += 1

print(f"Patched extras (NPG/СТЕМЕТ/bulk Au): {patched_extras}")

# Stats
with_comp = sum(1 for a in alloys if "composition" in a)
without = len(alloys) - with_comp
print(f"\nAlloys with composition: {with_comp}")
print(f"Alloys without composition (will parse from name): {without}")

with open(ALLOYS_PATH, "w", encoding="utf-8") as fp:
    json.dump(alloys, fp, ensure_ascii=False)
print(f"\nSaved.")
