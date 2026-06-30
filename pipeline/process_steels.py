"""
Process ElenaNKn/mechanical-properties low-alloy steels dataset.

Columns: composition in mass% (C, Si, Mn, P, S, Ni, Cr, Mo, Cu, V, Al, N, Nb+Ta)
         remainder is Fe
         Temperature (°C)
         0.2% Proof Stress (MPa)  → sigma_yield
         Tensile Strength (MPa)   → sigma_uts
         Elongation (%)           → epsilon

Filter to room temperature (T ≤ 30°C). E is not provided — use typical steel value
adjusted by alloying content (≈ 200-210 GPa, depends weakly on composition).
"""
import csv
import json
import sys
import os

sys.path.insert(0, r"Z:\AlloyPredictor\app")
from element_properties import is_known

STEELS_PATH = r"Z:\AlloyPredictor\data\steels.csv"
ALLOYS_PATH = r"Z:\AlloyPredictor\app\alloys_data.json"
NU = 0.29  # коэф. Пуассона для стали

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

# ── Load existing ─────────────────────────────────────────────────────────────
with open(ALLOYS_PATH, encoding="utf-8") as fp:
    alloys = json.load(fp)
max_id = max(a["id"] for a in alloys)
existing = {a["name"] for a in alloys}
print(f"Existing: {len(alloys)}, max id={max_id}")

# ── Process ───────────────────────────────────────────────────────────────────
new_entries = []
stats = {"total": 0, "filtered_temp": 0, "no_props": 0, "added": 0}

with open(STEELS_PATH, encoding="utf-8") as fp:
    reader = csv.DictReader(fp)
    for row in reader:
        stats["total"] += 1
        # Temperature filter — only room temperature (sub-30°C)
        T = f(row.get(" Temperature (\xb0C)", "") or row.get(" Temperature (°C)", ""))
        if T is None or T > 30:
            stats["filtered_temp"] += 1
            continue

        # Properties
        ys  = f(row.get(" 0.2% Proof Stress (MPa)"))
        uts = f(row.get(" Tensile Strength (MPa)"))
        eps = f(row.get(" Elongation (%)"))
        if ys is None or uts is None:
            stats["no_props"] += 1
            continue

        # Composition (mass% — close to atomic% for low-alloy steels with small additions)
        comp = {}
        total_alloying = 0.0
        for csv_col, elem in ELEMENT_COLS.items():
            v = f(row.get(csv_col))
            if v and v > 0 and is_known(elem):
                comp[elem] = v
                total_alloying += v
        # Iron is the balance
        Fe_pct = max(0, 100 - total_alloying)
        comp["Fe"] = Fe_pct

        # Sanity check
        s = sum(comp.values())
        if abs(s - 100) > 5:
            comp = {k: v/s*100 for k, v in comp.items()}

        # E — для низколегированных сталей с малыми добавками E ≈ 200-210 ГПа
        # Базовое значение Fe, корректировка по легированию
        E_base = 200.0
        # Ni увеличивает E немного, P/S уменьшают; Cr небольшое влияние
        E = E_base + comp.get("Ni", 0) * 0.5 + comp.get("Cr", 0) * 0.3 - comp.get("P", 0) * 5
        E = max(150, min(220, E))
        G = E / (2 * (1 + NU))

        alloy_code = row.get("﻿Alloy code", "").strip() or row.get("Alloy code", "").strip()
        name = f"Steel_{alloy_code}" if alloy_code else f"Steel_{stats['added']+1}"
        idx = 1
        new_name = name
        while new_name in existing:
            idx += 1
            new_name = f"{name}_v{idx}"

        max_id += 1
        eps_val = eps if eps else 8.0
        entry = {
            "id": max_id,
            "name": new_name,
            "E": round(E, 2),
            "G": round(G, 2),
            "sigma": round(ys, 1),
            "epsilon": round(eps_val, 2),
            "sigma_uts": round(uts, 1),
            "porosity": 0.0,
            "porosity_label": "0"
        }
        new_entries.append(entry)
        existing.add(new_name)
        stats["added"] += 1

print(f"\nStats: {stats}")
print(f"Added {len(new_entries)} steels")
print("Examples:")
for e in new_entries[:3]:
    print(f"  {e}")

alloys.extend(new_entries)
with open(ALLOYS_PATH, "w", encoding="utf-8") as fp:
    json.dump(alloys, fp, ensure_ascii=False)
print(f"\nTotal: {len(alloys)}")
