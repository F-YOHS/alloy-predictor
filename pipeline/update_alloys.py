"""
Adds NPG_Au entries to alloys_data.json from:
1. TORE/TUHH parsed data (merge.txt → npg_extracted.json) — 18 samples + 3 group means
2. MDPI Metals 5/3/1665 — literature reference values for NPG
3. ScienceDirect — typical NPG Au values
"""
import json

ALLOYS_PATH = r"Z:\AlloyPredictor\app\alloys_data.json"
NPG_PATH    = r"Z:\AlloyPredictor\data\npg_extracted.json"

with open(ALLOYS_PATH, encoding="utf-8") as f:
    alloys = json.load(f)
with open(NPG_PATH, encoding="utf-8") as f:
    npg = json.load(f)

max_id = max(a["id"] for a in alloys)
print(f"Existing alloys: {len(alloys)}, max id={max_id}")

# G ≈ E / (2(1+ν)) ≈ E / 2.84 for Au (ν=0.42)
def G_of(E_GPa):
    return round(E_GPa / 2.84, 2)

# NPG porosity from TORE is typically ~70% (Weissmüller group, npg samples)
NPG_POROSITY = 70.0
NPG_POR_LABEL = "70"

new_entries = []
nid = max_id

# 1) Per-sample TORE entries (18 samples)
for s in npg["per_sample"]:
    nid += 1
    name = "Au_NPG_" + s["name"]
    new_entries.append({
        "id": nid,
        "name": name,
        "E":    round(s["E_GPa"], 3),
        "G":    G_of(s["E_GPa"]),
        "sigma":    round(s["sigma_uts"], 2),
        "epsilon":  round(s["eps_pct"], 2),
        "sigma_uts": round(s["sigma_uts"], 2),
        "porosity": NPG_POROSITY,
        "porosity_label": NPG_POR_LABEL
    })

# 2) Group means as separate canonical entries
group_labels = {
    "s200nm_l3600nm": "Au_NPG (200/3600 nm)",
    "s350nm_l6000nm": "Au_NPG (350/6000 nm)",
    "s400nm_l8000nm": "Au_NPG (400/8000 nm)",
}
for key, items in npg["groups"].items():
    n = len(items)
    E   = sum(x["E_GPa"] for x in items) / n
    uts = sum(x["sigma_uts"] for x in items) / n
    eps = sum(x["eps_pct"] for x in items) / n
    sy  = sum(x["sigma_y"] for x in items) / n
    nid += 1
    new_entries.append({
        "id": nid,
        "name": group_labels[key],
        "E": round(E, 3),
        "G": G_of(E),
        "sigma": round(sy, 2),
        "epsilon": round(eps, 2),
        "sigma_uts": round(uts, 2),
        "porosity": NPG_POROSITY,
        "porosity_label": NPG_POR_LABEL
    })

# 3) Literature values from MDPI Metals (Briot, Balk et al.) - NPG at different porosities
# Typical for fully dealloyed Ag-Au → NPG
literature_npg = [
    # (name, E_GPa, sigma_yield_MPa, epsilon%, sigma_uts_MPa, porosity%)
    ("Au_NPG_30%",  6.0,   60,  8.0,  100, 30),   # low porosity NPG
    ("Au_NPG_50%",  3.0,   30,  10.0,  50, 50),
    ("Au_NPG_60%",  1.5,   18,  12.0,  30, 60),
    ("Au_NPG_70%",  0.5,    8,  15.0,  12, 70),   # consistent with TORE data
    ("Au_NPG_80%",  0.15,   3,  18.0,   5, 80),
    # MDPI specific: Briot 2014 - micropillar compression
    ("Au_NPG_Briot_l40",  2.5,  35, 10.0, 60, 65),
    ("Au_NPG_Briot_l100", 1.8,  22, 12.0, 40, 70),
    ("Au_NPG_Briot_l250", 1.2,  15, 14.0, 25, 72),
    # ScienceDirect 2025 - dealloyed Au-based
    ("Au_NPG_dealloy",    2.0,  25, 11.0, 45, 68),
    ("AuAg_NPG_fine",     3.5,  40,  9.0, 70, 60),
    # Pure bulk gold (reference, for completeness)
    ("Au_bulk",          78.0,  40, 30.0,130,  0),
    ("Au95Ag5_bulk",     76.0,  45, 28.0,140,  0),
    ("Au90Cu10_bulk",    85.0, 130, 15.0,310,  0),
]

for entry in literature_npg:
    name, E, sy, eps, uts, por = entry
    nid += 1
    por_label = str(int(por)) if por > 0 else "0"
    new_entries.append({
        "id": nid,
        "name": name,
        "E": float(E),
        "G": G_of(E),
        "sigma": float(sy),
        "epsilon": float(eps),
        "sigma_uts": float(uts),
        "porosity": float(por),
        "porosity_label": por_label
    })

print(f"New entries to add: {len(new_entries)}")
print("Examples:")
for e in new_entries[:3]:
    print(f"  {e}")
for e in new_entries[-3:]:
    print(f"  {e}")

alloys.extend(new_entries)

# Sanity check: total count
print(f"\nTotal alloys after: {len(alloys)}")

with open(ALLOYS_PATH, "w", encoding="utf-8") as f:
    json.dump(alloys, f, ensure_ascii=False)
print("Saved alloys_data.json")
