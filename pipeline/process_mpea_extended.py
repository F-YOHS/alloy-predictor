"""
Re-processes MPEA dataset with EXTENDED features:
- Composition (as before)
- Microstructure (categorical: BCC, FCC, HCP, multi-phase, etc.)
- Processing method (CAST, ROLLED, ANNEALED, etc.)
- BCC/FCC/other class

Patches existing alloys_data.json adding 'extra' field per record.
"""
import csv, json, sys, re
sys.path.insert(0, r"Z:\AlloyPredictor\app")
from element_properties import is_known

MPEA_PATH    = r"Z:\AlloyPredictor\data\mpea_dataset.csv"
ALLOYS_PATH  = r"Z:\AlloyPredictor\app\alloys_data.json"

with open(ALLOYS_PATH, encoding="utf-8") as fp:
    alloys = json.load(fp)
by_name = {a["name"]: a for a in alloys}

def f(v):
    v = v.strip() if v else ""
    if not v: return None
    try: return float(v)
    except: return None

def parse_mpea_formula(formula):
    parts = {}
    for m in re.finditer(r"([A-Z][a-z]?)\s*(\d+\.?\d*)?", formula):
        el = m.group(1)
        if not is_known(el): continue
        amt = float(m.group(2)) if m.group(2) else 1.0
        parts[el] = parts.get(el, 0) + amt
    t = sum(parts.values())
    return {k: v/t*100 for k, v in parts.items()} if t > 0 else {}

# Read all MPEA rows, build extra-features index
patched = 0
seen = set()

# Categorical normalization
def norm_phase(s):
    s = (s or "").upper().strip()
    if "BCC" in s and "FCC" in s: return "MIXED"
    if "BCC" in s: return "BCC"
    if "FCC" in s: return "FCC"
    if "HCP" in s: return "HCP"
    if "OTHER" in s: return "OTHER"
    return "UNKNOWN"

def norm_proc(s):
    s = (s or "").upper().strip()
    if "CAST" in s: return "CAST"
    if "ROLL" in s: return "ROLLED"
    if "ANNEAL" in s: return "ANNEALED"
    if "HIP" in s: return "HIP"
    if "SPS" in s: return "SPS"
    if "FORG" in s: return "FORGED"
    if "POWDER" in s: return "POWDER"
    return "OTHER"

with open(MPEA_PATH, encoding="utf-8") as fp:
    reader = csv.DictReader(fp)
    for row in reader:
        formula = row["FORMULA"].strip()
        if not formula:
            continue
        proc_raw = row.get("PROPERTY: Processing method", "").strip()
        ms = row.get("PROPERTY: Microstructure", "").strip()
        bcc_fcc = row.get("PROPERTY: BCC/FCC/other", "").strip()
        # Grain size:
        gs = f(row.get("PROPERTY: grain size ($\\mu$m)"))
        hv = f(row.get("PROPERTY: HV"))

        comp = parse_mpea_formula(formula)
        if not comp:
            continue
        name_base = formula.replace(" ", "")
        proc = proc_raw
        name = f"{name_base}_{proc}" if proc else name_base
        idx = 1
        candidate = name
        while candidate in seen:
            idx += 1
            candidate = f"{name}_v{idx}"
        seen.add(candidate)

        if candidate in by_name:
            by_name[candidate]["extra"] = {
                "phase": norm_phase(bcc_fcc or ms),
                "processing": norm_proc(proc_raw),
                "grain_size_um": gs if gs else 0.0,
                "HV": hv if hv else 0.0,
            }
            patched += 1

print(f"Patched MPEA entries with extra features: {patched}")

# For steels: default values
steel_count = 0
for a in alloys:
    if a["name"].startswith("Steel_") and "extra" not in a:
        a["extra"] = {"phase": "BCC", "processing": "CAST", "grain_size_um": 0.0, "HV": 0.0}
        steel_count += 1
print(f"Patched steels with default extras: {steel_count}")

# For NPG/bulk Au/etc. - default
other_count = 0
for a in alloys:
    if "extra" not in a:
        a["extra"] = {"phase": "UNKNOWN", "processing": "OTHER", "grain_size_um": 0.0, "HV": 0.0}
        other_count += 1
print(f"Default extras for legacy entries: {other_count}")

with open(ALLOYS_PATH, "w", encoding="utf-8") as fp:
    json.dump(alloys, fp, ensure_ascii=False)
print(f"\nTotal alloys: {len(alloys)}")
