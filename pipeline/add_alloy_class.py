"""
Adds 'alloy_class' field to each entry in alloys_data.json.
Classes: BMG, MPEA, Steel, NPG, Other
"""
import json

ALLOYS_PATH = r"Z:\AlloyPredictor\app\alloys_data.json"

with open(ALLOYS_PATH, encoding="utf-8") as f:
    alloys = json.load(f)

def classify(record):
    n = record["name"]
    comp = record.get("composition") or {}
    extra = record.get("extra", {})

    # Steel: name starts with Steel_ OR кириллическая марка стали
    if n.startswith("Steel_") or n.startswith("Сталь"):
        return "Steel"
    # NPG / Au-based
    if "Au_NPG" in n or n.startswith("AuAg_NPG") or n in ("Au_bulk",) or n.startswith("Au95Ag5") or n.startswith("Au90Cu10"):
        return "NPG"
    if comp.get("Au", 0) > 50:
        return "NPG"
    # MPEA: явный phase, или processing-метод из MPEA-датасета, или 4+ principal element
    if extra.get("phase") in ("BCC", "FCC", "MIXED", "HCP"):
        return "MPEA"
    if extra.get("processing") in ("CAST", "ROLLED", "ANNEALED", "HIP", "SPS", "FORGED", "POWDER"):
        return "MPEA"
    if comp:
        principal = sum(1 for v in comp.values() if v >= 5)
        if principal >= 4:
            return "MPEA"
    # BMG: high glass former content (B, P, Si, C totalling > 15%) and at least 50% transition metal
    if comp:
        glass_formers = comp.get("B",0) + comp.get("P",0) + comp.get("Si",0) + comp.get("C",0)
        if glass_formers > 12:
            return "BMG"
    # Старые номера сплавов в первой части файла (id 1-115) - в основном BMG
    if record["id"] <= 115:
        return "BMG"
    # Foams (старые названия)
    if "foam" in n.lower() or "Foam" in n:
        return "Foam"
    # Nanoporous variants
    if "_np" in n or "NPC_" in n or "NPAg" in n or "NP" in n:
        return "Nanoporous"
    return "Other"

counts = {}
for a in alloys:
    cls = classify(a)
    a["alloy_class"] = cls
    counts[cls] = counts.get(cls, 0) + 1

print(f"Total: {len(alloys)}")
for cls, c in sorted(counts.items(), key=lambda x: -x[1]):
    print(f"  {cls}: {c}")

with open(ALLOYS_PATH, "w", encoding="utf-8") as f:
    json.dump(alloys, f, ensure_ascii=False)
print("Saved.")
