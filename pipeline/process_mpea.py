"""
Парсинг CitrineInformatics/MPEA_dataset и интеграция в alloys_data.json.

Колонки → наши свойства:
  YS (МПа)              → sigma (предел текучести)
  UTS (МПа)             → sigma_uts (если есть, иначе ≈ 1.15·YS)
  Elongation (%)        → epsilon (если есть, иначе ≈ оценка из плотности дефектов)
  Exp/Calc Young (ГПа)  → E
  G выводим из E / 2.6  (ν ≈ 0.3 для металлов: G = E/(2(1+ν)))
"""
import csv
import json
import re
import os
import sys

sys.path.insert(0, r"Z:\AlloyPredictor\app")
from element_properties import is_known

MPEA_PATH    = r"Z:\AlloyPredictor\data\mpea_dataset.csv"
ALLOYS_PATH  = r"Z:\AlloyPredictor\app\alloys_data.json"
OUTPUT_PATH  = r"Z:\AlloyPredictor\app\alloys_data.json"
NU = 0.30  # коэффициент Пуассона по умолчанию


def parse_mpea_formula(formula):
    """ 'Al0.25 Co1 Fe1 Ni1' → {'Al':6.25, 'Co':25, 'Fe':25, 'Ni':25} (нормализовано к 100%) """
    formula = formula.strip()
    parts = {}
    # Pattern: Element followed by optional float number
    for m in re.finditer(r"([A-Z][a-z]?)\s*(\d+\.?\d*)?", formula):
        el = m.group(1)
        if not is_known(el):
            continue
        amt = float(m.group(2)) if m.group(2) else 1.0
        parts[el] = parts.get(el, 0) + amt
    total = sum(parts.values())
    if total > 0:
        parts = {k: v / total * 100 for k, v in parts.items()}
    return parts


def f(v):
    """Безопасный float-парсер."""
    v = v.strip()
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        return None


# ── Загружаем существующую базу ───────────────────────────────────────────────
with open(ALLOYS_PATH, encoding="utf-8") as fp:
    alloys = json.load(fp)

existing_names = {a["name"] for a in alloys}
max_id = max(a["id"] for a in alloys)
print(f"Existing alloys: {len(alloys)}, max id={max_id}")

# ── Парсим MPEA ───────────────────────────────────────────────────────────────
new_entries = []
stats = {"total": 0, "no_formula": 0, "no_ys": 0, "no_e": 0, "added": 0, "skipped_dup": 0}

with open(MPEA_PATH, encoding="utf-8") as fp:
    reader = csv.DictReader(fp)
    for row in reader:
        stats["total"] += 1
        formula = row["FORMULA"].strip()
        if not formula:
            stats["no_formula"] += 1
            continue

        comp = parse_mpea_formula(formula)
        if not comp:
            stats["no_formula"] += 1
            continue

        ys  = f(row["PROPERTY: YS (MPa)"])
        uts = f(row["PROPERTY: UTS (MPa)"])
        elong = f(row["PROPERTY: Elongation (%)"])
        elong_pl = f(row["PROPERTY: Elongation plastic (%)"])
        E_exp = f(row["PROPERTY: Exp. Young modulus (GPa)"])
        E_calc = f(row["PROPERTY: Calculated Young modulus (GPa)"])
        HV  = f(row["PROPERTY: HV"])

        # Нужна YS как минимум
        if ys is None:
            stats["no_ys"] += 1
            continue

        # E — берём exp, иначе calc, иначе оценка из HV (E ≈ 0.45·HV[GPa] для металлов)
        E = E_exp if E_exp else (E_calc if E_calc else None)
        if E is None and HV:
            E = HV * 0.45     # очень грубая оценка
        if E is None or E < 1:
            stats["no_e"] += 1
            continue

        # σ_uts — берём как есть, иначе оцениваем как 1.15·YS (типичное для металлов)
        if uts is None:
            uts = ys * 1.15

        # epsilon — пластичность; берём elongation_plastic если есть, иначе elongation, иначе по умолчанию
        eps = elong_pl if elong_pl else (elong if elong else 1.0)

        # G = E / (2(1+ν))
        G = E / (2 * (1 + NU))

        # MPEA — плотные литые/выжженные сплавы, пористость почти всегда 0
        porosity = 0.0
        por_label = "0"

        # Имя — для уникальности комбинируем формулу + processing
        proc = row.get("PROPERTY: Processing method", "").strip()
        name_base = formula.replace(" ", "")
        name = f"{name_base}_{proc}" if proc else name_base
        # Если имя уже есть, добавляем суффикс
        idx = 1
        new_name = name
        while new_name in existing_names:
            idx += 1
            new_name = f"{name}_v{idx}"

        max_id += 1
        entry = {
            "id": max_id,
            "name": new_name,
            "E": round(float(E), 2),
            "G": round(float(G), 2),
            "sigma": round(float(ys), 1),
            "epsilon": round(float(eps), 2),
            "sigma_uts": round(float(uts), 1),
            "porosity": porosity,
            "porosity_label": por_label
        }
        new_entries.append(entry)
        existing_names.add(new_name)
        stats["added"] += 1

print(f"\nStats: {stats}")
print(f"\nAdded {len(new_entries)} new entries from MPEA")
print(f"Examples:")
for e in new_entries[:3]:
    print(f"  {e}")

# ── Сохраняем ─────────────────────────────────────────────────────────────────
alloys.extend(new_entries)
with open(OUTPUT_PATH, "w", encoding="utf-8") as fp:
    json.dump(alloys, fp, ensure_ascii=False)
print(f"\nTotal alloys now: {len(alloys)}")
