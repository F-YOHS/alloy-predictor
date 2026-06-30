"""
app.py  –  Предиктор механических свойств сплавов
PyTorch neural network · Hugging Face Spaces · Gradio 6.x
"""

import json, re, os
import numpy as np
import joblib
import gradio as gr

import torch
import torch.nn as nn
import xgboost as xgb
from catboost import CatBoostRegressor

from element_properties import featurize, is_known, known_elements, N_FEATURES

# ── Архитектура NN ─────────────────────────────────────────────────────────────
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

# ── Загрузка ───────────────────────────────────────────────────────────────────
with open("models/nn_info.json", encoding="utf-8") as f:
    NN_INFO = json.load(f)

ELEMENTS      = NN_INFO["elements"]
TARGET_KEYS   = NN_INFO["targets"]
TARGET_LABELS = NN_INFO["target_labels"]
FEATURE_TYPE  = NN_INFO.get("feature_type", "magpie+structural")
PHASES        = NN_INFO.get("phases",    ["BCC","FCC","HCP","MIXED","OTHER","UNKNOWN"])
PROCESSES     = NN_INFO.get("processes", ["CAST","ROLLED","ANNEALED","HIP","SPS","FORGED","POWDER","OTHER"])
CLASSES       = NN_INFO.get("classes",   ["BMG","MPEA","Steel","NPG","Nanoporous","Foam","Other"])
LOG_TARGETS   = NN_INFO.get("log_targets", ["sigma", "sigma_uts"])
NN_TARGETS    = NN_INFO.get("hybrid_routing", {}).get("nn_targets",  ["E", "G"])
XGB_TARGETS   = NN_INFO.get("hybrid_routing", {}).get("xgb_targets", ["sigma", "sigma_uts"])
CAT_TARGETS   = NN_INFO.get("hybrid_routing", {}).get("cat_targets", ["epsilon"])

# ── NN ансамбль (89-мерные фичи, использует X/Y scalers) ──
ck = torch.load("models/nn_ensemble.pt", map_location="cpu", weights_only=False)
NN_MODELS = []
for state in ck["states"]:
    m = AlloyNet(ck["in_dim"], ck["out_dim"], ck["hidden_dims"], ck["dropout"])
    m.load_state_dict(state); m.eval()
    NN_MODELS.append(m)
NN_LOG_IDX = [TARGET_KEYS.index(t) for t in LOG_TARGETS]
print(f"Loaded NN ensemble: {len(NN_MODELS)} models (89-dim features)")

X_SCALER = joblib.load("models/nn_scaler.pkl")
Y_SCALER = joblib.load("models/nn_target_scaler.pkl")

# ── XGB v4 ансамбли для sigma, sigma_uts (181-мерные фичи) ──
XGB_ENSEMBLES = {}     # target -> list of XGBRegressors
for t in XGB_TARGETS:
    models = []
    for s in range(10):
        p = os.path.join("models", f"xgb_v4_{t}_seed{s}.json")
        if os.path.exists(p):
            m = xgb.XGBRegressor()
            m.load_model(p)
            models.append(m)
    if models:
        XGB_ENSEMBLES[t] = models
print(f"Loaded XGB v4 ensembles: { {k: len(v) for k, v in XGB_ENSEMBLES.items()} }")

# ── CatBoost ансамбль для epsilon (181-мерные фичи) ──
CAT_ENSEMBLES = {}
for t in CAT_TARGETS:
    models = []
    for s in range(5):
        p = os.path.join("models", f"cat_{t}_seed{s}.cbm")
        if os.path.exists(p):
            m = CatBoostRegressor()
            m.load_model(p)
            models.append(m)
    if models:
        CAT_ENSEMBLES[t] = models
print(f"Loaded CatBoost ensembles: { {k: len(v) for k, v in CAT_ENSEMBLES.items()} }")

with open("alloys_data.json", encoding="utf-8") as f:
    ALLOYS_DB = json.load(f)
ALLOY_NAMES = [r["name"] for r in ALLOYS_DB]

# ── Утилиты ────────────────────────────────────────────────────────────────────
def norm_sub(s):
    return s.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))

def parse_comp(name):
    """
    Возвращает (comp_dict, unknown_elements_list).
    comp_dict — элементы из таблицы свойств (Magpie umеет 85 элементов).
    unknown_elements_list — символы, которых нет даже в таблице свойств
    (редкие радиоактивные / синтетические, e.g. Tc, Pm, At, Fr).
    """
    name = name.strip()
    # Кириллические названия (стали, СТЕМЕТы, медь)
    name_key = re.sub(r'\s+', '', name)
    for key, comp_dict in CYRILLIC_MAP.items():
        if re.sub(r'\s+', '', key).lower() == name_key.lower():
            total = sum(comp_dict.values())
            return ({k: v / total * 100 for k, v in comp_dict.items()}, [])
    # Стандартный парсинг латинских формул
    s = norm_sub(str(name))
    # Отрезаем суффиксы типа _NPG_s200nm_l3600nm_1, (Cu-основа)
    head = re.split(r"[_(]", s, maxsplit=1)[0]
    comp, unknown = {}, []
    for m in re.finditer(r"([A-Z][a-z]?)(\d+\.?\d*)?", head):
        el = m.group(1)
        amt = float(m.group(2)) if m.group(2) else 1.0
        if is_known(el):
            comp[el] = comp.get(el, 0) + amt
        else:
            unknown.append(el)
    if not comp and not unknown:
        for m in re.finditer(r"([A-Z][a-z]?)(\d+\.?\d*)?", s):
            el = m.group(1)
            amt = float(m.group(2)) if m.group(2) else 1.0
            if is_known(el):
                comp[el] = comp.get(el, 0) + amt
            else:
                unknown.append(el)
    total = sum(comp.values())
    if total > 0:
        comp = {k: v / total * 100 for k, v in comp.items()}
    return (comp, unknown)

# Физически допустимые минимумы для каждого свойства
PROP_MINS = {"E": 0.1, "G": 0.1, "sigma": 0.1, "epsilon": 0.0, "sigma_uts": 0.1}

# Словарь кириллических/нестандартных названий → химический состав
CYRILLIC_MAP = {
    # Стали по ГОСТ
    "Сталь20Х13":   {"Fe": 67, "Cr": 13, "C": 0.2},
    "Сталь12Х18Н10Т": {"Fe": 68, "Cr": 18, "Ni": 10, "Ti": 0.5, "C": 0.12},
    "Х18Н10Т":      {"Fe": 68, "Cr": 18, "Ni": 10, "Ti": 0.5},
    "Х17Н2":        {"Fe": 79, "Cr": 17, "Ni": 2},
    "Х12МФ":        {"Fe": 83, "Cr": 12, "Mo": 0.5, "V": 0.2},
    # Медь
    "МедьМ2":       {"Cu": 99.7},
    "МедьМ1":       {"Cu": 99.9},
    # СТЕМЕТ
    "СТЕМЕТ1101":   {"Cu": 80, "Ni": 15, "Fe": 5},
    "СТЕМЕТ1201":   {"Ti": 50, "Cu": 50},
    "СТЕМЕТ1203":   {"Ti": 50, "Cu": 50},
}

def _oh(value, categories):
    return [1.0 if value == c else 0.0 for c in categories]

def make_extras_vec(extras=None):
    """16-мерный вектор (phase + processing + grain_size + HV)"""
    if extras is None: extras = {}
    return (_oh(extras.get("phase", "UNKNOWN"), PHASES)
            + _oh(extras.get("processing", "OTHER"), PROCESSES)
            + [float(extras.get("grain_size_um", 0.0)), float(extras.get("HV", 0.0))])

def make_class_vec(alloy_class="Other"):
    return _oh(alloy_class, CLASSES)

def make_raw_comp_vec(comp):
    return [comp.get(el, 0.0) for el in ELEMENTS]

def run_model(comp, porosity, extras=None, alloy_class="Other"):
    """
    Hybrid inference:
      - NN ensemble (89-dim фичи)  → E, G          (R² ≈ 0.95)
      - XGBoost ensemble (181-dim) → σ, σв          (R² ≈ 0.82–0.88)
      - CatBoost ensemble (181-dim) → ε             (R² ≈ 0.59)
    """
    # NN-фичи: 72 Magpie + 16 extras + 1 porosity = 89
    feat_nn = featurize(comp) + make_extras_vec(extras) + [float(porosity)]
    X_nn = np.array([feat_nn], dtype=np.float32)

    # XGB/Cat-фичи: 72 Magpie + 16 extras + 7 class + 85 raw_comp + 1 porosity = 181
    feat_big = (featurize(comp)
                + make_extras_vec(extras)
                + make_class_vec(alloy_class)
                + make_raw_comp_vec(comp)
                + [float(porosity)])
    X_big = np.array([feat_big], dtype=np.float32)

    # ── NN ансамбль для E, G ──
    Xs = X_SCALER.transform(X_nn).astype(np.float32)
    nn_preds = []
    with torch.no_grad():
        xb = torch.from_numpy(Xs)
        for m in NN_MODELS:
            nn_preds.append(m(xb).numpy())
    nn_scaled = np.mean(nn_preds, axis=0)
    nn_pred = Y_SCALER.inverse_transform(nn_scaled)[0]
    for i in NN_LOG_IDX:
        nn_pred[i] = float(np.expm1(nn_pred[i]))

    # ── XGB ансамбли (медиана) для σ, σв ──
    xgb_preds = {}
    for t, models in XGB_ENSEMBLES.items():
        ps = np.array([m.predict(X_big)[0] for m in models])
        xgb_preds[t] = float(np.median(ps))

    # ── CatBoost ансамбли для ε ──
    cat_preds = {}
    for t, models in CAT_ENSEMBLES.items():
        ps = np.array([m.predict(X_big)[0] for m in models])
        cat_preds[t] = float(np.median(ps))

    # Сборка результата по маршрутизации
    result = {}
    for i, t in enumerate(TARGET_KEYS):
        if t in cat_preds:
            v = cat_preds[t]
        elif t in xgb_preds:
            v = xgb_preds[t]
        else:
            v = float(nn_pred[i])
        result[t] = max(v, PROP_MINS[t])
    return result

def fmt(res, name, comp, porosity, unknown=None):
    el_str = ", ".join(f"{el} {pct:.1f}%" for el, pct in comp.items() if pct > 0.5)
    arch = NN_INFO['architecture']
    n    = NN_INFO['n_train']
    p    = NN_INFO.get('total_params_per_model', NN_INFO.get('total_params', 0))
    warn = ""
    if unknown:
        warn = (f"\n\n> ⚠ Редкие элементы **{', '.join(sorted(set(unknown)))}** не входят в таблицу свойств — "
                f"предсказание сделано по остальным элементам.")
    return f"""## 📊 Результаты предсказания

**Сплав:** `{name}` · **Пористость:** {porosity:.1f}%
**Состав:** {el_str}{warn}

| Свойство | Значение |
|---|---|
| 🔷 **Модуль Юнга E** | **{res['E']:.1f} ГПа** |
| 🔶 **Коэф. сдвиговой жёсткости G** | **{res['G']:.1f} ГПа** |
| 🔴 **Предел прочности σ** | **{res['sigma']:.0f} МПа** |
| 🟢 **Пластичность ε** | **{res['epsilon']:.2f} %** |
| 🟣 **Прочность на разрыв σв** | **{res['sigma_uts']:.0f} МПа** |

⚠️ *Пластичность ε — наименее точное предсказание.*

---
*PyTorch MLP · {arch} · {p:,} параметров · {n} сплавов*"""

# ── Обработчики ────────────────────────────────────────────────────────────────
def search_alloys(query):
    if not query or not query.strip():
        return gr.Dropdown(choices=ALLOY_NAMES, value=None)
    q = query.strip().lower()
    matches = [n for n in ALLOY_NAMES if q in norm_sub(n).lower()]
    return gr.Dropdown(choices=matches if matches else ALLOY_NAMES, value=None)

def get_por_range(name):
    """Возвращает физически допустимый диапазон пористости для сплава."""
    # Берём все сплавы с таким же базовым элементом
    base = name[:2] if name else ""
    same = [x["porosity"] for x in ALLOYS_DB
            if x["name"][:2] == base and x["porosity"] is not None]
    if not same:
        same = [r["porosity"] for r in ALLOYS_DB if r["porosity"] is not None]
    return max(0, min(same) - 2), min(95, max(same) + 2)

def on_select(name):
    """Обновляем info + слайдер с физически корректным диапазоном."""
    if not name:
        return "", gr.update(value=2.5, minimum=0, maximum=95, step=0.5)
    r = next((x for x in ALLOYS_DB if x["name"] == name), None)
    if not r:
        return "", gr.update(value=2.5, minimum=0, maximum=95, step=0.5)
    p_min, p_max = get_por_range(name)
    p_val = float(r["porosity"])
    info = (f"**{r['name']}** · "
            f"пористость: **{r['porosity_label']}%** · "
            f"допустимый диапазон: {p_min:.0f}–{p_max:.0f}% · "
            f"E={r['E']} ГПа · σ={r['sigma']} МПа")
    return info, gr.update(value=p_val, minimum=p_min, maximum=p_max, step=0.5)

def predict_db(name, porosity):
    if not name:
        return "⚠️ Выберите сплав из списка."
    r = next((x for x in ALLOYS_DB if x["name"] == name), None)
    if not r:
        return "❌ Сплав не найден."
    # Если состав хранится в базе (стали, MPEA, NPG) — берём оттуда напрямую
    if "composition" in r and r["composition"]:
        comp = r["composition"]
        unknown = []
    else:
        comp, unknown = parse_comp(name)
        if not comp:
            return "❌ Не удалось распознать состав."
    extras = r.get("extra")
    alloy_class = r.get("alloy_class", "Other")
    return fmt(run_model(comp, float(porosity), extras, alloy_class),
               name, comp, float(porosity), unknown)

def validate_formula(formula):
    if not formula: return ""
    comp, unknown = parse_comp(formula)
    if not comp and not unknown:
        return "❌ Формула не распознана"
    parts = [f"{el}: {pct:.1f}%" for el, pct in sorted(comp.items(), key=lambda x: -x[1])]
    msg = "✅ " + " · ".join(parts) if parts else "⚠️ Ни один элемент не распознан"
    if unknown:
        msg += f"  ·  ⚠ редкие/экзотические: {', '.join(sorted(set(unknown)))} (нет в таблице)"
    return msg

def predict_manual(formula, porosity):
    formula = formula.strip()
    if not formula: return "⚠️ Введите формулу."
    comp, unknown = parse_comp(formula)
    if not comp:
        if unknown:
            return (f"❌ В формуле «{formula}» все элементы экзотические — у модели нет данных.\n\n"
                    f"Найдены: {', '.join(sorted(set(unknown)))}.\n"
                    f"Модель поддерживает {len(ELEMENTS)} элементов таблицы Менделеева.")
        return "❌ Формула не распознана. Пример: Fe80B20, Zr50Cu50"
    total = sum(comp.values())
    comp = {k: v/total*100 for k,v in comp.items()}
    return fmt(run_model(comp, float(porosity)), formula, comp, float(porosity), unknown)

def compare(n1, p1, n2, p2):
    if not n1 or not n2: return "⚠️ Введите оба сплава."
    def get(name, por):
        r = next((x for x in ALLOYS_DB if x["name"] == name), None)
        if r and "composition" in r and r["composition"]:
            comp = r["composition"]
        else:
            comp, _ = parse_comp(name)
            if not comp: return None, None, None, None
        p = r["porosity"] if (r and (por is None or por == 0)) else float(por or 2.5)
        extras = r.get("extra") if r else None
        cls = r.get("alloy_class", "Other") if r else "Other"
        return comp, p, extras, cls
    c1, p1, e1, k1 = get(n1, p1)
    c2, p2, e2, k2 = get(n2, p2)
    if not c1 or not c2: return "❌ Один из составов не распознан."
    r1, r2 = run_model(c1, p1, e1, k1), run_model(c2, p2, e2, k2)
    rows = ""
    for t, label in TARGET_LABELS.items():
        v1, v2 = r1[t], r2[t]
        unit = "ГПа" if t in ("E","G") else ("%" if t=="epsilon" else "МПа")
        icon = "🟢" if v1>v2 else ("🔴" if v1<v2 else "⚪")
        rows += f"| {label} | {v1:.2f} {unit} {icon} | {v2:.2f} {unit} |\n"
    return f"""## ⚖️ Сравнение

| Свойство | **{n1}** (пор. {p1:.1f}%) | **{n2}** (пор. {p2:.1f}%) |
|---|---|---|
{rows}
🟢 — лучше · 🔴 — хуже"""

# ── Таблица Менделеева ─────────────────────────────────────────────────────────
# Раскладка таблицы: ключ = (row, col), значение = (symbol, group)
# group используется для цветовой группировки (alkali, transition, noble и т. д.)
PT_GRID = {
    (1, 1):  ("H",  "non"),                                                                                                              (1, 18): ("He", "noble"),
    (2, 1):  ("Li", "alkali"),  (2, 2):  ("Be", "alkearth"),
    (2, 13): ("B",  "metalloid"), (2, 14): ("C",  "non"),     (2, 15): ("N",  "non"),     (2, 16): ("O",  "non"),
    (2, 17): ("F",  "halogen"),  (2, 18): ("Ne", "noble"),
    (3, 1):  ("Na", "alkali"),  (3, 2):  ("Mg", "alkearth"),
    (3, 13): ("Al", "postm"),   (3, 14): ("Si", "metalloid"),(3, 15): ("P",  "non"),     (3, 16): ("S",  "non"),
    (3, 17): ("Cl", "halogen"), (3, 18): ("Ar", "noble"),
    (4, 1):  ("K",  "alkali"),  (4, 2):  ("Ca", "alkearth"), (4, 3):  ("Sc", "trans"),   (4, 4):  ("Ti", "trans"),
    (4, 5):  ("V",  "trans"),   (4, 6):  ("Cr", "trans"),    (4, 7):  ("Mn", "trans"),   (4, 8):  ("Fe", "trans"),
    (4, 9):  ("Co", "trans"),   (4, 10): ("Ni", "trans"),    (4, 11): ("Cu", "trans"),   (4, 12): ("Zn", "trans"),
    (4, 13): ("Ga", "postm"),   (4, 14): ("Ge", "metalloid"),(4, 15): ("As", "metalloid"),(4, 16): ("Se", "non"),
    (4, 17): ("Br", "halogen"), (4, 18): ("Kr", "noble"),
    (5, 1):  ("Rb", "alkali"),  (5, 2):  ("Sr", "alkearth"), (5, 3):  ("Y",  "trans"),   (5, 4):  ("Zr", "trans"),
    (5, 5):  ("Nb", "trans"),   (5, 6):  ("Mo", "trans"),    (5, 7):  ("Tc", "trans"),   (5, 8):  ("Ru", "trans"),
    (5, 9):  ("Rh", "trans"),   (5, 10): ("Pd", "trans"),    (5, 11): ("Ag", "trans"),   (5, 12): ("Cd", "trans"),
    (5, 13): ("In", "postm"),   (5, 14): ("Sn", "postm"),    (5, 15): ("Sb", "metalloid"),(5, 16): ("Te", "metalloid"),
    (5, 17): ("I",  "halogen"), (5, 18): ("Xe", "noble"),
    (6, 1):  ("Cs", "alkali"),  (6, 2):  ("Ba", "alkearth"), (6, 3):  ("La", "lanth"),
    (6, 4):  ("Hf", "trans"),   (6, 5):  ("Ta", "trans"),    (6, 6):  ("W",  "trans"),   (6, 7):  ("Re", "trans"),
    (6, 8):  ("Os", "trans"),   (6, 9):  ("Ir", "trans"),    (6, 10): ("Pt", "trans"),   (6, 11): ("Au", "trans"),
    (6, 12): ("Hg", "trans"),   (6, 13): ("Tl", "postm"),    (6, 14): ("Pb", "postm"),   (6, 15): ("Bi", "postm"),
    # Лантаноиды (визуально под основной таблицей)
    (8, 4):  ("Ce", "lanth"), (8, 5):  ("Pr", "lanth"), (8, 6):  ("Nd", "lanth"), (8, 7):  ("Pm", "lanth"),
    (8, 8):  ("Sm", "lanth"), (8, 9):  ("Eu", "lanth"), (8, 10): ("Gd", "lanth"), (8, 11): ("Tb", "lanth"),
    (8, 12): ("Dy", "lanth"), (8, 13): ("Ho", "lanth"), (8, 14): ("Er", "lanth"), (8, 15): ("Tm", "lanth"),
    (8, 16): ("Yb", "lanth"), (8, 17): ("Lu", "lanth"),
    # Актиноиды (только Th и U)
    (9, 4):  ("Th", "act"),   (9, 6):  ("U",  "act"),
}

MAX_PT_SLOTS = 10   # сколько ползунков предсоздаём

def toggle_pt(state, sym):
    """Добавить элемент если не выбран, иначе удалить."""
    state = dict(state or {})
    if sym in state:
        del state[sym]
    else:
        state[sym] = 1.0     # начальный вес 1.0 (порядок сохраняется в dict)
    return state

def format_pt_selection(state):
    if not state:
        return "_Кликни по элементам таблицы — они появятся здесь, а внизу появятся ползунки долей._"
    total = sum(state.values()) or 1.0
    rows = ""
    for el, w in sorted(state.items(), key=lambda x: -x[1]):
        pct = w / total * 100
        bar = "█" * int(round(pct / 5))
        rows += f"| **{el}** | {pct:5.1f}% | {bar} |\n"
    n = len(state)
    return f"### Выбранный состав ({n} элемент{'' if n==1 else 'а' if n<5 else 'ов'})\n\n| Элемент | Доля | |\n|---|---|---|\n{rows}\n*Двигай ползунки ниже чтобы изменить пропорции. Программа нормализует доли до 100%.*"

def slider_updates_for_state(state):
    """Возвращает список MAX_PT_SLOTS gr.update — конфиг каждого ползунка под текущее состояние."""
    import gradio as gr
    elems = list(state.keys())
    updates = []
    for i in range(MAX_PT_SLOTS):
        if i < len(elems):
            el = elems[i]
            updates.append(gr.update(visible=True, label=f"⚖️ {el}", value=state[el]))
        else:
            updates.append(gr.update(visible=False, value=1.0))
    return updates

def predict_pt(state, porosity):
    if not state:
        return "⚠️ Выберите хотя бы один элемент из таблицы."
    total = sum(state.values()) or 1.0
    comp = {el: w / total * 100 for el, w in state.items()}
    parts = sorted(comp.items(), key=lambda x: -x[1])
    name = "".join(f"{el}{int(round(pct))}" for el, pct in parts)
    return fmt(run_model(comp, float(porosity)), name, comp, float(porosity))

def clear_pt():
    """Сброс. Возвращает: state, display + MAX_PT_SLOTS обновлений ползунков."""
    return [{}, format_pt_selection({})] + slider_updates_for_state({})

# ── CSS ────────────────────────────────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

/* ── Светлая тема (по умолчанию) ── */
:root {
  --bg:   #f6f8fa;
  --surf: #ffffff;
  --brd:  #d0d7de;
  --acc:  #0969da;
  --acc2: #cf222e;
  --txt:  #1f2328;
  --mut:  #656d76;
  --r:    8px;
}

/* ── Тёмная тема: Gradio добавляет .dark на <html> ── */
.dark {
  --bg:   #0d1117;
  --surf: #161b22;
  --brd:  #30363d;
  --acc:  #58a6ff;
  --acc2: #f78166;
  --txt:  #e6edf3;
  --mut:  #8b949e;
}

body, .gradio-container {
  background: var(--bg) !important;
  color: var(--txt) !important;
  font-family: 'IBM Plex Sans', sans-serif !important;
}
.gradio-container { max-width: 1100px !important; margin: 0 auto !important; }

.hdr { text-align:center; padding:2rem 1rem 1.5rem; border-bottom:1px solid var(--brd); margin-bottom:1.5rem; }
.hdr h1 { font-family:'IBM Plex Mono',monospace; font-size:1.7rem; font-weight:600; color:var(--acc); margin:0 0 .3rem; }
.hdr p  { color:var(--mut); font-size:.85rem; margin:0; }

input, textarea {
  background: var(--surf) !important;
  border: 1px solid var(--brd) !important;
  color: var(--txt) !important;
  border-radius: var(--r) !important;
  font-family: 'IBM Plex Mono', monospace !important;
}

.foot { display:flex; flex-wrap:wrap; gap:1rem; padding:.6rem 0;
        font-family:'IBM Plex Mono',monospace; font-size:.75rem;
        color:var(--mut); border-top:1px solid var(--brd); margin-top:1rem; }
.foot b { color:var(--acc); }

/* ── Периодическая таблица: цветовая дифференциация групп ── */
.pt-row { gap: 3px !important; margin-bottom: 3px !important; }
.pt-row > * { min-width: 0 !important; padding: 0 !important; }
.pt-row button {
  font-family: 'IBM Plex Mono', monospace !important;
  font-weight: 600 !important;
  font-size: 0.85rem !important;
  padding: 8px 0 !important;
  border-radius: 6px !important;
  border: 1px solid var(--brd) !important;
  min-height: 36px !important;
  transition: transform 0.12s, box-shadow 0.12s;
}
.pt-row button:hover {
  transform: translateY(-1px);
  box-shadow: 0 2px 6px rgba(0,0,0,.15);
  z-index: 2;
}
/* Цвета по группам элементов */
.pt-alkali button   { background: #ff8a80 !important; color: #410001 !important; }
.pt-alkearth button { background: #ffb74d !important; color: #5c2900 !important; }
.pt-trans button    { background: #90caf9 !important; color: #0d2c44 !important; }
.pt-postm button    { background: #b39ddb !important; color: #2e1248 !important; }
.pt-metalloid button{ background: #a5d6a7 !important; color: #14391b !important; }
.pt-non button      { background: #fff59d !important; color: #4a3c00 !important; }
.pt-halogen button  { background: #80cbc4 !important; color: #003a36 !important; }
.pt-noble button    { background: #f48fb1 !important; color: #410f1f !important; }
.pt-lanth button    { background: #ce93d8 !important; color: #3a0d44 !important; }
.pt-act button      { background: #f06292 !important; color: #4a0014 !important; }
.pt-empty {
  background: transparent !important;
  pointer-events: none;
  border: none !important;
  min-height: 36px;
}
.pt-empty * { background: transparent !important; border: none !important; }
/* Легенда */
.pt-legend {
  display: flex; flex-wrap: wrap; gap: 8px;
  font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem;
  margin: 12px 0; padding: 10px; background: var(--surf);
  border: 1px solid var(--brd); border-radius: 8px;
}
.pt-legend span {
  padding: 3px 10px; border-radius: 4px;
  border: 1px solid rgba(0,0,0,.1);
}
"""

# ── UI ─────────────────────────────────────────────────────────────────────────
with gr.Blocks(title="Alloy Property Predictor") as demo:

    gr.HTML(f"""<div class="hdr">
        <h1>🔬 ALLOY PROPERTY PREDICTOR</h1>
        <p>Предсказание механических свойств металлических сплавов · PyTorch Neural Network · {NN_INFO['n_train']} сплавов</p>
    </div>""")

    with gr.Tabs():

        # ── Вкладка 1: Поиск по базе ──────────────────────────────────────────
        with gr.TabItem("🔍 Поиск по базе"):
            with gr.Row():
                with gr.Column(scale=1):
                    search_in  = gr.Textbox(label="Поиск", placeholder="Fe, Co, Zr, Mg...")
                    alloy_dd   = gr.Dropdown(choices=ALLOY_NAMES,
                                             label=f"Сплав ({len(ALLOY_NAMES)} вариантов)",
                                             interactive=True)
                    alloy_info = gr.Markdown()
                    por_db     = gr.Slider(0, 95, value=2.5, step=0.5,
                                          label="Пористость (%)",
                                          info="Диапазон ограничен физически для выбранного сплава")
                    btn1       = gr.Button("🚀 Предсказать", variant="primary")
                with gr.Column(scale=1):
                    out1 = gr.Markdown()

            # Примеры — берём только те, что реально есть в дропдауне
            _example_names = ["Fe₈₀B₂₀","Co₄₄Mo₃₆C₂₀","Ni₃₄Cr₂₄Mo₂₄C₁₈",
                              "Mg₆₅Zn₂₅Ca₁₀","Au_NPG (350/6000 nm)","Au_bulk"]
            _valid_examples = [[n] for n in _example_names if n in ALLOY_NAMES]
            if _valid_examples:
                gr.Examples(examples=_valid_examples, inputs=[alloy_dd], label="Примеры")

            search_in.change(search_alloys, search_in, alloy_dd)
            alloy_dd.change(on_select, alloy_dd, [alloy_info, por_db])
            btn1.click(predict_db, [alloy_dd, por_db], out1)

        # ── Вкладка 2: Ручной ввод ────────────────────────────────────────────
        with gr.TabItem("✏️ Ручной ввод"):
            with gr.Row():
                with gr.Column(scale=1):
                    form_in  = gr.Textbox(label="Химическая формула",
                                          placeholder="Fe80B20 · Zr50Cu50 · Co34Cr28Mo20C18")
                    form_val = gr.Markdown()
                    por_m    = gr.Slider(0, 95, value=2.5, step=0.5, label="Пористость (%)")
                    btn2     = gr.Button("🚀 Предсказать", variant="primary")
                with gr.Column(scale=1):
                    out2 = gr.Markdown()

            gr.Examples(
                examples=[["Fe80B20",2.5],["Co34Cr28Mo20C18",2.5],
                          ["Zr50Cu50",2.5],["Ti6Al4V",30.0],["Mo40Fe40B20",2.5]],
                inputs=[form_in, por_m]
            )
            form_in.change(validate_formula, form_in, form_val)
            btn2.click(predict_manual, [form_in, por_m], out2)

        # ── Вкладка 3: Таблица Менделеева ─────────────────────────────────────
        with gr.TabItem("⚛️ Таблица Менделеева"):
            pt_state = gr.State({})
            gr.Markdown(
                "### Кликни по элементам — они автоматически добавятся в сплав\n"
                "Повторный клик удаляет элемент из состава. Доли распределяются поровну "
                "и нормализуются до 100%. Для точной настройки процентов используй вкладку «✏️ Ручной ввод»."
            )
            # Легенда групп
            gr.HTML("""
            <div class="pt-legend">
              <span style="background:#ff8a80">щелочные</span>
              <span style="background:#ffb74d">щёлочноземельные</span>
              <span style="background:#90caf9">переходные</span>
              <span style="background:#b39ddb">постпереходные</span>
              <span style="background:#a5d6a7">металлоиды</span>
              <span style="background:#fff59d">неметаллы</span>
              <span style="background:#80cbc4">галогены</span>
              <span style="background:#f48fb1">благородные газы</span>
              <span style="background:#ce93d8">лантаноиды</span>
              <span style="background:#f06292">актиноиды</span>
            </div>
            """)

            pt_buttons = {}   # sym -> Button

            # Сетка 9 рядов × 18 колонок
            for row_idx in range(1, 10):
                if row_idx == 8:
                    gr.Markdown("**Лантаноиды и актиноиды:**")
                with gr.Row(elem_classes=["pt-row"]):
                    for col_idx in range(1, 19):
                        if (row_idx, col_idx) in PT_GRID:
                            sym, group = PT_GRID[(row_idx, col_idx)]
                            btn = gr.Button(
                                sym,
                                scale=1, min_width=44,
                                size="sm",
                                elem_classes=[f"pt-{group}"]
                            )
                            pt_buttons[sym] = btn
                        else:
                            with gr.Column(scale=1, min_width=44, elem_classes=["pt-empty"]):
                                gr.Markdown(" ")

            pt_display = gr.Markdown(format_pt_selection({}))

            # ── Ползунки долей: предсоздаём MAX_PT_SLOTS штук, скрытыми ──
            gr.Markdown("### ⚖️ Доли элементов в сплаве")
            pt_sliders = []
            with gr.Column(elem_classes=["pt-sliders"]):
                for i in range(MAX_PT_SLOTS):
                    s = gr.Slider(
                        minimum=0.01, maximum=10.0, value=1.0, step=0.1,
                        label=f"⚖️ Доля #{i+1}", visible=False, interactive=True
                    )
                    pt_sliders.append(s)

            with gr.Row():
                pt_porosity = gr.Slider(0, 95, 2.5, step=0.5, label="Пористость (%)")
            with gr.Row():
                pt_btn   = gr.Button("🚀 Предсказать", variant="primary", scale=3)
                pt_clear = gr.Button("🗑️ Очистить", scale=1)
            pt_result = gr.Markdown()

            # ── Замыкание-фабрика для toggle ──
            # Возвращает state, display + список обновлений ползунков
            def make_toggle_handler(symbol):
                def _handler(state):
                    new_state = toggle_pt(state, symbol)
                    return [new_state, format_pt_selection(new_state)] + slider_updates_for_state(new_state)
                return _handler

            # Привязка кликов по элементам — outputs включает все ползунки
            for sym, btn in pt_buttons.items():
                btn.click(
                    fn=make_toggle_handler(sym),
                    inputs=[pt_state],
                    outputs=[pt_state, pt_display] + pt_sliders
                )

            # ── Замыкание-фабрика для slider.change ──
            # Когда пользователь двигает ползунок i — обновляем state[i-й элемент]
            def make_slider_handler(slot_idx):
                def _handler(state, new_value):
                    state = dict(state or {})
                    elems = list(state.keys())
                    if slot_idx < len(elems):
                        state[elems[slot_idx]] = max(0.01, float(new_value))
                    return state, format_pt_selection(state)
                return _handler

            for i, s in enumerate(pt_sliders):
                s.release(
                    fn=make_slider_handler(i),
                    inputs=[pt_state, s],
                    outputs=[pt_state, pt_display]
                )

            pt_btn.click(predict_pt, [pt_state, pt_porosity], pt_result)
            pt_clear.click(clear_pt, outputs=[pt_state, pt_display] + pt_sliders)

        # ── Вкладка 4: Сравнение ──────────────────────────────────────────────
        with gr.TabItem("⚖️ Сравнение"):
            with gr.Row():
                # Сплав А
                with gr.Column():
                    gr.Markdown("### Сплав А")
                    srch1   = gr.Textbox(label="Поиск А", placeholder="Fe, Co, Zr...")
                    dd1     = gr.Dropdown(choices=ALLOY_NAMES, label="Из базы", interactive=True)
                    info1   = gr.Markdown()
                    c1      = gr.Textbox(label="Или формула вручную", placeholder="Fe80B20")
                    p1      = gr.Slider(0, 95, value=2.5, step=0.5, label="Пористость А (%)")
                # Сплав Б
                with gr.Column():
                    gr.Markdown("### Сплав Б")
                    srch2   = gr.Textbox(label="Поиск Б", placeholder="Fe, Co, Zr...")
                    dd2     = gr.Dropdown(choices=ALLOY_NAMES, label="Из базы", interactive=True)
                    info2   = gr.Markdown()
                    c2      = gr.Textbox(label="Или формула вручную", placeholder="Co73Si15B12")
                    p2      = gr.Slider(0, 95, value=2.5, step=0.5, label="Пористость Б (%)")

            btn3 = gr.Button("⚖️ Сравнить", variant="primary")
            out3 = gr.Markdown()

            gr.Examples(
                examples=[["Fe₈₀B₂₀","Co₇₃Si₁₅B₁₂"],
                          ["Mo₄₀Fe₄₀B₂₀","Fe₄₆Cr₁₆Mo₂₀C₁₈"],
                          ["Co₄₄Mo₃₆C₂₀","Ni₃₄Cr₂₄Mo₂₄C₁₈"]],
                inputs=[dd1, dd2], label="Быстрые примеры"
            )

            def search_cmp1(q):
                if not q: return gr.Dropdown(choices=ALLOY_NAMES, value=None)
                matches = [n for n in ALLOY_NAMES if q.lower() in norm_sub(n).lower()]
                return gr.Dropdown(choices=matches if matches else ALLOY_NAMES, value=None)

            def search_cmp2(q):
                if not q: return gr.Dropdown(choices=ALLOY_NAMES, value=None)
                matches = [n for n in ALLOY_NAMES if q.lower() in norm_sub(n).lower()]
                return gr.Dropdown(choices=matches if matches else ALLOY_NAMES, value=None)

            def on_select_cmp1(name):
                if not name: return "", "", gr.update(value=2.5, minimum=0, maximum=95, step=0.5)
                r = next((x for x in ALLOYS_DB if x["name"] == name), None)
                if not r: return "", "", gr.update(value=2.5, minimum=0, maximum=95, step=0.5)
                p_min, p_max = get_por_range(name)
                info = f"**{r['name']}** · пористость: {r['porosity_label']}% · E={r['E']} ГПа · σ={r['sigma']} МПа"
                return info, name, gr.update(value=float(r["porosity"]), minimum=p_min, maximum=p_max, step=0.5)

            def on_select_cmp2(name):
                if not name: return "", "", gr.update(value=2.5, minimum=0, maximum=95, step=0.5)
                r = next((x for x in ALLOYS_DB if x["name"] == name), None)
                if not r: return "", "", gr.update(value=2.5, minimum=0, maximum=95, step=0.5)
                p_min, p_max = get_por_range(name)
                info = f"**{r['name']}** · пористость: {r['porosity_label']}% · E={r['E']} ГПа · σ={r['sigma']} МПа"
                return info, name, gr.update(value=float(r["porosity"]), minimum=p_min, maximum=p_max, step=0.5)

            srch1.change(search_cmp1, srch1, dd1)
            srch2.change(search_cmp2, srch2, dd2)
            dd1.change(on_select_cmp1, dd1, [info1, c1, p1])
            dd2.change(on_select_cmp2, dd2, [info2, c2, p2])
            btn3.click(compare, [c1, p1, c2, p2], out3)

        # ── Вкладка 4: О модели ───────────────────────────────────────────────
        with gr.TabItem("ℹ️ О модели"):
            gr.Markdown(f"""
## О проекте

Инструмент предсказывает **5 механических свойств** металлических сплавов по химическому составу и пористости.

### Гибридная модель

| Параметр | Значение |
|---|---|
| Тип | **Hybrid: MLP ensemble + XGBoost** |
| Для **E, G** | Ансамбль из {len(NN_MODELS)} MLP (Magpie + структурные фичи) |
| Архитектура MLP | {NN_INFO['architecture']} |
| Активация | GELU + BatchNorm + Dropout(0.25) |
| Параметров на сеть | {NN_INFO.get('total_params_per_model', NN_INFO.get('total_params', 0)):,} |
| Для **σ, ε, σв** | XGBoost (3 модели, gradient boosted trees) |
| Оптимизатор | AdamW + CosineAnnealing (MLP), histogram (XGB) |
| Аугментация | Гауссовский шум ×{NN_INFO['config']['aug_factor']} |

### Точность модели (R² на отложенной выборке, n=150)

| Свойство | R² | Метод |
|---|---|---|
| Модуль Юнга **E** | **{NN_INFO.get('metrics_val_final', NN_INFO.get('metrics_val_hybrid', {})).get('E', 0):.3f}** ✓ | MLP ансамбль ×5 |
| Модуль сдвига **G** | **{NN_INFO.get('metrics_val_final', NN_INFO.get('metrics_val_hybrid', {})).get('G', 0):.3f}** ✓ | MLP ансамбль ×5 |
| Предел текучести **σ** | {NN_INFO.get('metrics_val_final', NN_INFO.get('metrics_val_hybrid', {})).get('sigma', 0):.3f} | XGBoost ансамбль ×10 |
| Пластичность **ε** | {NN_INFO.get('metrics_val_final', NN_INFO.get('metrics_val_hybrid', {})).get('epsilon', 0):.3f} | CatBoost ансамбль ×5 |
| Прочность на разрыв **σв** | {NN_INFO.get('metrics_val_final', NN_INFO.get('metrics_val_hybrid', {})).get('sigma_uts', 0):.3f} | XGBoost ансамбль ×10 |
| **Среднее R²** | **{NN_INFO.get('avg_r2_final', NN_INFO.get('avg_r2_hybrid', 0)):.3f}** | — |

> Каждый таргет учится **отдельным методом** (NN / XGBoost / CatBoost), победившим на val-выборке.
> Для σ и ε применяется ансамбль из 10/5 моделей с разными seed и удалением выбросов по классам сплавов.

### Данные

| | |
|---|---|
| Сплавов в базе | {NN_INFO['n_train']} |
| После аугментации | {NN_INFO.get('n_train_after_aug', NN_INFO.get('n_augmented', 0))} |
| Тип признаков | **Magpie-style** (физические свойства) |
| Признаков | {NN_INFO.get('n_magpie_features', N_FEATURES)} + пористость = {NN_INFO.get('n_magpie_features', N_FEATURES) + 1} |
| Поддерживаемых элементов | **{len(ELEMENTS)}** (вся таблица Менделеева до U) |

### Предсказываемые свойства

| Символ | Описание | Единица |
|---|---|---|
| E | Модуль Юнга | ГПа |
| G | Коэф. сдвиговой жёсткости | ГПа |
| σ | Предел прочности | МПа |
| ε | Пластичность | % |
| σв | Прочность на разрыв | МПа |

### Magpie-фичи (физические свойства атома)
Каждый элемент кодируется не как one-hot колонка, а как набор физических свойств:
**атомный номер, масса, ковалентный радиус, электроотрицательность (Полинг), температуры
плавления/кипения, плотность, валентные электроны, период/группа в таблице, модули
Юнга и сдвига чистого элемента**. Для сплава считаются статистики (взвешенное среднее,
дисперсия, мин/макс/диапазон) по 12 свойствам × 6 статистик = 72 признака.
Это позволяет предсказывать свойства сплавов с элементами, не встречавшимися в обучении.

### Источники данных
- **TORE (TUHH)** — нанопористое золото (18 образцов stress-strain)
- **MDPI Metals 5/3/1665** — эталонные значения NPG при разной пористости
- **ScienceDirect S2352340925** — dealloyed Au-сплавы
- **CitrineInformatics MPEA dataset** — 630 многоэлементных сплавов
- **NIMS MatNavi** — низколегированные стали при комнатной температуре
- **ГОСТ / СТЕМЕТ** — российские марки сталей и припоев
""")

    gr.HTML(f"""<div class="foot">
        <span>🧠 <b>PyTorch</b> MLP</span>
        <span>📦 <b>{NN_INFO['n_train']}</b> сплавов</span>
        <span>🧪 <b>5</b> свойств</span>
        <span>⚗️ <b>{NN_INFO.get('n_magpie_features', N_FEATURES) + 1}</b> Magpie-фичей</span>
        <span>🧪 <b>{len(ELEMENTS)}</b> элементов</span>
        <span>⚙️ <b>{NN_INFO.get('total_params_per_model', NN_INFO.get('total_params', 0)):,}</b> параметров</span>
    </div>""")

if __name__ == "__main__":
    demo.launch(css=CSS)