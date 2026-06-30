"""
element_properties.py
Физические свойства элементов для Magpie-style featurization.
Значения из стандартных справочников (PubChem, WebElements, CRC Handbook).

Если у элемента нет значения для какого-то свойства (не определено / газ /
не имеет металлической формы) — ставится None, при агрегации заменяется
на среднее по таблице.

Используемые свойства:
  Z          атомный номер
  mass       атомная масса (а.е.м.)
  radius     ковалентный радиус (пм)
  en         электроотрицательность по Полингу
  Tm         температура плавления (K)
  Tb         температура кипения (K)
  rho        плотность при 298K (г/см³)
  nval       число валентных электронов
  row        период в таблице (1–7)
  col        номер группы (1–18)
  E_pure     модуль Юнга чистого элемента (ГПа), None для не-металлов
  G_pure     модуль сдвига чистого элемента (ГПа)
"""

ELEMENT_PROPS = {
    # symbol: dict(Z, mass, radius, en, Tm, Tb, rho, nval, row, col, E_pure, G_pure)
    "H":  dict(Z=1,  mass=1.008,   radius=31,  en=2.20, Tm=14,    Tb=20,    rho=0.0000899, nval=1, row=1, col=1,  E_pure=None, G_pure=None),
    "He": dict(Z=2,  mass=4.003,   radius=28,  en=None, Tm=1,     Tb=4,     rho=0.000179,  nval=2, row=1, col=18, E_pure=None, G_pure=None),
    "Li": dict(Z=3,  mass=6.94,    radius=128, en=0.98, Tm=454,   Tb=1615,  rho=0.534,     nval=1, row=2, col=1,  E_pure=4.9,  G_pure=4.2),
    "Be": dict(Z=4,  mass=9.012,   radius=96,  en=1.57, Tm=1560,  Tb=2742,  rho=1.85,      nval=2, row=2, col=2,  E_pure=287,  G_pure=132),
    "B":  dict(Z=5,  mass=10.81,   radius=84,  en=2.04, Tm=2349,  Tb=4200,  rho=2.34,      nval=3, row=2, col=13, E_pure=440,  G_pure=None),
    "C":  dict(Z=6,  mass=12.011,  radius=76,  en=2.55, Tm=3823,  Tb=4300,  rho=2.267,     nval=4, row=2, col=14, E_pure=1050, G_pure=478),
    "N":  dict(Z=7,  mass=14.007,  radius=71,  en=3.04, Tm=63,    Tb=77,    rho=0.001251,  nval=5, row=2, col=15, E_pure=None, G_pure=None),
    "O":  dict(Z=8,  mass=15.999,  radius=66,  en=3.44, Tm=54,    Tb=90,    rho=0.001429,  nval=6, row=2, col=16, E_pure=None, G_pure=None),
    "F":  dict(Z=9,  mass=18.998,  radius=57,  en=3.98, Tm=53,    Tb=85,    rho=0.001696,  nval=7, row=2, col=17, E_pure=None, G_pure=None),
    "Ne": dict(Z=10, mass=20.180,  radius=58,  en=None, Tm=24,    Tb=27,    rho=0.0009,    nval=8, row=2, col=18, E_pure=None, G_pure=None),
    "Na": dict(Z=11, mass=22.990,  radius=166, en=0.93, Tm=371,   Tb=1156,  rho=0.971,     nval=1, row=3, col=1,  E_pure=10,   G_pure=3.3),
    "Mg": dict(Z=12, mass=24.305,  radius=141, en=1.31, Tm=923,   Tb=1363,  rho=1.738,     nval=2, row=3, col=2,  E_pure=45,   G_pure=17),
    "Al": dict(Z=13, mass=26.982,  radius=121, en=1.61, Tm=933,   Tb=2792,  rho=2.70,      nval=3, row=3, col=13, E_pure=70,   G_pure=26),
    "Si": dict(Z=14, mass=28.085,  radius=111, en=1.90, Tm=1687,  Tb=3538,  rho=2.329,     nval=4, row=3, col=14, E_pure=130,  G_pure=51),
    "P":  dict(Z=15, mass=30.974,  radius=107, en=2.19, Tm=317,   Tb=550,   rho=1.823,     nval=5, row=3, col=15, E_pure=None, G_pure=None),
    "S":  dict(Z=16, mass=32.06,   radius=105, en=2.58, Tm=388,   Tb=718,   rho=2.07,      nval=6, row=3, col=16, E_pure=None, G_pure=None),
    "Cl": dict(Z=17, mass=35.45,   radius=102, en=3.16, Tm=172,   Tb=239,   rho=0.003214,  nval=7, row=3, col=17, E_pure=None, G_pure=None),
    "Ar": dict(Z=18, mass=39.948,  radius=106, en=None, Tm=84,    Tb=87,    rho=0.001784,  nval=8, row=3, col=18, E_pure=None, G_pure=None),
    "K":  dict(Z=19, mass=39.098,  radius=203, en=0.82, Tm=337,   Tb=1032,  rho=0.862,     nval=1, row=4, col=1,  E_pure=None, G_pure=1.3),
    "Ca": dict(Z=20, mass=40.078,  radius=176, en=1.00, Tm=1115,  Tb=1757,  rho=1.55,      nval=2, row=4, col=2,  E_pure=20,   G_pure=7.4),
    "Sc": dict(Z=21, mass=44.956,  radius=170, en=1.36, Tm=1814,  Tb=3109,  rho=2.985,     nval=3, row=4, col=3,  E_pure=74,   G_pure=29),
    "Ti": dict(Z=22, mass=47.867,  radius=160, en=1.54, Tm=1941,  Tb=3560,  rho=4.506,     nval=4, row=4, col=4,  E_pure=116,  G_pure=44),
    "V":  dict(Z=23, mass=50.942,  radius=153, en=1.63, Tm=2183,  Tb=3680,  rho=6.0,       nval=5, row=4, col=5,  E_pure=128,  G_pure=47),
    "Cr": dict(Z=24, mass=51.996,  radius=139, en=1.66, Tm=2180,  Tb=2944,  rho=7.15,      nval=6, row=4, col=6,  E_pure=279,  G_pure=115),
    "Mn": dict(Z=25, mass=54.938,  radius=139, en=1.55, Tm=1519,  Tb=2334,  rho=7.21,      nval=7, row=4, col=7,  E_pure=198,  G_pure=None),
    "Fe": dict(Z=26, mass=55.845,  radius=132, en=1.83, Tm=1811,  Tb=3134,  rho=7.874,     nval=8, row=4, col=8,  E_pure=211,  G_pure=82),
    "Co": dict(Z=27, mass=58.933,  radius=126, en=1.88, Tm=1768,  Tb=3200,  rho=8.90,      nval=9, row=4, col=9,  E_pure=209,  G_pure=75),
    "Ni": dict(Z=28, mass=58.693,  radius=124, en=1.91, Tm=1728,  Tb=3186,  rho=8.908,     nval=10,row=4, col=10, E_pure=200,  G_pure=76),
    "Cu": dict(Z=29, mass=63.546,  radius=132, en=1.90, Tm=1358,  Tb=2835,  rho=8.96,      nval=11,row=4, col=11, E_pure=130,  G_pure=48),
    "Zn": dict(Z=30, mass=65.38,   radius=122, en=1.65, Tm=693,   Tb=1180,  rho=7.14,      nval=12,row=4, col=12, E_pure=108,  G_pure=43),
    "Ga": dict(Z=31, mass=69.723,  radius=122, en=1.81, Tm=303,   Tb=2477,  rho=5.91,      nval=3, row=4, col=13, E_pure=10,   G_pure=None),
    "Ge": dict(Z=32, mass=72.630,  radius=120, en=2.01, Tm=1211,  Tb=3106,  rho=5.323,     nval=4, row=4, col=14, E_pure=103,  G_pure=41),
    "As": dict(Z=33, mass=74.922,  radius=119, en=2.18, Tm=887,   Tb=887,   rho=5.776,     nval=5, row=4, col=15, E_pure=8,    G_pure=None),
    "Se": dict(Z=34, mass=78.971,  radius=120, en=2.55, Tm=494,   Tb=958,   rho=4.819,     nval=6, row=4, col=16, E_pure=10,   G_pure=3.7),
    "Br": dict(Z=35, mass=79.904,  radius=120, en=2.96, Tm=266,   Tb=332,   rho=3.103,     nval=7, row=4, col=17, E_pure=None, G_pure=None),
    "Kr": dict(Z=36, mass=83.798,  radius=116, en=3.00, Tm=116,   Tb=120,   rho=0.003733,  nval=8, row=4, col=18, E_pure=None, G_pure=None),
    "Rb": dict(Z=37, mass=85.468,  radius=220, en=0.82, Tm=312,   Tb=961,   rho=1.532,     nval=1, row=5, col=1,  E_pure=2.4,  G_pure=None),
    "Sr": dict(Z=38, mass=87.62,   radius=195, en=0.95, Tm=1050,  Tb=1655,  rho=2.64,      nval=2, row=5, col=2,  E_pure=15.7, G_pure=6.1),
    "Y":  dict(Z=39, mass=88.906,  radius=190, en=1.22, Tm=1799,  Tb=3609,  rho=4.472,     nval=3, row=5, col=3,  E_pure=64,   G_pure=26),
    "Zr": dict(Z=40, mass=91.224,  radius=175, en=1.33, Tm=2128,  Tb=4682,  rho=6.52,      nval=4, row=5, col=4,  E_pure=68,   G_pure=33),
    "Nb": dict(Z=41, mass=92.906,  radius=164, en=1.60, Tm=2750,  Tb=5017,  rho=8.57,      nval=5, row=5, col=5,  E_pure=105,  G_pure=38),
    "Mo": dict(Z=42, mass=95.95,   radius=154, en=2.16, Tm=2896,  Tb=4912,  rho=10.28,     nval=6, row=5, col=6,  E_pure=329,  G_pure=126),
    "Tc": dict(Z=43, mass=98.0,    radius=147, en=1.90, Tm=2430,  Tb=4538,  rho=11.0,      nval=7, row=5, col=7,  E_pure=None, G_pure=None),
    "Ru": dict(Z=44, mass=101.07,  radius=146, en=2.20, Tm=2607,  Tb=4423,  rho=12.45,     nval=8, row=5, col=8,  E_pure=447,  G_pure=173),
    "Rh": dict(Z=45, mass=102.906, radius=142, en=2.28, Tm=2237,  Tb=3968,  rho=12.41,     nval=9, row=5, col=9,  E_pure=380,  G_pure=150),
    "Pd": dict(Z=46, mass=106.42,  radius=139, en=2.20, Tm=1828,  Tb=3236,  rho=12.023,    nval=10,row=5, col=10, E_pure=121,  G_pure=44),
    "Ag": dict(Z=47, mass=107.868, radius=145, en=1.93, Tm=1235,  Tb=2435,  rho=10.49,     nval=11,row=5, col=11, E_pure=83,   G_pure=30),
    "Cd": dict(Z=48, mass=112.414, radius=144, en=1.69, Tm=594,   Tb=1040,  rho=8.65,      nval=12,row=5, col=12, E_pure=50,   G_pure=19),
    "In": dict(Z=49, mass=114.818, radius=142, en=1.78, Tm=430,   Tb=2345,  rho=7.31,      nval=3, row=5, col=13, E_pure=11,   G_pure=None),
    "Sn": dict(Z=50, mass=118.710, radius=139, en=1.96, Tm=505,   Tb=2875,  rho=7.265,     nval=4, row=5, col=14, E_pure=50,   G_pure=18),
    "Sb": dict(Z=51, mass=121.760, radius=139, en=2.05, Tm=904,   Tb=1860,  rho=6.685,     nval=5, row=5, col=15, E_pure=55,   G_pure=20),
    "Te": dict(Z=52, mass=127.60,  radius=138, en=2.10, Tm=723,   Tb=1261,  rho=6.232,     nval=6, row=5, col=16, E_pure=43,   G_pure=16),
    "I":  dict(Z=53, mass=126.904, radius=139, en=2.66, Tm=387,   Tb=457,   rho=4.933,     nval=7, row=5, col=17, E_pure=None, G_pure=None),
    "Xe": dict(Z=54, mass=131.293, radius=140, en=2.60, Tm=161,   Tb=165,   rho=0.005887,  nval=8, row=5, col=18, E_pure=None, G_pure=None),
    "Cs": dict(Z=55, mass=132.905, radius=244, en=0.79, Tm=302,   Tb=944,   rho=1.879,     nval=1, row=6, col=1,  E_pure=1.7,  G_pure=None),
    "Ba": dict(Z=56, mass=137.327, radius=215, en=0.89, Tm=1000,  Tb=2170,  rho=3.62,      nval=2, row=6, col=2,  E_pure=13,   G_pure=4.9),
    "La": dict(Z=57, mass=138.905, radius=207, en=1.10, Tm=1193,  Tb=3737,  rho=6.145,     nval=3, row=6, col=3,  E_pure=37,   G_pure=14),
    "Ce": dict(Z=58, mass=140.116, radius=204, en=1.12, Tm=1068,  Tb=3716,  rho=6.770,     nval=3, row=6, col=3,  E_pure=34,   G_pure=14),
    "Pr": dict(Z=59, mass=140.908, radius=203, en=1.13, Tm=1208,  Tb=3793,  rho=6.773,     nval=3, row=6, col=3,  E_pure=37,   G_pure=15),
    "Nd": dict(Z=60, mass=144.242, radius=201, en=1.14, Tm=1297,  Tb=3347,  rho=7.007,     nval=3, row=6, col=3,  E_pure=41,   G_pure=16),
    "Pm": dict(Z=61, mass=145.0,   radius=199, en=1.13, Tm=1373,  Tb=3273,  rho=7.26,      nval=3, row=6, col=3,  E_pure=46,   G_pure=18),
    "Sm": dict(Z=62, mass=150.36,  radius=198, en=1.17, Tm=1345,  Tb=2067,  rho=7.52,      nval=3, row=6, col=3,  E_pure=49,   G_pure=20),
    "Eu": dict(Z=63, mass=151.964, radius=198, en=1.20, Tm=1099,  Tb=1802,  rho=5.243,     nval=2, row=6, col=3,  E_pure=18,   G_pure=8),
    "Gd": dict(Z=64, mass=157.25,  radius=196, en=1.20, Tm=1585,  Tb=3546,  rho=7.895,     nval=3, row=6, col=3,  E_pure=55,   G_pure=22),
    "Tb": dict(Z=65, mass=158.925, radius=194, en=1.20, Tm=1629,  Tb=3503,  rho=8.229,     nval=3, row=6, col=3,  E_pure=56,   G_pure=22),
    "Dy": dict(Z=66, mass=162.500, radius=192, en=1.22, Tm=1680,  Tb=2840,  rho=8.55,      nval=3, row=6, col=3,  E_pure=61,   G_pure=25),
    "Ho": dict(Z=67, mass=164.930, radius=192, en=1.23, Tm=1734,  Tb=2993,  rho=8.795,     nval=3, row=6, col=3,  E_pure=65,   G_pure=26),
    "Er": dict(Z=68, mass=167.259, radius=189, en=1.24, Tm=1802,  Tb=3141,  rho=9.066,     nval=3, row=6, col=3,  E_pure=70,   G_pure=28),
    "Tm": dict(Z=69, mass=168.934, radius=190, en=1.25, Tm=1818,  Tb=2223,  rho=9.321,     nval=3, row=6, col=3,  E_pure=74,   G_pure=30),
    "Yb": dict(Z=70, mass=173.045, radius=187, en=1.10, Tm=1097,  Tb=1469,  rho=6.965,     nval=2, row=6, col=3,  E_pure=24,   G_pure=10),
    "Lu": dict(Z=71, mass=174.967, radius=187, en=1.27, Tm=1925,  Tb=3675,  rho=9.84,      nval=3, row=6, col=3,  E_pure=69,   G_pure=27),
    "Hf": dict(Z=72, mass=178.49,  radius=175, en=1.30, Tm=2506,  Tb=4876,  rho=13.31,     nval=4, row=6, col=4,  E_pure=78,   G_pure=30),
    "Ta": dict(Z=73, mass=180.948, radius=170, en=1.50, Tm=3290,  Tb=5731,  rho=16.69,     nval=5, row=6, col=5,  E_pure=186,  G_pure=69),
    "W":  dict(Z=74, mass=183.84,  radius=162, en=2.36, Tm=3695,  Tb=5828,  rho=19.25,     nval=6, row=6, col=6,  E_pure=411,  G_pure=161),
    "Re": dict(Z=75, mass=186.207, radius=151, en=1.90, Tm=3459,  Tb=5869,  rho=21.02,     nval=7, row=6, col=7,  E_pure=463,  G_pure=178),
    "Os": dict(Z=76, mass=190.23,  radius=144, en=2.20, Tm=3306,  Tb=5285,  rho=22.59,     nval=8, row=6, col=8,  E_pure=560,  G_pure=222),
    "Ir": dict(Z=77, mass=192.217, radius=141, en=2.20, Tm=2719,  Tb=4701,  rho=22.56,     nval=9, row=6, col=9,  E_pure=528,  G_pure=210),
    "Pt": dict(Z=78, mass=195.084, radius=136, en=2.28, Tm=2041,  Tb=4098,  rho=21.45,     nval=10,row=6, col=10, E_pure=168,  G_pure=61),
    "Au": dict(Z=79, mass=196.967, radius=136, en=2.54, Tm=1337,  Tb=3129,  rho=19.30,     nval=11,row=6, col=11, E_pure=78,   G_pure=27),
    "Hg": dict(Z=80, mass=200.592, radius=132, en=2.00, Tm=234,   Tb=630,   rho=13.534,    nval=12,row=6, col=12, E_pure=None, G_pure=None),
    "Tl": dict(Z=81, mass=204.383, radius=145, en=1.62, Tm=577,   Tb=1746,  rho=11.85,     nval=3, row=6, col=13, E_pure=8,    G_pure=2.8),
    "Pb": dict(Z=82, mass=207.2,   radius=146, en=2.33, Tm=601,   Tb=2022,  rho=11.34,     nval=4, row=6, col=14, E_pure=16,   G_pure=5.6),
    "Bi": dict(Z=83, mass=208.980, radius=148, en=2.02, Tm=545,   Tb=1837,  rho=9.78,      nval=5, row=6, col=15, E_pure=32,   G_pure=12),
    "Th": dict(Z=90, mass=232.038, radius=206, en=1.30, Tm=2023,  Tb=5061,  rho=11.724,    nval=4, row=7, col=3,  E_pure=79,   G_pure=31),
    "U":  dict(Z=92, mass=238.029, radius=196, en=1.38, Tm=1405,  Tb=4404,  rho=19.05,     nval=6, row=7, col=3,  E_pure=208,  G_pure=111),
}

# Список свойств для агрегации (Magpie-style)
PROP_KEYS = ["Z", "mass", "radius", "en", "Tm", "Tb", "rho", "nval", "row", "col", "E_pure", "G_pure"]

# Имена статистик
STAT_NAMES = ["mean", "wmean", "std", "min", "max", "range"]

# Заполняем None средним по всем известным значениям, чтобы новые элементы
# работали даже при отсутствии данных
def _fill_means():
    means = {}
    for p in PROP_KEYS:
        vals = [v[p] for v in ELEMENT_PROPS.values() if v[p] is not None]
        means[p] = sum(vals) / len(vals) if vals else 0.0
    return means

_PROP_MEANS = _fill_means()


def get_prop(element_symbol, prop):
    """Возвращает значение свойства элемента, заменяя None на среднее по таблице."""
    if element_symbol not in ELEMENT_PROPS:
        return _PROP_MEANS[prop]
    v = ELEMENT_PROPS[element_symbol][prop]
    return v if v is not None else _PROP_MEANS[prop]


def is_known(element_symbol):
    return element_symbol in ELEMENT_PROPS


def known_elements():
    return list(ELEMENT_PROPS.keys())


def featurize(composition):
    """
    composition: dict {Element: percentage}, проценты должны суммироваться к 100.
    Возвращает список из len(PROP_KEYS) * len(STAT_NAMES) = 72 фичей.
    """
    elements = list(composition.keys())
    weights = [composition[e] / 100.0 for e in elements]   # доли
    features = []
    for p in PROP_KEYS:
        vals = [get_prop(e, p) for e in elements]
        # Статистики
        mean = sum(vals) / len(vals) if vals else 0.0
        wmean = sum(v * w for v, w in zip(vals, weights))
        # Отклонение от взвешенного среднего
        var = sum(w * (v - wmean) ** 2 for v, w in zip(vals, weights))
        std = var ** 0.5
        vmin = min(vals) if vals else 0.0
        vmax = max(vals) if vals else 0.0
        rng = vmax - vmin
        features.extend([mean, wmean, std, vmin, vmax, rng])
    return features


def feature_names():
    return [f"{p}_{s}" for p in PROP_KEYS for s in STAT_NAMES]


N_FEATURES = len(PROP_KEYS) * len(STAT_NAMES)


if __name__ == "__main__":
    # Smoke test
    print(f"Elements known: {len(ELEMENT_PROPS)}")
    print(f"Properties: {PROP_KEYS}")
    print(f"Stats: {STAT_NAMES}")
    print(f"Total features per composition: {N_FEATURES}")
    print()
    for comp in [{"Fe": 80, "B": 20}, {"Au": 100}, {"Sn": 50, "Pb": 50}, {"Cu": 50, "Zr": 50}]:
        f = featurize(comp)
        print(f"{comp}: {len(f)} features, first 6: {[round(x, 2) for x in f[:6]]}")
