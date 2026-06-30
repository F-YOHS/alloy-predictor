"""
Parses merge.txt (TUHH/TORE NPG stress-strain data) and extracts:
- E (Young's modulus, GPa)
- sigma yield (MPa, 0.2% offset)
- sigma UTS (MPa, max stress)
- epsilon (% strain at max stress)
"""
import re
import json

PATH = r"Z:\AlloyPredictor\data\merge.txt"

def parse_samples(path):
    """Returns dict: {sample_name: {'X':[(strain,stress),...], 'Y':..., 'Z':...}}"""
    samples = {}
    current = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip()
            if not line.strip():
                continue
            # Sample header
            m = re.match(r"^(s\d+nm_l\d+nm_\d+)\s*$", line)
            if m:
                current = m.group(1)
                samples[current] = {"X": [], "Y": [], "Z": []}
                continue
            # Skip column header
            if "strain" in line.lower():
                continue
            # Data row: 6 numbers (strain_X, stress_X, strain_Y, stress_Y, strain_Z, stress_Z)
            nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line)
            if len(nums) >= 6 and current:
                try:
                    eX, sX, eY, sY, eZ, sZ = [float(x) for x in nums[:6]]
                    samples[current]["X"].append((eX, sX))
                    samples[current]["Y"].append((eY, sY))
                    samples[current]["Z"].append((eZ, sZ))
                except ValueError:
                    pass
    return samples


def calc_props(curve):
    """Extract E (MPa), sigma_y (MPa), sigma_uts (MPa), eps (%) from one direction."""
    if len(curve) < 5:
        return None
    # E - slope on first 5 points (linear region)
    e_init = curve[1:6]
    slopes = []
    for (s, st) in e_init:
        if s > 1e-7:
            slopes.append(st / s)
    E_MPa = sum(slopes) / len(slopes) if slopes else 0
    # UTS - max stress
    sigma_uts = max(st for _, st in curve)
    # Sigma yield - 0.2% offset (approx: stress at strain ≈ 0.002)
    sigma_y = None
    for (s, st) in curve:
        if s >= 0.002:
            sigma_y = st
            break
    if sigma_y is None:
        sigma_y = sigma_uts * 0.5
    # epsilon at peak stress, in %
    eps_peak = 0
    for (s, st) in curve:
        if st == sigma_uts:
            eps_peak = s * 100
            break
    return {"E_MPa": E_MPa, "sigma_y": sigma_y, "sigma_uts": sigma_uts, "eps_pct": eps_peak}


samples = parse_samples(PATH)
print(f"Parsed {len(samples)} samples")

# Group by size class (s200, s350, s400)
results = []
for name, dirs in samples.items():
    props_per_dir = {d: calc_props(dirs[d]) for d in ("X", "Y", "Z")}
    avg_E   = sum(p["E_MPa"]   for p in props_per_dir.values()) / 3
    avg_sy  = sum(p["sigma_y"] for p in props_per_dir.values()) / 3
    avg_uts = sum(p["sigma_uts"] for p in props_per_dir.values()) / 3
    avg_eps = sum(p["eps_pct"] for p in props_per_dir.values()) / 3
    results.append({
        "name": name,
        "E_MPa": avg_E, "E_GPa": avg_E / 1000,
        "sigma_y": avg_sy, "sigma_uts": avg_uts, "eps_pct": avg_eps
    })

# Group means by ligament size
groups = {}
for r in results:
    key = r["name"].rsplit("_", 1)[0]  # s200nm_l3600nm
    groups.setdefault(key, []).append(r)

print("\n=== Group means ===")
for key, items in groups.items():
    n = len(items)
    E   = sum(x["E_GPa"] for x in items) / n
    sy  = sum(x["sigma_y"] for x in items) / n
    uts = sum(x["sigma_uts"] for x in items) / n
    eps = sum(x["eps_pct"] for x in items) / n
    print(f"{key:30s} n={n}  E={E:.3f} GPa  sigma_y={sy:.2f} MPa  UTS={uts:.2f} MPa  eps={eps:.2f}%")

# Save to JSON
with open(r"Z:\AlloyPredictor\data\npg_extracted.json", "w") as f:
    json.dump({"per_sample": results, "groups": {k: [r for r in items] for k, items in groups.items()}}, f, indent=2)
print("\nSaved to npg_extracted.json")
