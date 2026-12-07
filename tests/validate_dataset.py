"""Sanity-check formulae against the uploaded workbook's DATA sheet.
Run from project root: python tests/validate_dataset.py
"""
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.weighting import calculate_critic, calculate_entropy
from core.topsis import calculate_topsis

file = Path(__file__).resolve().parents[1] / "data" / "SPK METODE TOPSIS.xlsx"
raw = pd.read_excel(file, sheet_name="DATA", header=None)
criteria = []
for _, row in raw.iloc[10:15].iterrows():
    if pd.isna(row.iloc[0]) or pd.isna(row.iloc[1]):
        continue
    criteria.append({"code": str(row.iloc[0]).strip(), "name": str(row.iloc[1]).strip(),
                     "attribute": str(row.iloc[2]).strip().title(),
                     "description": "" if pd.isna(row.iloc[4]) else str(row.iloc[4])})
alternatives = []
for _, row in raw.iloc[20:].iterrows():
    if len(row) < 7 or pd.isna(row.iloc[0]) or pd.isna(row.iloc[1]):
        continue
    alt = {"code": str(row.iloc[0]).strip(), "name": str(row.iloc[1]).strip()}
    for j in range(5):
        alt[f"C{j+1}"] = float(row.iloc[j+2])
    alternatives.append(alt)

critic_weights, _ = calculate_critic(alternatives, criteria)
entropy_weights, _ = calculate_entropy(alternatives, criteria)

expected_entropy = {
    "C1": 0.03144484581936356,
    "C2": 0.49359154059441923,
    "C3": 0.24662284095782120,
    "C4": 0.08715646007446086,
    "C5": 0.14118431255393513,
}
for code, expected in expected_entropy.items():
    assert abs(entropy_weights[code] - expected) < 1e-8, (code, entropy_weights[code], expected)

print(f"Alternatif: {len(alternatives)} | Kriteria: {len(criteria)}")
print("CRITIC weights (Min-Max cost corrected):", critic_weights)
print("Entropy weights (N3; match workbook):", entropy_weights)

manual_weights = {"C1": 0.25, "C2": 0.15, "C3": 0.25, "C4": 0.20, "C5": 0.15}
for method, weights in [("MANUAL", manual_weights), ("CRITIC", critic_weights), ("ENTROPY", entropy_weights)]:
    result = calculate_topsis(alternatives, criteria, weights)
    print(method, "TOP-1:", result["ranking"][0])

_, entropy_details = calculate_entropy(alternatives, criteria)
assert entropy_details["ln_probability_matrix"][0]["C5"] == 0.0
assert entropy_details["p_ln_p_matrix"][0]["C5"] == 0.0
print("Validation OK: N3 Entropy weights match workbook and zero-probability handling is safe.")
