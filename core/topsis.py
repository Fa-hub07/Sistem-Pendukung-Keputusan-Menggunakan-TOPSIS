from __future__ import annotations
import numpy as np


def _records(M, alternatives, criteria):
    codes = [c["code"] for c in criteria]
    rows = []
    for i, a in enumerate(alternatives):
        row = {"code": a["code"], "name": a["name"]}
        row.update({codes[j]: float(M[i, j]) for j in range(len(codes))})
        rows.append(row)
    return rows


def calculate_topsis(alternatives, criteria, weights):
    if len(alternatives) == 0 or len(criteria) == 0:
        raise ValueError("Alternatif dan kriteria harus tersedia sebelum TOPSIS dijalankan.")
    codes = [c["code"] for c in criteria]
    attrs = [str(c["attribute"]).lower() for c in criteria]
    if any(a not in ("benefit", "cost") for a in attrs):
        raise ValueError("Atribut kriteria hanya boleh Benefit atau Cost.")
    w = np.asarray([float(weights.get(code, 0.0)) for code in codes], dtype=float)
    if np.any(w < 0) or not np.isclose(w.sum(), 1.0, atol=1e-6):
        raise ValueError("Bobot TOPSIS harus non-negatif dan totalnya 1,00.")

    missing = [(a.get("code", "?"), code) for a in alternatives for code in codes
               if code not in a or a.get(code) is None]
    if missing:
        preview = ", ".join(f"{alt}/{crit}" for alt, crit in missing[:8])
        raise ValueError(f"Nilai kriteria belum lengkap (contoh: {preview}). Lengkapi semua nilai sebelum TOPSIS.")
    X = np.asarray([[float(a[code]) for code in codes] for a in alternatives], dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Data alternatif mengandung nilai kosong atau non-numerik.")
    if np.any(X < 0):
        raise ValueError("Normalisasi vektor pada implementasi ini mensyaratkan nilai non-negatif.")

    denom = np.sqrt(np.sum(X ** 2, axis=0))
    R = np.divide(X, denom, out=np.zeros_like(X), where=denom > 0)
    Y = R * w

    ideal_positive = np.zeros(len(codes), dtype=float)
    ideal_negative = np.zeros(len(codes), dtype=float)
    for j, attr in enumerate(attrs):
        if attr == "benefit":
            ideal_positive[j] = np.max(Y[:, j])
            ideal_negative[j] = np.min(Y[:, j])
        else:
            ideal_positive[j] = np.min(Y[:, j])
            ideal_negative[j] = np.max(Y[:, j])

    diff_pos_sq = (Y - ideal_positive) ** 2
    diff_neg_sq = (Y - ideal_negative) ** 2
    d_pos = np.sqrt(np.sum(diff_pos_sq, axis=1))
    d_neg = np.sqrt(np.sum(diff_neg_sq, axis=1))
    divisor = d_pos + d_neg
    preference = np.divide(d_neg, divisor, out=np.zeros_like(d_neg), where=divisor > 0)
    order = np.argsort(-preference, kind="stable")

    distances = []
    for i, alt in enumerate(alternatives):
        row = {"code": alt["code"], "name": alt["name"],
               "d_positive": float(d_pos[i]), "d_negative": float(d_neg[i]),
               "d_positive_squared_sum": float(np.sum(diff_pos_sq[i])),
               "d_negative_squared_sum": float(np.sum(diff_neg_sq[i]))}
        distances.append(row)

    ranking = []
    for rank, i in enumerate(order, 1):
        ranking.append({"rank": int(rank), "code": alternatives[i]["code"],
                        "name": alternatives[i]["name"], "d_positive": float(d_pos[i]),
                        "d_negative": float(d_neg[i]), "preference": float(preference[i])})

    return {
        "formula": {
            "normalization": "r_ij = x_ij / sqrt(sum_i(x_ij^2))",
            "weighted_matrix": "y_ij = w_j * r_ij",
            "positive_ideal": "Benefit: max(y_ij); Cost: min(y_ij)",
            "negative_ideal": "Benefit: min(y_ij); Cost: max(y_ij)",
            "positive_distance": "D_i+ = sqrt(sum_j((y_ij - y_j+)^2))",
            "negative_distance": "D_i- = sqrt(sum_j((y_ij - y_j-)^2))",
            "preference": "V_i = D_i- / (D_i- + D_i+)",
        },
        "decision_matrix": _records(X, alternatives, criteria),
        "vector_denominators": {codes[j]: float(denom[j]) for j in range(len(codes))},
        "normalized_matrix": _records(R, alternatives, criteria),
        "weighted_matrix": _records(Y, alternatives, criteria),
        "ideal_positive": {codes[j]: float(ideal_positive[j]) for j in range(len(codes))},
        "ideal_negative": {codes[j]: float(ideal_negative[j]) for j in range(len(codes))},
        "positive_distance_components": _records(diff_pos_sq, alternatives, criteria),
        "negative_distance_components": _records(diff_neg_sq, alternatives, criteria),
        "distances": distances,
        "ranking": ranking,
    }
