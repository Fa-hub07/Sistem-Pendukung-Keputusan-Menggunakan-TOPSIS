from __future__ import annotations

import numpy as np
import pandas as pd


def _matrix(alternatives, criteria):
    if len(alternatives) < 2:
        raise ValueError("Metode pembobotan CRITIC/Entropy memerlukan minimal 2 alternatif aktif.")
    if not criteria:
        raise ValueError("Minimal harus ada satu kriteria aktif.")
    codes = [c["code"] for c in criteria]
    names = [a["name"] for a in alternatives]
    alt_codes = [a["code"] for a in alternatives]
    missing = [(a.get("code", "?"), code) for a in alternatives for code in codes
               if code not in a or a.get(code) is None]
    if missing:
        preview = ", ".join(f"{alt}/{crit}" for alt, crit in missing[:8])
        raise ValueError(f"Nilai kriteria belum lengkap (contoh: {preview}). Lengkapi semua nilai sebelum pembobotan.")
    X = np.asarray([[float(a[code]) for code in codes] for a in alternatives], dtype=float)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("Matriks data memiliki nilai kosong atau non-numerik.")
    if np.any(X < 0):
        raise ValueError("CRITIC dan Entropy N3 pada aplikasi ini mensyaratkan nilai data non-negatif.")
    return codes, names, alt_codes, X


def _records(matrix, alt_codes, names, codes):
    rows = []
    for i, row_values in enumerate(matrix):
        row = {"code": alt_codes[i], "name": names[i]}
        row.update({codes[j]: float(row_values[j]) for j in range(len(codes))})
        rows.append(row)
    return rows


def _normalized_records(matrix, alt_codes, names, codes):
    return _records(matrix, alt_codes, names, codes)


def calculate_critic(alternatives, criteria):
    """perhitungan bobot dengan CRITIC"""
    codes, names, alt_codes, X = _matrix(alternatives, criteria)
    m, n = X.shape
    mins = X.min(axis=0)
    maxs = X.max(axis=0)
    ranges = maxs - mins
    N = np.zeros_like(X, dtype=float)

    for j, criterion in enumerate(criteria):
        if np.isclose(ranges[j], 0.0):
            N[:, j] = 0.0
        elif str(criterion["attribute"]).lower() == "benefit":
            N[:, j] = (X[:, j] - mins[j]) / ranges[j]
        else:
            N[:, j] = (maxs[j] - X[:, j]) / ranges[j]

    
    std = np.std(N, axis=0, ddof=0)


    corr = np.eye(n, dtype=float)
    for j in range(n):
        for k in range(j + 1, n):
            if np.std(N[:, j]) <= 1e-15 or np.std(N[:, k]) <= 1e-15:
                r = 0.0
            else:
                r = float(np.corrcoef(N[:, j], N[:, k])[0, 1])
                if not np.isfinite(r):
                    r = 0.0
            corr[j, k] = corr[k, j] = r

    conflict = np.sum(1.0 - corr, axis=1)
    information = std * conflict
    total_information = float(information.sum())
    if total_information <= 1e-15:
        weights_array = np.full(n, 1.0 / n)
        fallback = True
    else:
        weights_array = information / total_information
        fallback = False

    weights = {codes[j]: float(weights_array[j]) for j in range(n)}
    details = {
        "method": "CRITIC",
        "normalization_name": "Min-Max (Benefit/Cost oriented)",
        "formula": {
            "benefit": "n_ij = (x_ij - min_j) / (max_j - min_j)",
            "cost": "n_ij = (max_j - x_ij) / (max_j - min_j)",
            "standard_deviation": "sigma_j = STDEV.P(n_1j, ..., n_mj)",
            "conflict": "C_j = sum_k(1 - r_jk)",
            "information": "I_j = sigma_j * C_j",
            "weight": "w_j = I_j / sum_j(I_j)",
        },
        "normalized_matrix": _normalized_records(N, alt_codes, names, codes),
        "minimum": {codes[j]: float(mins[j]) for j in range(n)},
        "maximum": {codes[j]: float(maxs[j]) for j in range(n)},
        "standard_deviation": {codes[j]: float(std[j]) for j in range(n)},
        "correlation_matrix": [
            {"criterion": codes[j], **{codes[k]: float(corr[j, k]) for k in range(n)}}
            for j in range(n)
        ],
        "conflict": {codes[j]: float(conflict[j]) for j in range(n)},
        "information_content": {codes[j]: float(information[j]) for j in range(n)},
        "total_information": total_information,
        "weights": weights,
        "equal_weight_fallback": fallback,
        "alternative_count": m,
    }
    return weights, details


def calculate_entropy(alternatives, criteria):
    """normalisasi bobot (ENTROPY) linear maksimum N3."""
    codes, names, alt_codes, X = _matrix(alternatives, criteria)
    m, n = X.shape
    if m < 2:
        raise ValueError("Entropy memerlukan minimal 2 alternatif aktif karena menggunakan ln(jumlah alternatif).")

    maxima = X.max(axis=0)
    N = np.zeros_like(X, dtype=float)
    for j, criterion in enumerate(criteria):
        if maxima[j] <= 1e-15:
            N[:, j] = 0.0
        elif str(criterion["attribute"]).lower() == "benefit":
            N[:, j] = X[:, j] / maxima[j]
        else:
            N[:, j] = 1.0 - (X[:, j] / maxima[j])
    # Batasi noise floating point pada rentang [0,1].
    N = np.clip(N, 0.0, 1.0)

    column_sums = N.sum(axis=0)
    P = np.divide(N, column_sums, out=np.zeros_like(N), where=column_sums > 1e-15)

    # Definisi kontinu: p*ln(p) = 0 ketika p = 0; ln(0) tidak dievaluasi.
    lnP = np.zeros_like(P)
    positive = P > 0
    lnP[positive] = np.log(P[positive])
    p_ln_p = np.zeros_like(P)
    p_ln_p[positive] = P[positive] * lnP[positive]

    k = 1.0 / np.log(float(m))
    entropies = -k * p_ln_p.sum(axis=0)
    # Kolom dengan jumlah normalisasi nol tidak memiliki informasi pembeda.
    entropies = np.where(column_sums > 1e-15, entropies, 1.0)
    entropies = np.clip(entropies, 0.0, 1.0)
    divergence = 1.0 - entropies
    total_divergence = float(divergence.sum())
    if total_divergence <= 1e-15:
        weights_array = np.full(n, 1.0 / n)
        fallback = True
    else:
        weights_array = divergence / total_divergence
        fallback = False

    weights = {codes[j]: float(weights_array[j]) for j in range(n)}
    details = {
        "method": "ENTROPY",
        "normalization_name": "Linear Max Normalization N3",
        "formula": {
            "benefit": "n_ij = x_ij / max_i(x_ij)",
            "cost": "n_ij = 1 - x_ij / max_i(x_ij)",
            "probability": "p_ij = n_ij / sum_i(n_ij)",
            "entropy": "e_j = -(1 / ln(m)) * sum_i(p_ij * ln(p_ij))",
            "zero_handling": "Jika p_ij = 0, ln(p_ij) ditetapkan 0 pada tabel dan p_ij*ln(p_ij) = 0.",
            "divergence": "d_j = 1 - e_j",
            "weight": "w_j = d_j / sum_j(d_j)",
        },
        "normalized_matrix": _records(N, alt_codes, names, codes),
        "maximum": {codes[j]: float(maxima[j]) for j in range(n)},
        "column_sums": {codes[j]: float(column_sums[j]) for j in range(n)},
        "probability_matrix": _records(P, alt_codes, names, codes),
        "ln_probability_matrix": _records(lnP, alt_codes, names, codes),
        "p_ln_p_matrix": _records(p_ln_p, alt_codes, names, codes),
        "normalization_constant": float(k),
        "entropy": {codes[j]: float(entropies[j]) for j in range(n)},
        "divergence": {codes[j]: float(divergence[j]) for j in range(n)},
        "total_divergence": total_divergence,
        "weights": weights,
        "equal_weight_fallback": fallback,
        "alternative_count": m,
    }
    return weights, details


def get_weights_for_method(method, alternatives, criteria, manual_weights):
    method = str(method).upper()
    codes = [c["code"] for c in criteria]
    if method == "MANUAL":
        values = {code: float(manual_weights.get(code, 0.0)) for code in codes}
        if any(v < 0 for v in values.values()):
            raise ValueError("Bobot manual tidak boleh negatif.")
        total = sum(values.values())
        if not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError(f"Total bobot manual harus 1,00 (saat ini {total:.8f}).")
        return values, {
            "method": "MANUAL",
            "formula": {"weight": "Bobot diinput langsung oleh pengambil keputusan."},
            "weights": values,
            "total_weight": total,
        }
    if method == "CRITIC":
        return calculate_critic(alternatives, criteria)
    if method == "ENTROPY":
        return calculate_entropy(alternatives, criteria)
    raise ValueError("Metode pembobotan tidak dikenal.")
