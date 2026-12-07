from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from core.weighting import get_weights_for_method
from core.topsis import calculate_topsis
from database.db import (
    init_db, get_counts, import_initial_dataset, get_criteria, create_criterion,
    update_criterion, delete_criterion, get_alternatives, upsert_alternative,
    delete_alternative, set_alternative_active, get_manual_weights,
    save_manual_weights, get_setting, set_setting, log_action, get_audit_logs,
    save_calculation, get_calculations, get_calculation, get_latest_calculation,
)

# -----------------------------------------------------------------------------
# App setup
# -----------------------------------------------------------------------------
st.set_page_config(
    # page_title="TOPSIS SPK | Decision Support System",
    page_title="SPK TOPSIS | Penguatan Mitigasi Bencana",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
#MainMenu {visibility: hidden !important;}
footer {visibility: hidden !important;}
.stApp {background: #0b1220; color: #e5edf8;}
[data-testid="stSidebar"] {background: #101a2b; border-right: 1px solid #26364e;}
[data-testid="stSidebar"] * {color: #dce7f5;}
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1550px;}
h1, h2, h3 {color: #f4f7fb;}
[data-testid="stMetric"] {background: #121c2e; border: 1px solid #26364e; padding: 14px 16px; border-radius: 12px;}
div[data-testid="stDataFrame"] {border: 1px solid #26364e; border-radius: 10px;}
.stButton > button {border-radius: 8px; font-weight: 600;}
.small-muted {color: #91a4bd; font-size: .9rem;}
.info-card {background: #121c2e; border: 1px solid #26364e; border-radius: 12px; padding: 15px 17px;}
hr {border-color: #26364e;}
</style>
""", unsafe_allow_html=True)

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "topsis.db"
SOURCE_XLSX = ROOT / "data" / "SPK METODE TOPSIS.xlsx"
init_db(DB_PATH)

METHODS = {
    "Manual (input pengambil keputusan)": "MANUAL",
    "CRITIC (pembobotan objektif)": "CRITIC",
    "Entropy (normalisasi linear N3)": "ENTROPY",
}
METHOD_LABELS = {v: k for k, v in METHODS.items()}
DEFAULT_MANUAL_WEIGHTS = {"C1": 0.25, "C2": 0.15, "C3": 0.25, "C4": 0.20, "C5": 0.15}


def audit(action: str, module: str, detail: str):
    log_action(DB_PATH, st.session_state.get("username", "Admin"), action, module, detail)


def records_to_df(records):
    return pd.DataFrame(records) if records else pd.DataFrame()


def show_df(data, **kwargs):
    if data is None:
        st.info("Belum ada data untuk ditampilkan.")
        return
    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    if df.empty:
        st.info("Belum ada data untuk ditampilkan.")
    else:
        st.dataframe(df, use_container_width=True, hide_index=True, **kwargs)


def to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
    return output.getvalue()


def load_initial_workbook():
    """Impor workbook baru dari sheet DATA saat database belum berisi data."""
    counts = get_counts(DB_PATH)
    if counts["all_alternatives"] > 0 or counts["criteria"] > 0 or not SOURCE_XLSX.exists():
        return
    try:
        raw = pd.read_excel(SOURCE_XLSX, sheet_name="DATA", header=None)
        criteria = []
        # Excel rows 11-15: code, name, attribute, description.
        for _, row in raw.iloc[10:15].iterrows():
            code, name, attribute = row.iloc[0], row.iloc[1], row.iloc[2]
            description = row.iloc[4] if len(row) > 4 else ""
            if pd.isna(code) or pd.isna(name):
                continue
            criteria.append({
                "code": str(code).strip(),
                "name": str(name).strip(),
                "attribute": str(attribute).strip().title(),
                "description": "" if pd.isna(description) else str(description).strip(),
            })
        alternatives = []
        # Excel row 20 is header; data begins at row 21 (zero-based index 20).
        for _, row in raw.iloc[20:].iterrows():
            if len(row) < 7 or pd.isna(row.iloc[0]) or pd.isna(row.iloc[1]):
                continue
            values = {}
            valid = True
            for idx in range(5):
                value = pd.to_numeric(row.iloc[idx + 2], errors="coerce")
                if pd.isna(value):
                    valid = False
                    break
                values[f"C{idx + 1}"] = float(value)
            if valid:
                alternatives.append({
                    "code": str(row.iloc[0]).strip(),
                    "name": str(row.iloc[1]).strip(),
                    "values": values,
                })
        import_initial_dataset(DB_PATH, criteria, alternatives, DEFAULT_MANUAL_WEIGHTS)
        log_action(DB_PATH, "system", "IMPORT DATA AWAL", "Data", 
                   f"Impor {len(alternatives)} alternatif dan {len(criteria)} kriteria dari sheet DATA.")
    except Exception as exc:
        st.error(f"Workbook awal belum berhasil diimpor: {exc}")


load_initial_workbook()

if "username" not in st.session_state:
    st.session_state.username = "Admin"

criteria = get_criteria(DB_PATH)
alternatives = get_alternatives(DB_PATH, active_only=True)
all_alternatives = get_alternatives(DB_PATH, active_only=False)
manual_weights = get_manual_weights(DB_PATH)
current_method = get_setting(DB_PATH, "weighting_method", "MANUAL")
criterion_codes = [c["code"] for c in criteria]


def get_current_weights():
    return get_weights_for_method(current_method, alternatives, criteria, manual_weights)


def make_weight_summary(weights, criteria_list=None):
    criteria_list = criteria_list or criteria
    rows = []
    for c in criteria_list:
        rows.append({
            "Kode": c["code"], "Kriteria": c["name"], "Atribut": c["attribute"],
            "Bobot": float(weights.get(c["code"], 0.0)),
            "Persentase": f"{float(weights.get(c['code'], 0.0))*100:.4f}%",
        })
    return pd.DataFrame(rows)


def page_heading(title, subtitle):
    st.title(title)
    st.markdown(f"<div class='small-muted'>{subtitle}</div>", unsafe_allow_html=True)


def render_weight_details(weight_details, criteria_list=None):
    criteria_list = criteria_list or criteria
    method = weight_details.get("method", "")
    st.subheader("Tahap Pembobotan Kriteria")
    st.caption("Bobot yang dihasilkan pada tahap ini akan digunakan oleh TOPSIS. Normalisasi pembobotan CRITIC/Entropy tidak menggantikan normalisasi vektor TOPSIS.")
    if method == "MANUAL":
        st.markdown("**Metode:** Manual — bobot ditentukan langsung oleh pengambil keputusan.")
        st.latex(r"\sum_{j=1}^{n} w_j = 1")
        show_df(make_weight_summary(weight_details.get("weights", {}), criteria_list))
        return

    formula = weight_details.get("formula", {})
    if method == "CRITIC":
        st.markdown("**Metode:** CRITIC (Criteria Importance Through Intercriteria Correlation).")
        st.markdown("Normalisasi CRITIC menggunakan Min-Max yang disesuaikan dengan atribut kriteria.")
        st.latex(r"n_{ij}=\frac{x_{ij}-\min(x_j)}{\max(x_j)-\min(x_j)} \quad \text{(Benefit)}")
        st.latex(r"n_{ij}=\frac{\max(x_j)-x_{ij}}{\max(x_j)-\min(x_j)} \quad \text{(Cost)}")
        st.markdown("**Matriks normalisasi CRITIC**")
        show_df(weight_details.get("normalized_matrix"))
        code_order = [c["code"] for c in criteria_list]
        summary = []
        for code in code_order:
            summary.append({
                "Kriteria": code,
                "Standar Deviasi (σ)": weight_details["standard_deviation"].get(code, 0),
                "Conflict (C)": weight_details["conflict"].get(code, 0),
                "Information Content (I)": weight_details["information_content"].get(code, 0),
                "Bobot (w)": weight_details["weights"].get(code, 0),
            })
        st.markdown("**Simpangan baku, conflict, information content, dan bobot**")
        show_df(pd.DataFrame(summary))
        st.latex(r"C_j=\sum_{k=1}^{n}(1-r_{jk})")
        st.latex(r"I_j=\sigma_j\times C_j \qquad w_j=\frac{I_j}{\sum_j I_j}")
        st.markdown("**Matriks korelasi Pearson**")
        corr = pd.DataFrame(weight_details.get("correlation_matrix", []))
        show_df(corr)
        if weight_details.get("equal_weight_fallback"):
            st.warning("Seluruh kriteria tidak memiliki informasi pembeda; sistem menggunakan bobot sama rata.")
    elif method == "ENTROPY":
        st.markdown("**Metode:** Entropy dengan normalisasi linear maksimum N3.")
        st.latex(r"n_{ij}=\frac{x_{ij}}{\max_i(x_{ij})} \quad \text{(Benefit)}")
        st.latex(r"n_{ij}=1-\frac{x_{ij}}{\max_i(x_{ij})} \quad \text{(Cost)}")
        st.markdown("**Matriks normalisasi linear N3**")
        show_df(weight_details.get("normalized_matrix"))
        st.markdown("**Jumlah nilai normalisasi setiap kriteria**")
        show_df(pd.DataFrame([weight_details.get("column_sums", {})]))
        st.markdown("**Matriks probabilitas (pᵢⱼ)**")
        show_df(weight_details.get("probability_matrix"))
        st.markdown("**Matriks ln(pᵢⱼ)** — untuk p = 0, nilai ln ditampilkan 0 sesuai konvensi yang ditetapkan.")
        show_df(weight_details.get("ln_probability_matrix"))
        st.markdown("**Matriks pᵢⱼ × ln(pᵢⱼ)**")
        show_df(weight_details.get("p_ln_p_matrix"))
        summary = []
        for c in criteria_list:
            code = c["code"]
            summary.append({
                "Kriteria": code,
                "Entropy (e)": weight_details["entropy"].get(code, 0),
                "Divergence (d=1-e)": weight_details["divergence"].get(code, 0),
                "Bobot (w)": weight_details["weights"].get(code, 0),
            })
        st.markdown("**Nilai entropy, divergence, dan bobot akhir**")
        show_df(pd.DataFrame(summary))
        st.latex(r"e_j=-\frac{1}{\ln(m)}\sum_{i=1}^{m}p_{ij}\ln(p_{ij})")
        st.latex(r"d_j=1-e_j \qquad w_j=\frac{d_j}{\sum_jd_j}")
        if weight_details.get("equal_weight_fallback"):
            st.warning("Seluruh kriteria tidak memiliki informasi pembeda; sistem menggunakan bobot sama rata.")


def render_topsis_details(topsis):
    st.subheader("Tahapan Perhitungan TOPSIS")
    st.caption("TOPSIS tetap menggunakan normalisasi vektor. Metode pembobotan hanya mengubah nilai bobot yang dimasukkan ke matriks ternormalisasi terbobot.")
    stages = [
        ("1. Matriks Keputusan (X)", "decision_matrix", "Data asli alternatif dan kriteria sebelum normalisasi."),
        ("2. Penyebut Normalisasi Vektor", "vector_denominators", "Akar jumlah kuadrat setiap kolom kriteria."),
        ("3. Matriks Ternormalisasi (R)", "normalized_matrix", "Setiap nilai dibagi dengan penyebut normalisasi pada kriterianya."),
        ("4. Matriks Ternormalisasi Terbobot (Y)", "weighted_matrix", "Nilai R dikalikan bobot yang dihasilkan metode pembobotan terpilih."),
        ("5. Solusi Ideal Positif (A⁺)", "ideal_positive", "Benefit: nilai maksimum; Cost: nilai minimum pada matriks Y."),
        ("6. Solusi Ideal Negatif (A⁻)", "ideal_negative", "Benefit: nilai minimum; Cost: nilai maksimum pada matriks Y."),
        ("7a. Komponen Kuadrat Jarak ke A⁺", "positive_distance_components", "Nilai (yᵢⱼ − yⱼ⁺)² untuk setiap alternatif dan kriteria."),
        ("7b. Komponen Kuadrat Jarak ke A⁻", "negative_distance_components", "Nilai (yᵢⱼ − yⱼ⁻)² untuk setiap alternatif dan kriteria."),
        ("7c. Jarak Solusi Ideal D⁺ dan D⁻", "distances", "Akar dari jumlah komponen kuadrat jarak ke solusi ideal."),
        ("8. Nilai Preferensi dan Ranking", "ranking", "Vᵢ = Dᵢ⁻ / (Dᵢ⁻ + Dᵢ⁺), kemudian diurutkan dari terbesar."),
    ]
    for title, key, desc in stages:
        with st.expander(title, expanded=(key == "ranking")):
            st.caption(desc)
            obj = topsis.get(key)
            if isinstance(obj, dict):
                show_df(pd.DataFrame([obj]))
            else:
                show_df(obj)


# -----------------------------------------------------------------------------
# Sidebar navigation
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("# 📊 SPK | TOPSIS")
    # st.caption("Decision Support System")
    st.caption(f"Penentuan Prioritas Penguatan Mitigasi Bencana Kabupaten/Kota di Indonesia")
    st.divider()
    st.session_state.username = st.text_input("Pengguna", value=st.session_state.username)
    if not st.session_state.username.strip():
        st.session_state.username = "Admin"
    page = st.radio("MENU UTAMA", [
        "Dashboard", "Input Data", "Konfigurasi SPK",
        "Proses Algoritma TOPSIS", "Hasil Ranking", "Log Audit",
    ])
    st.divider()
    st.caption(f"Alternatif aktif: {len(alternatives)}")
    st.caption(f"Kriteria aktif: {len(criteria)}")
    latest_meta = get_latest_calculation(DB_PATH)
    if latest_meta:
        st.caption(f"Perhitungan terakhir: #{latest_meta['id']}")
    else:
        st.caption("Belum ada perhitungan.")

# -----------------------------------------------------------------------------
# Dashboard
# -----------------------------------------------------------------------------
if page == "Dashboard":
    page_heading("Dashboard", "Ringkasan data, metode pembobotan aktif, dan hasil keputusan terbaru.")
    latest = get_latest_calculation(DB_PATH)
    counts = get_counts(DB_PATH)
    active_criteria = criteria
    k_benefit = sum(c["attribute"].lower() == "benefit" for c in active_criteria)
    k_cost = sum(c["attribute"].lower() == "cost" for c in active_criteria)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Alternatif Aktif", counts["alternatives"])
    c2.metric("Jumlah Kriteria", counts["criteria"])
    c3.metric("Kriteria Benefit", k_benefit)
    c4.metric("Kriteria Cost", k_cost)
    c5.metric("Metode Pembobotan", current_method)
    st.divider()
    if latest:
        calculation = get_calculation(DB_PATH, latest["id"])
        ranking = pd.DataFrame(calculation["snapshot"]["topsis"]["ranking"])
        left, right = st.columns([1.5, 1])
        with left:
            st.subheader("10 Alternatif dengan Preferensi Tertinggi")
            chart_data = ranking.head(10).sort_values("preference")
            fig = px.bar(chart_data, x="preference", y="name", orientation="h",
                         color="preference", color_continuous_scale="Blues",
                         labels={"preference": "Nilai Preferensi", "name": "Alternatif"})
            fig.update_layout(template="plotly_dark", height=420, coloraxis_showscale=False,
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.subheader("Perhitungan Terakhir")
            st.metric("Alternatif Diproses", len(ranking))
            st.metric("Peringkat Pertama", ranking.iloc[0]["name"] if len(ranking) else "-")
            st.metric("Preferensi Tertinggi", f"{ranking.iloc[0]['preference']:.6f}" if len(ranking) else "-")
            st.write(f"**ID:** #{latest['id']}")
            st.write(f"**Metode bobot:** {latest['weighting_method']}")
            st.write(f"**Waktu:** {latest['created_at']}")
        st.subheader("Ringkasan Bobot yang Digunakan")
        show_df(make_weight_summary(calculation["weights"]))
        st.subheader("Hasil Ranking Teratas")
        show_df(ranking.head(10).rename(columns={"rank": "Peringkat", "code": "Kode", "name": "Nama Alternatif",
                                                 "d_positive": "D+", "d_negative": "D-", "preference": "Nilai Preferensi"}))
    else:
        st.info("Belum ada hasil perhitungan. Lengkapi konfigurasi SPK, lalu jalankan proses TOPSIS.")
    if criteria:
        st.subheader("Komposisi Bobot Saat Ini")
        try:
            active_weights, _ = get_current_weights()
            weight_df = make_weight_summary(active_weights)
            fig = px.bar(weight_df, x="Bobot", y="Kriteria", orientation="h", color="Atribut",
                         color_discrete_map={"Benefit": "#3b82f6", "Cost": "#f59e0b"})
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        except Exception as exc:
            st.warning(f"Bobot belum dapat ditampilkan: {exc}")

# -----------------------------------------------------------------------------
# Input Data
# -----------------------------------------------------------------------------
elif page == "Input Data":
    page_heading("Input Data Alternatif", "Kelola alternatif dan nilai awal setiap kriteria yang menjadi input SPK.")
    if not criteria:
        st.warning("Buat kriteria terlebih dahulu pada menu Konfigurasi SPK.")
    with st.expander("➕ Tambah Alternatif", expanded=False):
        with st.form("add_alternative_form", clear_on_submit=True):
            col1, col2 = st.columns(2)
            code = col1.text_input("Kode alternatif", placeholder="Contoh: A140")
            name = col2.text_input("Nama alternatif", placeholder="Nama kabupaten/kota")
            values = {}
            cols = st.columns(min(3, max(1, len(criteria))))
            for idx, criterion in enumerate(criteria):
                with cols[idx % len(cols)]:
                    values[criterion["code"]] = st.number_input(
                        f"{criterion['code']} — {criterion['name']}", min_value=0.0, value=0.0,
                        step=1.0, key=f"new_{criterion['code']}")
            submitted = st.form_submit_button("Simpan Alternatif", type="primary")
            if submitted:
                if not code.strip() or not name.strip():
                    st.error("Kode dan nama alternatif wajib diisi.")
                elif not criteria:
                    st.error("Tambahkan kriteria terlebih dahulu.")
                elif code.strip() in {a["code"] for a in all_alternatives}:
                    st.error("Kode alternatif sudah ada. Gunakan bagian edit untuk mengubah data yang sudah terdaftar.")
                elif any(v < 0 for v in values.values()):
                    st.error("Nilai kriteria tidak boleh negatif.")
                else:
                    try:
                        upsert_alternative(DB_PATH, code.strip(), name.strip(), values)
                        audit("TAMBAH", "Input Data", f"Menambahkan {code.strip()} — {name.strip()}.")
                        st.success("Alternatif berhasil disimpan.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Data belum tersimpan: {exc}")

    st.subheader("Data Alternatif")
    query = st.text_input("Cari kode atau nama alternatif")
    show_inactive = st.toggle("Tampilkan alternatif nonaktif", value=False)
    table_rows = get_alternatives(DB_PATH, active_only=not show_inactive)
    table_df = pd.DataFrame(table_rows)
    if not table_df.empty:
        if query:
            mask = (table_df["code"].astype(str).str.contains(query, case=False, na=False) |
                    table_df["name"].astype(str).str.contains(query, case=False, na=False))
            table_df = table_df[mask]
        cols = ["code", "name"] + criterion_codes + ["active"]
        cols = [col for col in cols if col in table_df.columns]
        show_df(table_df[cols].rename(columns={"code": "Kode", "name": "Nama Alternatif", "active": "Aktif"}))
    else:
        st.info("Belum ada alternatif. Tambahkan data atau impor workbook/CSV.")

    if not table_df.empty:
        st.subheader("Ubah / Nonaktifkan / Hapus Alternatif")
        selected_code = st.selectbox("Pilih alternatif", table_df["code"].tolist(),
                                     format_func=lambda x: f"{x} — {table_df.loc[table_df.code == x, 'name'].iloc[0]}")
        row = table_df.loc[table_df["code"] == selected_code].iloc[0].to_dict()
        with st.form("edit_alternative_form"):
            new_name = st.text_input("Nama alternatif", value=str(row["name"]))
            updated_values = {}
            cols = st.columns(min(3, max(1, len(criteria))))
            for idx, criterion in enumerate(criteria):
                with cols[idx % len(cols)]:
                    updated_values[criterion["code"]] = st.number_input(
                        f"{criterion['code']} — {criterion['name']}", min_value=0.0,
                        value=float(row.get(criterion["code"], 0.0)), step=1.0,
                        key=f"edit_{selected_code}_{criterion['code']}")
            save_edit = st.form_submit_button("Simpan Perubahan", type="primary")
            if save_edit:
                try:
                    upsert_alternative(DB_PATH, selected_code, new_name.strip(), updated_values)
                    audit("UBAH", "Input Data", f"Mengubah data alternatif {selected_code}.")
                    st.success("Perubahan tersimpan.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Gagal menyimpan perubahan: {exc}")
        left, right = st.columns(2)
        if int(row.get("active", 1)) == 1:
            if left.button("Nonaktifkan Alternatif"):
                set_alternative_active(DB_PATH, selected_code, 0)
                audit("NONAKTIFKAN", "Input Data", f"Menonaktifkan alternatif {selected_code}.")
                st.rerun()
        else:
            if left.button("Aktifkan Alternatif"):
                set_alternative_active(DB_PATH, selected_code, 1)
                audit("AKTIFKAN", "Input Data", f"Mengaktifkan alternatif {selected_code}.")
                st.rerun()
        if right.button("Hapus Permanen", type="secondary"):
            delete_alternative(DB_PATH, selected_code)
            audit("HAPUS", "Input Data", f"Menghapus permanen alternatif {selected_code}.")
            st.rerun()

    st.divider()
    st.subheader("Impor dan Ekspor Data")
    uploaded = st.file_uploader("Impor Excel atau CSV", type=["xlsx", "xls", "csv"], key="data_import")
    if uploaded:
        try:
            if uploaded.name.lower().endswith(".csv"):
                imported = pd.read_csv(BytesIO(uploaded.getvalue()))
            else:
                imported = pd.read_excel(BytesIO(uploaded.getvalue()))
            normalized_columns = {}
            for col in imported.columns:
                raw_col = str(col).strip()
                low = raw_col.lower()
                if low in ("kode", "kode alternatif"):
                    normalized_columns[col] = "code"
                elif low in ("nama", "nama alternatif", "daerah"):
                    normalized_columns[col] = "name"
                else:
                    normalized_columns[col] = raw_col.upper()
            imported = imported.rename(columns=normalized_columns)
            required = {"code", "name", *criterion_codes}
            st.caption("Header wajib: code, name, dan kode kriteria (misalnya C1, C2, C3...).")
            show_df(imported.head(10))
            if st.button("Konfirmasi Impor Data"):
                if not required.issubset(set(imported.columns)):
                    st.error("Kolom file belum sesuai dengan kriteria aktif: " + ", ".join(sorted(required)))
                else:
                    clean_rows = []
                    for _, rec in imported.iterrows():
                        if pd.isna(rec["code"]) or pd.isna(rec["name"]):
                            continue
                        val_map = {}
                        for ccode in criterion_codes:
                            value = pd.to_numeric(rec[ccode], errors="coerce")
                            if pd.isna(value) or float(value) < 0:
                                raise ValueError(f"Nilai {ccode} pada {rec['code']} tidak valid.")
                            val_map[ccode] = float(value)
                        clean_rows.append((str(rec["code"]).strip(), str(rec["name"]).strip(), val_map))
                    for acode, aname, val_map in clean_rows:
                        upsert_alternative(DB_PATH, acode, aname, val_map)
                    audit("IMPORT", "Input Data", f"Mengimpor atau memperbarui {len(clean_rows)} alternatif.")
                    st.success(f"{len(clean_rows)} alternatif berhasil diimpor/diperbarui.")
                    st.rerun()
        except Exception as exc:
            st.error(f"File tidak dapat diimpor: {exc}")
    if not table_df.empty:
        export_df = table_df.drop(columns=["values_json"], errors="ignore")
        excel_bytes = to_excel_bytes({"Alternatif": export_df})
        st.download_button("⬇️ Download Data Alternatif (Excel)", excel_bytes,
                           "data_alternatif.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# -----------------------------------------------------------------------------
# Konfigurasi SPK
# -----------------------------------------------------------------------------
elif page == "Konfigurasi SPK":
    page_heading("Konfigurasi SPK", "Atur kriteria, atribut Benefit/Cost, metode pembobotan, dan bobot manual.")
    st.subheader("Alternatif yang Digunakan")
    st.info(f"Saat ini terdapat **{len(alternatives)} alternatif aktif**. Tambah, edit, nonaktifkan, atau hapus alternatif melalui menu Input Data.")

    st.divider()
    st.subheader("Kriteria dan Atribut")
    if criteria:
        show_df(pd.DataFrame([{"Kode": c["code"], "Nama Kriteria": c["name"],
                               "Atribut": c["attribute"], "Keterangan": c.get("description", "")} for c in criteria]))
    else:
        st.warning("Belum ada kriteria aktif.")

    with st.expander("Tambah Kriteria"):
        with st.form("create_criterion_form", clear_on_submit=True):
            new_code = st.text_input("Kode kriteria", placeholder="Contoh: C6").strip().upper()
            new_name = st.text_input("Nama kriteria")
            new_attr = st.selectbox("Atribut", ["Benefit", "Cost"])
            new_desc = st.text_area("Deskripsi kriteria")
            create_clicked = st.form_submit_button("Tambah Kriteria", type="primary")
            if create_clicked:
                if not new_code or not new_name.strip():
                    st.error("Kode dan nama kriteria wajib diisi.")
                else:
                    try:
                        create_criterion(DB_PATH, new_code, new_name.strip(), new_attr, new_desc.strip())
                        audit("TAMBAH KRITERIA", "Konfigurasi SPK", f"Menambahkan {new_code} — {new_name}.")
                        st.success("Kriteria berhasil ditambahkan.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Gagal menambah kriteria: {exc}")

    if criteria:
        with st.expander("Edit atau Hapus Kriteria"):
            selected_criterion = st.selectbox("Pilih kriteria", [c["code"] for c in criteria], key="criterion_edit_choice")
            selected = next(c for c in criteria if c["code"] == selected_criterion)
            with st.form("edit_criterion_form"):
                edit_name = st.text_input("Nama kriteria", value=selected["name"])
                edit_attr = st.selectbox("Atribut", ["Benefit", "Cost"],
                                         index=0 if selected["attribute"].lower() == "benefit" else 1)
                edit_desc = st.text_area("Deskripsi", value=selected.get("description", ""))
                edit_clicked = st.form_submit_button("Simpan Perubahan")
                if edit_clicked:
                    update_criterion(DB_PATH, selected_criterion, edit_name.strip(), edit_attr, edit_desc.strip())
                    audit("UBAH KRITERIA", "Konfigurasi SPK", f"Memperbarui kriteria {selected_criterion}.")
                    st.success("Kriteria diperbarui.")
                    st.rerun()
            if st.button("Hapus Kriteria Terpilih", key="delete_criterion_button"):
                delete_criterion(DB_PATH, selected_criterion)
                audit("HAPUS KRITERIA", "Konfigurasi SPK", f"Menghapus {selected_criterion} beserta nilai terkait.")
                st.warning("Kriteria dan seluruh nilai terkait pada alternatif telah dihapus.")
                st.rerun()

    st.divider()
    st.subheader("Metode Pembobotan")
    st.markdown("Pilih satu metode untuk menghasilkan bobot yang selanjutnya digunakan pada matriks ternormalisasi terbobot TOPSIS.")
    method_labels = list(METHODS.keys())
    selected_label = st.selectbox("Jenis pembobotan", method_labels,
                                  index=list(METHODS.values()).index(current_method) if current_method in METHODS.values() else 0)
    selected_method = METHODS[selected_label]
    st.caption({
        "MANUAL": "Bobot dimasukkan secara langsung oleh pengambil keputusan; total bobot wajib 1,00.",
        "CRITIC": "Bobot dihitung otomatis dengan normalisasi Min-Max, standar deviasi populasi, korelasi Pearson, dan information content.",
        "ENTROPY": "Bobot dihitung otomatis dengan normalisasi linear maksimum N3; ln(0) diperlakukan sebagai 0.",
    }[selected_method])
    if st.button("Simpan Metode Pembobotan", type="primary"):
        set_setting(DB_PATH, "weighting_method", selected_method)
        audit("UBAH METODE PEMBOBOTAN", "Konfigurasi SPK", f"Metode diubah menjadi {selected_method}.")
        st.success(f"Metode pembobotan aktif: {selected_method}.")
        st.rerun()

    st.divider()
    st.subheader("Bobot Manual")
    st.caption("Bobot manual tetap disimpan meskipun metode CRITIC atau Entropy sedang aktif. Bobot ini digunakan kembali saat metode Manual dipilih.")
    if criteria:
        with st.form("manual_weights_form"):
            entered = {}
            col_group = st.columns(min(3, len(criteria)))
            for idx, c in enumerate(criteria):
                with col_group[idx % len(col_group)]:
                    entered[c["code"]] = st.number_input(
                        f"{c['code']} — {c['name']}", min_value=0.0, max_value=1.0,
                        value=float(manual_weights.get(c["code"], 0.0)), step=0.01, format="%.6f",
                        key=f"manual_weight_{c['code']}")
            total_entered = sum(entered.values())
            st.write(f"**Total bobot manual: {total_entered:.6f} ({total_entered*100:.4f}%)**")
            save_manual_clicked = st.form_submit_button("Simpan Bobot Manual")
            if save_manual_clicked:
                if not np.isclose(total_entered, 1.0, atol=1e-6):
                    st.error("Total bobot manual harus sama dengan 1,00 (100%).")
                else:
                    save_manual_weights(DB_PATH, entered)
                    audit("UBAH BOBOT MANUAL", "Konfigurasi SPK", json.dumps(entered, ensure_ascii=False))
                    st.success("Bobot manual berhasil disimpan.")
                    st.rerun()

    st.divider()
    st.subheader("Pratinjau Bobot Berdasarkan Metode Aktif")
    try:
        preview_weights, preview_details = get_weights_for_method(selected_method, alternatives, criteria, manual_weights)
        show_df(make_weight_summary(preview_weights))
        if selected_method in ("CRITIC", "ENTROPY"):
            st.caption(f"Pratinjau dihitung dari {len(alternatives)} alternatif aktif dan {len(criteria)} kriteria aktif. Bobot akan dihitung ulang setiap proses TOPSIS dijalankan.")
    except Exception as exc:
        st.warning(f"Bobot belum dapat dihitung: {exc}")

    st.info("TOPSIS tetap memakai normalisasi vektor. Min-Max hanya digunakan untuk pembobotan CRITIC dan normalisasi N3 hanya digunakan untuk pembobotan Entropy.")

# -----------------------------------------------------------------------------
# Process TOPSIS
# -----------------------------------------------------------------------------
elif page == "Proses Algoritma TOPSIS":
    page_heading("Proses Algoritma TOPSIS", "Lihat proses pembobotan yang dipilih, lalu seluruh tahapan TOPSIS dari matriks keputusan sampai ranking.")
    current_method = get_setting(DB_PATH, "weighting_method", "MANUAL")
    manual_weights = get_manual_weights(DB_PATH)
    criteria = get_criteria(DB_PATH)
    alternatives = get_alternatives(DB_PATH, active_only=True)
    if not alternatives:
        st.warning("Belum ada alternatif aktif.")
    elif not criteria:
        st.warning("Belum ada kriteria aktif.")
    else:
        st.write(f"**Dataset:** {len(alternatives)} alternatif aktif × {len(criteria)} kriteria aktif.")
        st.write(f"**Metode pembobotan aktif:** {current_method}")
        if st.button("▶ Jalankan Pembobotan dan Perhitungan TOPSIS", type="primary"):
            try:
                used_weights, weight_details = get_weights_for_method(current_method, alternatives, criteria, manual_weights)
                topsis_result = calculate_topsis(alternatives, criteria, used_weights)
                snapshot = {
                    "weighting_method": current_method,
                    "criteria": criteria,
                    "alternatives": [{"code": a["code"], "name": a["name"],
                                      "values": {c["code"]: float(a.get(c["code"], 0.0)) for c in criteria}}
                                     for a in alternatives],
                    "manual_weights_at_calculation": manual_weights,
                    "weights": used_weights,
                    "weight_details": weight_details,
                    "topsis": topsis_result,
                }
                calc_id = save_calculation(DB_PATH, st.session_state.username, current_method,
                                           used_weights, snapshot)
                audit("HITUNG PEMBOBOTAN + TOPSIS", "Proses Algoritma TOPSIS",
                      f"Snapshot #{calc_id}; metode {current_method}; {len(alternatives)} alternatif.")
                st.session_state["last_calculation_id"] = calc_id
                st.success(f"Perhitungan selesai dan tersimpan sebagai snapshot #{calc_id}.")
            except Exception as exc:
                st.error(f"Perhitungan tidak dapat dilakukan: {exc}")

    history = get_calculations(DB_PATH, limit=100)
    if history:
        st.divider()
        history_options = {f"#{h['id']} | {h['created_at']} | {h['weighting_method']} | {h['created_by']}": h["id"] for h in history}
        default_key = next((k for k, v in history_options.items() if v == st.session_state.get("last_calculation_id")), list(history_options.keys())[0])
        chosen_key = st.selectbox("Buka snapshot perhitungan", list(history_options.keys()),
                                  index=list(history_options.keys()).index(default_key))
        calc = get_calculation(DB_PATH, history_options[chosen_key])
        snapshot = calc["snapshot"]
        st.caption(f"Snapshot #{calc['id']} dibuat {calc['created_at']} oleh {calc['created_by']}.")
        st.markdown("## A. Pembobotan Kriteria")
        render_weight_details(snapshot["weight_details"], snapshot["criteria"])
        st.divider()
        st.markdown("## B. Perhitungan TOPSIS")
        render_topsis_details(snapshot["topsis"])
        json_bytes = json.dumps(snapshot, ensure_ascii=False, indent=2).encode("utf-8")
        st.download_button("⬇️ Unduh Snapshot Perhitungan (JSON)", json_bytes,
                           f"snapshot_topsis_{calc['id']}.json", "application/json")

# -----------------------------------------------------------------------------
# Ranking result
# -----------------------------------------------------------------------------
elif page == "Hasil Ranking":
    page_heading("Hasil Ranking", "Hasil akhir TOPSIS dari setiap snapshot perhitungan yang tersimpan.")
    history = get_calculations(DB_PATH, limit=100)
    if not history:
        st.info("Belum ada hasil ranking. Jalankan proses TOPSIS terlebih dahulu.")
    else:
        option_map = {f"#{h['id']} | {h['created_at']} | {h['weighting_method']}": h["id"] for h in history}
        chosen = st.selectbox("Pilih hasil perhitungan", list(option_map.keys()))
        calc = get_calculation(DB_PATH, option_map[chosen])
        ranking = pd.DataFrame(calc["snapshot"]["topsis"]["ranking"])
        st.caption(f"Metode pembobotan: **{calc['weighting_method']}** | Pembuat: {calc['created_by']} | {calc['created_at']}")
        if not ranking.empty:
            m1, m2, m3 = st.columns(3)
            m1.metric("Alternatif", len(ranking))
            m2.metric("Prioritas Peringkat 1", ranking.iloc[0]["name"])
            m3.metric("Nilai Preferensi Tertinggi", f"{ranking.iloc[0]['preference']:.6f}")
            search = st.text_input("Cari kode atau nama alternatif")
            show_count = st.selectbox("Jumlah baris", ["Semua", "Top 5", "Top 10", "Top 20"], index=0)
            filtered = ranking.copy()
            if search:
                mask = (filtered["code"].str.contains(search, case=False, na=False) |
                        filtered["name"].str.contains(search, case=False, na=False))
                filtered = filtered[mask]
            if show_count != "Semua":
                filtered = filtered.head(int(show_count.split()[1]))
            show_df(filtered.rename(columns={"rank": "Peringkat", "code": "Kode", "name": "Nama Alternatif",
                                             "d_positive": "D+", "d_negative": "D-", "preference": "Nilai Preferensi"}))
            chart_data = ranking.head(15).sort_values("preference")
            fig = px.bar(chart_data, x="preference", y="name", orientation="h",
                         labels={"preference": "Nilai Preferensi", "name": "Alternatif"}, color="preference")
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
            csv = ranking.to_csv(index=False).encode("utf-8-sig")
            st.download_button("⬇️ Export Ranking CSV", csv, f"ranking_topsis_{calc['id']}.csv", "text/csv")
            xlsx = to_excel_bytes({
                "Ranking": ranking,
                "Bobot": pd.DataFrame([{"Kode": c["code"], "Kriteria": c["name"], "Atribut": c["attribute"],
                                       "Bobot": calc["weights"].get(c["code"], 0)} for c in calc["snapshot"]["criteria"]]),
            })
            st.download_button("⬇️ Export Ranking dan Bobot Excel", xlsx,
                               f"ranking_topsis_{calc['id']}.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            with st.expander("Detail alternatif terpilih"):
                selected_code = st.selectbox("Pilih alternatif", ranking["code"].tolist(), key="ranking_detail_select")
                alt = next(a for a in calc["snapshot"]["alternatives"] if a["code"] == selected_code)
                row = ranking.loc[ranking.code == selected_code].iloc[0].to_dict()
                st.write("**Data awal alternatif**")
                show_df(pd.DataFrame([{"Kriteria": c["code"], "Nama": c["name"], "Atribut": c["attribute"],
                                      "Nilai": alt["values"].get(c["code"], 0)} for c in calc["snapshot"]["criteria"]]))
                st.write("**Hasil akhir**")
                st.json(row)

# -----------------------------------------------------------------------------
# Audit log
# -----------------------------------------------------------------------------
elif page == "Log Audit":
    page_heading("Log Audit", "Catatan aktivitas pengguna pada aplikasi. Halaman ini tidak menyediakan fungsi edit atau hapus log.")
    logs = get_audit_logs(DB_PATH, limit=5000)
    if logs:
        df = pd.DataFrame(logs)
        search = st.text_input("Cari pengguna, aktivitas, modul, atau keterangan")
        if search:
            mask = df.astype(str).apply(lambda col: col.str.contains(search, case=False, na=False)).any(axis=1)
            df = df[mask]
        col1, col2 = st.columns(2)
        with col1:
            actions = ["Semua"] + sorted(df["action"].dropna().unique().tolist())
            action_filter = st.selectbox("Filter aktivitas", actions)
        with col2:
            users = ["Semua"] + sorted(df["username"].dropna().unique().tolist())
            user_filter = st.selectbox("Filter pengguna", users)
        if action_filter != "Semua":
            df = df[df["action"] == action_filter]
        if user_filter != "Semua":
            df = df[df["username"] == user_filter]
        display = df.rename(columns={"created_at": "Waktu", "username": "Pengguna", "action": "Aktivitas",
                                     "module": "Modul", "detail": "Keterangan", "id": "ID"})
        show_df(display)
        st.download_button("⬇️ Export Log Audit CSV", df.to_csv(index=False).encode("utf-8-sig"),
                           "log_audit.csv", "text/csv")
    else:
        st.info("Belum ada aktivitas yang tercatat.")

