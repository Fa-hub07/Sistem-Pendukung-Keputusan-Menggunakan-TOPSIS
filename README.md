# Sistem Pendukung Keputusan Penentuan Prioritas Penguatan Mitigasi Bencana Kabupaten/Kota di Indonesia Menggunakan Metode TOPSIS
# Nama: Muhammad Fadilah

Menu Aplikasi:
1. **Dashboard**                    — KPI, statistik alternatif/kriteria, metode bobot, dan ringkasan ranking.
2. **Input Data**                   — tambah, lihat, edit, nonaktifkan/aktifkan, hapus, impor, dan ekspor alternatif.
3. **Konfigurasi SPK**              — kelola kriteria, atribut Benefit/Cost, pilih metode pembobotan, serta atur bobot manual.
4. **Proses Algoritma TOPSIS**      — tampilkan detail pembobotan dan semua tahapan TOPSIS.
5. **Hasil Ranking**                — lihat hasil per snapshot, pencarian, grafik, ekspor CSV/Excel.
6. **Log Audit**                    — catatan aktivitas aplikasi yang tidak menyediakan edit/hapus dari UI.

## Metode pembobotan yang bisa digunakan
### 1. Manual (yang diinput oleh pengambil keputusan)
### 2. CRITIC
### 3. Entropy Weighting


## Struktur folder

```text
TOPSIS_SPK_Streamlit_v2/
├── app.py
├── core/
│   ├── weighting.py
│   └── topsis.py
├── database/
│   └── db.py
├── data/
│   ├── SPK METODE TOPSIS.xlsx
│   └── topsis.db   
├── .streamlit/
│   └── config.toml
└── requirements.txt
```


## Cara Menjalankannya
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
ada dataset sample yang digunakan beserta dengan perhitungan manualnya dalam file excel di folder /data