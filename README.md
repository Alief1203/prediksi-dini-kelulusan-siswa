# Paket Reproducibility UAS Individu Pembelajaran Mesin

**Judul Artikel:** Prediksi Dini Kelulusan Siswa Tanpa Kebocoran Nilai Interim: Perbandingan Model Klasik, Ensemble Berbasis Pohon, dan Jaringan Saraf Sederhana  
**Penulis:**
1. Muhammad Alief Rasyidin (`241730010`, `5 INF A`, `241730010.muhammadaliefrasyidin@uinbanten.ac.id`) — Universitas Islam Negeri Sultan Maulana Hasanuddin Banten
2. Ahmad Tabrani (`ahmad.tabrani@uinbanten.ac.id`) — Universitas Islam Negeri Sultan Maulana Hasanuddin Banten *(menunggu konfirmasi akhir sebelum submission OJS)*

**Target Jurnal:** *Informatik : Jurnal Ilmu Komputer* (Fakultas Ilmu Komputer, UPN Veteran Jakarta)  
- **P-ISSN:** `0216-4221` | **E-ISSN:** `2655-139X` | **Status:** **SINTA 4**  
- **URL OJS:** https://ejournal.upnvj.ac.id/informatik  
- **Status Naskah:** Siap submit (belum ada nomor manuskrip; bukti submission OJS akan dilampirkan setelah submission)
- **Daftar Pustaka:** 25 referensi terverifikasi format IEEE (termasuk DOI & literatur 1995–2023)
- **Eksperimen Tambahan:** Ablasi kebocoran data G1/G2 (`outputs/tables/hasil_g1g2.csv`)

---

## Struktur Folder

```text
241730010_Muhammad Alief Rasyidin_UAS_Pembelajaran_Mesin/
├── README.md
├── requirements.txt
├── data/raw/
│   ├── DATA_SOURCE.md
│   └── student-mat.csv
├── notebooks/
│   └── 241730010_Muhammad Alief Rasyidin_UAS_Pembelajaran_Mesin.ipynb
├── src/
│   ├── __init__.py
│   └── pipeline.py
├── outputs/
│   ├── figures/
│   │   ├── fig0_diagram_alur_penelitian.png
│   │   ├── fig1_perbandingan_model_cv.png
│   │   ├── fig2_confusion_matrix_test_final.png
│   │   ├── fig3_roc_pr_curve_oof.png
│   │   └── fig4_feature_importance_rf.png
│   └── tables/
│       ├── hasil_g1g2.csv
│       ├── tabel1_perbandingan_cv.csv
│       ├── tabel1b_skor_per_fold_cv5.csv
│       ├── tabel2_evaluasi_test_final.csv
│       ├── tabel3_threshold_oof.csv
│       ├── tabel4_analisis_kesalahan.csv
│       ├── tabel_tuning_top5.csv
│       ├── uas_extra_metrics.json
│       └── uas_verified_metrics.json
└── reports/
    ├── model_card.md
    ├── pernyataan_kontribusi_dan_ai.md
    └── info_dan_status_jurnal.md
```

## Cara Menjalankan Ulang (Reproducibility)

```bash
python -m pip install -r requirements.txt
jupyter notebook "notebooks/241730010_Muhammad Alief Rasyidin_UAS_Pembelajaran_Mesin.ipynb"
```

Notebook mengunci `SEED = 42`, membaca `data/raw/student-mat.csv`, dan menjalankan seluruh sel dari awal sampai akhir.

## Versi Lingkungan Terverifikasi
- Python: `3.12.10` (Windows-11-10.0.26300-SP0)
- numpy: `2.5.3`
- pandas: `3.0.6`
- scikit-learn: `1.9.1`
- matplotlib: `3.11.2`
- seaborn: `0.13.2`
- Random seed: `42`
