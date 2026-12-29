# Model Card — Sistem Peringatan Dini Kelulusan Siswa (Matematika)

## 1. Tujuan dan Ruang Lingkup Model
- **Nama Model:** `RandomForest (Regularized + Balanced)` (`n_estimators=200, max_depth=8, min_samples_split=10, min_samples_leaf=3, class_weight="balanced_subsample", max_features="sqrt", random_state=42`).
- **Tujuan:** Memprediksi risiko ketidaklulusan siswa (`Fail`, nilai akhir `G3 < 10`) sejak awal semester tanpa bergantung pada nilai ujian interim `G1` dan `G2`.
- **Ruang Lingkup:** Prototipe riset akademik dan alat bantu penyaringan (*screening*) dini pada konteks pembelajaran tingkat sekolah menengah; bukan penentu kelulusan otomatis.

## 2. Sumber, Lisensi, Karakteristik, dan Keterbatasan Data
- **Sumber & Lisensi:** UCI Machine Learning Repository — *Student Performance Dataset* (`student-mat.csv`), disusun oleh Paulo Cortez & Alice Silva (2008), lisensi **CC BY 4.0**.
- **Karakteristik:** 395 observasi siswa (265 `Pass` / `67,1%`, 130 `Fail` / `32,9%`), 30 fitur demografis, keluarga, sosial, dan kebiasaan belajar setelah membuang `G1` & `G2`. Tidak ada missing value (`0`) dan tidak ada duplikasi baris (`0`).
- **Keterbatasan Data:** Ukuran sampel tergolong kecil (`316` latih / `79` uji), berasal dari dua sekolah di Portugal pada periode 2005–2006, dan kehilangan prediktor nilai tugas/kuis awal semester setelah `G1`/`G2` dihapus.

## 3. Pengguna serta Konteks Penggunaan yang Dituju
- **Pengguna yang Dituju:** Guru mata pelajaran, wali kelas, dan konselor bimbingan belajar sekolah.
- **Konteks Penggunaan:** Digunakan di awal/pertengahan semester untuk memprioritaskan siapa yang perlu ditawarkan program pendampingan belajar, bimbingan akademik, atau komunikasi dini dengan orang tua/wali.

## 4. Model, Preprocessing, Validasi, dan Metrik yang Digunakan
- **Pipeline Preprocessing:** `ColumnTransformer` di dalam `Pipeline` scikit-learn (`SimpleImputer(median)` + `StandardScaler` untuk 13 fitur numerik; `SimpleImputer(most_frequent)` + `OneHotEncoder(drop="first", handle_unknown="ignore")` untuk 17 fitur kategorikal).
- **Validasi:** Pembagian awal berstrata `80/20` (`SEED=42`), seleksi model menggunakan `5-fold StratifiedKFold` hanya pada `X_train` (`316` sampel), lalu evaluasi final **satu kali** pada `X_test` (`79` sampel).
- **Metrik Utama:** `F1-macro = 0.6456 ± 0.0389` (5-fold CV) dan `0.6116` (hold-out test), serta metrik pendukung `Recall Fail = 0.4329` (CV) / `0.3846` (test) dan `Accuracy = 0.6835` (test).

## 5. Kelompok atau Kondisi yang Berisiko Dirugikan
- **Siswa gagal tanpa riwayat kegagalan lampau (`failures = 0`):** Pada analisis galat *out-of-fold*, `55` dari `61` (`90,2%`) siswa `Fail` dengan `failures=0` diprediksi `Pass` (*False Positive*), sehingga kelompok ini paling berisiko terlewat dari bantuan dini.
- **Siswa absensi tinggi namun tetap lulus (`absences >= 10`):** Segmen ini memiliki tingkat galat `43,9%` (`29/66`) karena adanya dukungan belajar eksternal yang tidak selalu terekam penuh.
- **Siswa *borderline* (`G3 = 10–11`):** Berisiko menerima label palsu gagal (*False Negative*: `33/212` atau `15,6%` di CV).

## 6. Batas Penggunaan dan Kondisi Ketika Model Tidak Boleh Digunakan
- **Batas Penggunaan:** Hanya berfungsi sebagai sinyal pendukung keputusan manusia (*human-in-the-loop*), bukan keputusan tunggal.
- **Larangan Penggunaan:**
  - **Dilarang** dipakai untuk menentukan kenaikan kelas, sanksi akademik, pemecatan/DO, atau penilaian akhir siswa secara otomatis.
  - **Dilarang** diterapkan langsung pada sekolah/kurikulum di luar konteks data asalnya tanpa pelatihan ulang dan validasi lokal.
  - **Dilarang** dipakai untuk membuat profil diskriminatif berbasis gender, status keluarga, atau pekerjaan orang tua.

## 7. Potensi Bias, Risiko Etika, Privasi, dan Penyalahgunaan
- **Bias Demografis/Sosial:** Fitur seperti pendidikan/pekerjaan orang tua (`Medu`, `Fedu`, `Mjob`, `Fjob`), alamat (`address`), dan internet (`internet`) berpotensi menciptakan bias sosial-ekonomi bila dijadikan label stigma terhadap siswa.
- **Privasi:** Data latih bersifat anonim, tetapi implementasi nyata di sekolah wajib melindungi data identitas siswa dan membatasi akses hanya pada guru/konselor berwenang.
- **Risiko Penyalahgunaan:** Jika label "berisiko gagal" disampaikan tanpa empati atau menimbulkan *self-fulfilling prophecy*, motivasi siswa justru dapat menurun.

## 8. Rencana Pemantauan serta Pembaruan Model
- **Pemantauan Berkala:** Lakukan audit per semester terhadap pergeseran distribusi fitur (*data drift*, misalnya pola `absences` atau akses belajar) dan pantau `Recall` kelas `Fail` serta rasio *false alarm* dari catatan intervensi konselor.
- **Pembaruan Model:** Latih ulang (*retraining*) setiap tahun ajaran baru dengan menggabungkan data sekolah lokal yang relevan serta menambahkan sinyal formatif awal semester (kehadiran pekan 1–4, nilai kuis awal non-leaky), disertai kalibrasi *decision threshold* sesuai kapasitas kuota bimbingan sekolah.
