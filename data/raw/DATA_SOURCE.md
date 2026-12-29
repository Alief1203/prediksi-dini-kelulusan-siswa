# Sumber Data: Student Performance Dataset

- **Nama Dataset:** Student Performance (Mathematics subset: `student-mat.csv`)
- **Penulis & Tahun:** Paulo Cortez dan Alice Silva (2008), University of Minho, Portugal
- **Repositori Resmi:** UCI Machine Learning Repository (ID: 320) — https://archive.ics.uci.edu/dataset/320/student+performance
- **DOI:** `10.24432/C5TG7T`
- **Lisensi:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Ukuran & Karakteristik:** 395 baris (siswa), 33 kolom asli (`G1`, `G2`, dan `G3` adalah nilai periode 1, 2, dan akhir). Pada proyek ini, `G1` dan `G2` dihapus untuk mencegah *target leakage*, menyisakan 30 fitur prediktor dan target biner `pass_fail = 1` jika `G3 >= 10`, else `0`.
- **Etika & Privasi:** Dataset sudah dianonimkan secara resmi oleh penyedia (tidak memuat nama siswa, NIK, nomor telepon, alamat rinci, atau kredensial pribadi apa pun).

## Petunjuk Memperoleh Data Secara Mandiri

Apabila berkas `student-mat.csv` tidak disertakan atau ingin diunduh ulang langsung dari sumber resmi:
1. Buka tautan resmi UCI: https://archive.ics.uci.edu/dataset/320/student+performance
2. Unduh arsip `student+performance.zip` lalu ekstrak berkas `student.zip` di dalamnya.
3. Salin berkas `student-mat.csv` ke folder `data/raw/student-mat.csv` pada proyek ini.
4. Pastikan pemisah kolom adalah titik koma (`sep=";"`).
