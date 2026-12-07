# CP4: Hasil Final pada FinalTest (Track E, Kelompok G01)

Semua angka berasal dari `results/final/` (dibuat oleh `scripts/run_finaltest.py` dan `scripts/analyze_final.py`). FinalTest dijalankan **satu kali** pada empat model yang dibekukan di tag `v1-freeze` (`configs/final.yaml`). Tidak ada konfigurasi, kode model, atau protokol yang diubah setelah melihat hasil. Seed 42.

> Catatan: teks RQ1 dan RQ2 di bawah disimpulkan dari judul proyek dan `docs/design_decisions.md` (sama seperti W11). Ganti dengan rumusan resmi di manuskrip bila berbeda.
> RQ1: apakah representasi semantik (sentence embedding) lebih baik daripada leksikal (TF-IDF) pada CBF? RQ2: apakah jawabannya berbeda menurut keaktifan pengguna?

## 1. Protokol dan data FinalTest

Identik dengan validation: fit di `interactions_train.csv`, ranking atas 22.753 item warm, item training pengguna dikeluarkan, relevan = rating ≥ 4 di `interactions_test_warm.csv`. K = 5, 10, 20 (daftar disimpan sampai 50).

| Split | Interaksi | User | Item |
|---|---|---|---|
| Train | 427.957 | 54.483 | 22.753 (sparsity 99,965%) |
| Validation | 41.284 | 15.748 | 11.381 |
| FinalTest (semua) | 42.595 | 13.198 | 10.532 |
| FinalTest warm | 19.760 | 9.541 | 7.538 |
| **Dievaluasi** | 15.552 item relevan | **7.950 user** | 22.753 kandidat |

Rendah 3.560 / sedang 2.544 / tinggi 1.846 user. Median 1 item relevan per user (rata-rata 1,96).

Pemeriksaan leakage (`leakage_checks.json`): pasangan user-item test yang ada di train = 0, di validation = 0; timestamp test pertama setelah timestamp validation terakhir; kandidat identik dengan protokol validation; semua user evaluasi punya riwayat training.

## 2. Hasil utama (Tabel 1)

| Model | P@5 | R@5 | N@5 | P@10 | R@10 | N@10 | P@20 | R@20 | N@20 |
|---|---|---|---|---|---|---|---|---|---|
| Popularity | 0,0050 | 0,0111 | 0,0089 | 0,0034 | 0,0159 | 0,0103 | 0,0025 | 0,0228 | 0,0122 |
| ALS | 0,0037 | 0,0103 | 0,0078 | 0,0030 | 0,0163 | 0,0100 | 0,0024 | 0,0269 | 0,0130 |
| TF-IDF | 0,0018 | 0,0054 | 0,0037 | 0,0016 | 0,0091 | 0,0050 | 0,0014 | 0,0148 | 0,0067 |
| Embedding | 0,0013 | 0,0037 | 0,0026 | 0,0011 | 0,0062 | 0,0034 | 0,0009 | 0,0100 | 0,0045 |

Metrik lain pada K = 10 (`table1b_secondary_metrics.csv`): MAP 0,0063 / 0,0063 / 0,0031 / 0,0021; HitRate 0,0322 / 0,0289 / 0,0160 / 0,0108; MRR 0,0132 / 0,0113 / 0,0050 / 0,0035; Coverage 0,0008 / 0,0409 / 0,6512 / 0,5635 (urutan Popularity, ALS, TF-IDF, Embedding).

Validation vs FinalTest, NDCG@10 (Tabel 6): Popularity 0,0092 → 0,0103; ALS 0,0124 → 0,0100; TF-IDF 0,0075 → 0,0050; Embedding 0,0052 → 0,0034.

**Hal yang harus dilaporkan apa adanya:**
- Skor absolut sangat rendah. Hanya 1,1–3,2% user mendapat satu hit pada K = 10; 97–99% user tidak mendapat hit. Perbedaan model kecil dalam angka absolut.
- Urutan model **berubah** dari validation. ALS tidak lagi unggul atas Popularity: selisih NDCG@10 ALS − Popularity = −0,0003, CI 95% [−0,0023; +0,0017], tidak signifikan. Pada K = 20, ALS sedikit di atas Popularity pada Recall dan NDCG, tetapi selisihnya tidak diuji dan kecil. Popularity lebih tinggi pada P@5 dan HitRate@5.
- Baseline non-personal yang sederhana tetap kuat, dan kedua model CBF berada di bawahnya dengan selisih signifikan.

Paired bootstrap, selisih NDCG@10 (1.000 resample, seed 42, CI 95%), `bootstrap_final.json`:

| Pasangan (A − B) | Semua | Rendah | Sedang | Tinggi |
|---|---|---|---|---|
| ALS − Popularity | −0,0003 [−0,0023; 0,0017] ns | −0,0020 ns | +0,0015 ns | +0,0005 ns |
| ALS − TF-IDF | +0,0049 [0,0031; 0,0067] * | +0,0042 * | +0,0055 * | +0,0056 * |
| ALS − Embedding | +0,0065 [0,0049; 0,0084] * | +0,0048 * | +0,0076 * | +0,0083 * |
| TF-IDF − Popularity | −0,0052 [−0,0071; −0,0035] * | −0,0063 * | −0,0039 * | −0,0051 * |
| Embedding − Popularity | −0,0068 [−0,0086; −0,0052] * | −0,0069 * | −0,0061 * | −0,0077 * |
| **Embedding − TF-IDF** | **−0,0016 [−0,0028; −0,0005] \*** | −0,0006 [−0,0018; +0,0007] ns | −0,0022 [−0,0045; +0,0002] ns | −0,0027 [−0,0049; −0,0004] * |

(* = CI tidak memuat nol.)

## 3. Jawaban RQ

**RQ1 (semantik vs leksikal): Terjawab, jawabannya tidak.** Bukti: Tabel 1, Gambar 2, bootstrap di atas. Embedding lebih rendah daripada TF-IDF pada semua metrik dan semua K; selisih NDCG@10 −0,0016 [−0,0028; −0,0005], signifikan. Arah yang sama seperti di validation (−0,0023), dan rasio Embedding/TF-IDF pada Recall@10 hampir sama (0,69 di validation, 0,68 di FinalTest), jadi hasil ini stabil, bukan kebetulan satu split. Interpretasi (hipotesis, belum diuji): teks item di domain ini berisi banyak token spesifik (merek, model, nomor seri, ukuran) yang dipertahankan TF-IDF tetapi diperhalus oleh MiniLM dengan batas 256 token; Jaccard@10 antara kedua daftar hanya 0,16, jadi keduanya memang merekomendasikan item yang berbeda. Embedding juga paling "sempit": ILD@10 0,31 vs 0,38 untuk TF-IDF. Implikasi: pada setup ini (model umum tanpa fine-tuning, teks apa adanya, profil rata-rata) embedding semantik tidak otomatis menggantikan representasi leksikal; klaim itu hanya berlaku untuk model, teks, dan profil yang diuji.

**RQ2 (menurut keaktifan): Sebagian.** Bukti: Gambar 5, Tabel 5, bootstrap per kelompok. Embedding tidak pernah lebih baik dari TF-IDF pada kelompok mana pun. Selisihnya signifikan hanya pada kelompok tinggi (−0,0027 [−0,0049; −0,0004]); pada kelompok rendah (−0,0006) dan sedang (−0,0022) CI memuat nol. Jadi data mendukung "tidak ada kelompok di mana embedding unggul" dan "kesenjangan terbesar pada pengguna aktif", tetapi tidak cukup untuk mengatakan kesenjangan pada pengguna dengan riwayat sedikit benar-benar lebih kecil. Interpretasi yang masuk akal tetapi tidak diuji: rata-rata banyak item yang beragam dalam ruang padat membuat profil kurang tajam, sedangkan TF-IDF tetap mempertahankan istilah yang berulang.

**Pertanyaan pendamping, CBF vs baseline:** TF-IDF dan Embedding keduanya signifikan di bawah Popularity dan ALS pada K = 10 (Tabel di atas). Keunggulan CBF hanya pada Coverage@10 (0,65 dan 0,56 vs 0,0008 dan 0,04) dan Novelty@10 (14,8 dan 14,9 bit vs 8,4 dan 10,5 bit).

## 4. Failure analysis (Tabel 4, Gambar 3 dan 4)

Dikerjakan pada user tanpa hit di K = 10 (Popularity 7.694, ALS 7.720, TF-IDF 7.823, Embedding 7.864 dari 7.950). Kategori saling lepas, ditetapkan menurut urutan prioritas, menggunakan daftar Top-50. Sub-kategori = elemen ke-2 dari `categories` item.

| Kategori | Embedding | TF-IDF | ALS | Popularity |
|---|---|---|---|---|
| Near-miss (item relevan di rank 11–50) | 185 (2,4%) | 253 (3,2%) | 408 (5,3%) | 359 (4,7%) |
| Pergeseran sub-kategori (tidak ada item relevan di sub-kategori riwayat) | 2.091 (26,6%) | 2.087 (26,7%) | 2.023 (26,2%) | 1.973 (25,6%) |
| Target long-tail (semua item relevan ≤ 2 interaksi positif di train) | 282 (3,6%) | 285 (3,6%) | 298 (3,9%) | 298 (3,9%) |
| Riwayat sedikit (≤ 4 interaksi, bukan kategori di atas) | 2.025 (25,8%) | 1.995 (25,5%) | 1.923 (24,9%) | 1.941 (25,2%) |
| Lainnya (sub-kategori sama, di bawah rank 50) | 3.281 (41,7%) | 3.203 (40,9%) | 3.068 (39,7%) | 3.123 (40,6%) |

Akar penyebab dan catatan jujur:
1. **Distribusi kategori hampir sama di keempat model.** Artinya kategori ini lebih mencerminkan sifat data (satu item relevan per user, ruang 22.753 item) daripada kelemahan satu model. Satu-satunya perbedaan jelas: near-miss paling sedikit pada Embedding, karena ia memang paling jarang menempatkan item relevan di 50 teratas.
2. **Pergeseran sub-kategori (±26%)**: pembelian berikutnya berada di sub-kategori yang tidak pernah muncul di riwayat. CBF yang membangun profil dari riwayat tidak bisa menjangkaunya. Hal ini terlihat di Top-10: 95% (TF-IDF) dan 92% (Embedding) rekomendasi berada di sub-kategori yang sudah ada di riwayat, vs 77% (ALS) dan 67% (Popularity). Ini sekaligus menunjukkan CBF "terkurung" pada riwayat (filter bubble) tanpa keuntungan akurasi.
3. **Bias popularitas**: 99,6% item relevan punya setidaknya satu interaksi positif di train, median 19; hanya 8,6% item relevan punya ≤ 2. Popularity dan ALS tidak pernah menemukan item dengan ≤ 20 interaksi (Recall@10 = 0 pada kelompok itu), sedangkan model CBF menemukan sebagian kecil (Embedding 0,97% pada ≤ 2 interaksi vs TF-IDF 0,60%). Jumlah hit pada kelompok ini sangat kecil (kurang dari 15 item untuk Embedding), jadi ini indikasi, bukan bukti.
4. **Riwayat sedikit**: 45% user evaluasi punya 1–4 interaksi training; profil dari 1–2 item sangat berisik.
5. **Contoh visual** (`failure_examples.md`, Gambar 3 dan 4b): contoh sukses menunjukkan Embedding mengembalikan item sangat mirip (misalnya varian produk dari merek yang sama); contoh gagal menunjukkan Embedding terkunci pada merek atau tipe (mesin gitar Schaller) sementara item berikutnya (pedal efek) berbeda kategori. Contoh dipilih acak dengan seed 42 dari tiap kategori, bukan dipilih yang terbaik.

Catatan: data ini berbasis teks, bukan gambar. Istilah "visual similarity bias" pada instruksi CP4 diterjemahkan menjadi bias kemiripan teks/merek dalam satu sub-kategori; Figure 1 menunjukkan pipeline berbasis teks.

## 5. Efisiensi

Waktu fit (detik): Popularity 0,16, ALS 121, TF-IDF 3,3, Embedding 10,0 (embedding item sudah di-cache; encoding pertama kali 5–15 menit di CPU). Latensi rekomendasi per user (K = 50, ms): 0,01 / 0,42 / 1,60 / 0,41. Semua di CPU, satu mesin. Latensi diukur batch, bukan per request tunggal.

## 6. Limitations

- **Skor sangat rendah dan tanpa konteks ranking absolut.** Dengan sekitar 2 item relevan per user dan 22.753 kandidat, hit langka dan CI lebar; selisih kecil tidak dapat dibedakan (misalnya ALS vs Popularity).
- **Riwayat hanya dari train.** Protokol beku mengunci hanya `interactions_train.csv` sebagai riwayat dan data fit. 4.218 dari 7.950 user punya interaksi di validation yang tidak dipakai, baik sebagai riwayat maupun untuk melatih ulang model. Ini bisa merugikan semua model (terutama ALS dan CBF yang bergantung pada riwayat) dan kemungkinan menjelaskan penurunan dari validation. Mengubahnya setelah melihat hasil FinalTest tidak valid, jadi hanya dicatat sebagai keterbatasan dan arah kerja lanjutan (versi `v2` dengan alasan tertulis).
- **Warm-start saja.** 13.986 interaksi cold-item FinalTest tidak dievaluasi; klaim keunggulan CBF untuk cold-start tidak diuji di sini.
- **Cakupan model.** Satu model embedding (MiniLM-L6-v2, tanpa fine-tuning), satu field teks, profil rata-rata item positif; hanya max_seq_length yang divariasikan. Kesimpulan RQ1 tidak berlaku untuk model embedding lain (bge-small, BLaIR) yang tidak masuk freeze. ALS memakai pencarian grid, TF-IDF dan embedding masing-masing 3 konfigurasi.
- **Domain tunggal.** Amazon Musical Instruments; generalisasi ke domain lain belum diuji.
- **Kategori failure** ditetapkan dengan aturan prioritas dan sub-kategori level 2; kategori lain mungkin lebih informatif. Penjelasan penyebab di RQ1 dan RQ2 adalah hipotesis, belum ablation.
- **Metrik**: relevan = rating ≥ 4 pada item yang dibeli kemudian, bukan preferensi sebenarnya; item yang disukai tetapi tidak dibeli dihitung salah.
- **Etika/fairness**: Popularity dan ALS memusatkan rekomendasi pada sedikit item (Coverage@10 0,08% dan 4%), merugikan penjual kecil; CBF memberi eksposur lebih luas tetapi tidak lebih akurat.
- **Pernyataan reproduksibilitas**: `run_log.json` mencatat commit, hash config, dan seed; skrip `run_finaltest.py` dan `analyze_final.py` belum di-commit saat evaluasi dijalankan (hanya `src/` dan `configs/` yang dicek bersih).

## 7. Bahan untuk manuskrip v2

Draft v1 tidak ada di repo (diasumsikan di Overleaf), sehingga bagian berikut disiapkan sebagai teks yang bisa ditempel:

- **Abstract (angka utama):** "Pada FinalTest (7.950 pengguna, 22.753 item), NDCG@10 adalah 0,0103 (Popularity), 0,0100 (ALS), 0,0050 (TF-IDF CBF), dan 0,0034 (embedding CBF). Embedding signifikan lebih rendah daripada TF-IDF (selisih −0,0016, CI 95% [−0,0028; −0,0005]); keduanya lebih rendah daripada baseline non-personal, tetapi menjangkau 56–65% katalog dibanding 0,08–4%."
- **Methodology:** tidak ada perubahan; rujuk `docs/final_freeze.md`. Tambahkan K = 5/10/20, MAP, Precision, dan pembagian metrik utama.
- **Results & Discussion:** Tabel 1, 3, 4, 5 dan 6 (`results/final/tables/`), Gambar 1–5 (`results/final/figures/`, PNG 300 dpi + PDF), dan Bagian 3 di atas.
- **Limitations & Future Work:** Bagian 6; kerja lanjutan: refit dengan train + validation sebagai `v2`, model embedding fine-tuned atau domain-specific, profil berbobot/terbaru, hibrida CBF + ALS, evaluasi cold-item.
- **Conclusion:** hipotesis "semantik > leksikal" tidak didukung pada setup ini; baseline sederhana sangat sulit dikalahkan pada data yang sangat jarang ini.

## 8. Peta berkas

| Deliverable CP4 | Lokasi |
|---|---|
| Config dan seed | `configs/final.yaml`, `docs/final_freeze.md`, `results/final/run_log.json` |
| Prediksi (user_id, item_id, score, rank; Top-50) | `results/final/predictions_<model>.csv` |
| Metrik per user | `results/final/per_user_<model>.csv` |
| Tabel | `results/final/tables/` |
| Figur | `results/final/figures/` |
| Failure analysis | `results/final/failure_diagnostics.json`, `failure_examples.md`, `tables/table4_failure_analysis.csv` |
| Kode | `scripts/run_finaltest.py`, `scripts/analyze_final.py` |
