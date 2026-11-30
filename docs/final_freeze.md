# Freeze Model dan Eksperimen (W12)

Kelompok G01, Track E: Lexical vs Semantic

Tanggal freeze: 30 November 2026, tag Git `v1-freeze`

Dokumen ini mencatat konfigurasi akhir yang dibekukan. Semua pilihan dibuat dari data **validation**. Data FinalTest belum pernah dimuat atau dipakai. Versi mesin-terbacanya ada di `configs/final.yaml`.

## 1. Model final

| Peran | Model | Eksperimen | File config |
|---|---|---|---|
| Baseline non-personal | Popularity | E1 | `configs/e1_popularity.yaml` |
| Baseline collaborative | ALS (implicit, NumPy/SciPy) | E2-07 | `configs/e2_grid/e2_07_f64_r0.01_a10.yaml` |
| Representasi leksikal | TF-IDF CBF | E3-B | `configs/e3b_tfidf_20000.yaml` |
| Representasi semantik (track) | Sentence-Embedding CBF | E4-B | `configs/e4b_embedding_256.yaml` |

## 2. Hyperparameter final

| Model | Hyperparameter final |
|---|---|
| Popularity | Tidak ada. Item diurutkan menurut jumlah interaksi rating ≥ 4 di training |
| ALS | factors 64, reg 0,01, alpha 10, iterations 15 |
| TF-IDF CBF | max_features 20.000, ngram (1,1), min_df 2, max_df 0,5, sublinear_tf, stop words English |
| Embedding CBF | all-MiniLM-L6-v2 (384 dimensi), max_seq_length 256, batch_size 64 |
| TF-IDF dan Embedding | Teks item `content_text_basic`, profil user = rata-rata vektor item yang dirating ≥ 4 di training, skor = cosine similarity |

## 3. Seed

Seed **42** untuk semua run dan untuk paired bootstrap.

## 4. Protokol evaluasi

| Komponen | Nilai |
|---|---|
| Split | Split temporal resmi. Model dilatih di training, dipilih di validation warm |
| User yang dievaluasi | 11.659 user (`evaluable_users_validation_warm.csv`, punya riwayat training dan minimal satu item relevan) |
| Kandidat | 22.753 item warm (`candidate_items_warm.csv`), sama untuk semua model |
| Item relevan | Rating ≥ 4 di `interactions_validation_warm.csv` |
| Item yang sudah dilihat | Dikeluarkan dari rekomendasi |
| Panjang daftar | K = 10 (K = 20 dan 50 hanya sebagai analisis tambahan) |
| Metrik utama | NDCG@10, dengan Recall@10 sebagai penentu jika seri |
| Metrik tambahan | HitRate@10, MRR@10, Coverage@10, Jaccard@10 |
| Kelompok aktivitas | Rendah 1–4, sedang 5–9, tinggi ≥ 10 interaksi training |
| Uji signifikansi | Paired bootstrap tingkat user, 1.000 resample, seed 42, CI 95% |

## 5. Proses tuning

| Model | Metode | Nilai yang dicoba | Jumlah config |
|---|---|---|---|
| ALS | Grid search penuh | factors 32/64/128 × reg 0,01/0,1/1,0 × alpha 10/40, iterations 15 | 18 |
| TF-IDF | Tiga konfigurasi terpilih | max_features 5.000/20.000, ngram (1,1)/(1,2) | 3 |
| Embedding | Satu hyperparameter divariasikan | max_seq_length 128/256/512 | 3 |

TF-IDF dan Embedding sengaja diberi jumlah konfigurasi yang sama supaya perbandingan RQ1 adil. Aturan pemilihan (`scripts/select_best.py`): NDCG@10 tertinggi pada semua 11.659 user, hanya dari run yang dijalankan dari kode yang sudah di-commit (`git_dirty = false`). Hasil pemilihan tersimpan di `results/cp3_selection.json`.

Catatan: E2-07, E2-09, dan E2-11 hampir seri (NDCG@10 0,01245; 0,01242; 0,01241). E2-07 terpilih karena nilainya paling tinggi.

## 6. Hasil utama (validation, 11.659 user, K = 10)

| Model | Recall@10 | NDCG@10 | HitRate@10 | MRR@10 | Coverage@10 |
|---|---|---|---|---|---|
| Popularity (E1) | 0,0135 | 0,0092 | 0,0310 | 0,0130 | 0,0008 |
| ALS (E2-07) | 0,0200 | 0,0124 | 0,0396 | 0,0153 | 0,0421 |
| TF-IDF (E3-B) | 0,0127 | 0,0075 | 0,0214 | 0,0082 | 0,7122 |
| Embedding (E4-B) | 0,0087 | 0,0052 | 0,0149 | 0,0058 | 0,6221 |

Sumber: `results/runs.jsonl`, run dari commit 2b36c50 dengan `git_dirty = false`.

Paired bootstrap Embedding − TF-IDF (`results/bootstrap_E4-B_vs_E3-B.json`):

| Kelompok | Selisih NDCG@10 [CI 95%] | Selisih Recall@10 [CI 95%] |
|---|---|---|
| Semua (11.659) | −0,0023 [−0,0033; −0,0012] | −0,0041 [−0,0057; −0,0022] |
| Rendah (4.772) | −0,0012 [−0,0028; +0,0002] | −0,0029 [−0,0055; −0,0006] |
| Sedang (4.142) | −0,0039 [−0,0062; −0,0018] | −0,0058 [−0,0091; −0,0025] |
| Tinggi (2.745) | −0,0018 [−0,0039; +0,0001] | −0,0036 [−0,0068; −0,0004] |

## 7. Cara menjalankan ulang

Dari folder utama repo, dengan data kuliah di folder `MAIN DATA` dan `SUPPORTING_DATA` (data tidak di-commit):

```
pip install -r requirements.txt
python -m src.run --config configs/e1_popularity.yaml --subset 0
python -m src.run --config configs/e2_grid/e2_07_f64_r0.01_a10.yaml --subset 0
python -m src.run --config configs/e3b_tfidf_20000.yaml --subset 0
python -m src.run --config configs/e4b_embedding_256.yaml --subset 0
python scripts/summarize_runs.py
python scripts/run_bootstrap.py
```

## 8. Setelah freeze

1. Konfigurasi di atas tidak diubah lagi. Perubahan apa pun dibuat sebagai versi baru (`v2`) dengan alasan tertulis.
2. Eksplorasi bobot pembelian terbaru dan model bge-small (laporan W11 bagian G.2) **tidak** termasuk freeze. Hasilnya hanya untuk Discussion.
3. FinalTest hanya akan dijalankan sekali, untuk empat model di atas, tanpa tuning lagi.
