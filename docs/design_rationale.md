# Justifikasi Desain dan Hyperparameter

Kelompok G01, Track E: Lexical vs Semantic
Disusun 5 Desember 2026. Dokumen ini **tidak mengubah konfigurasi apa pun**; ia hanya menuliskan alasan pilihan yang sudah dibekukan di `v1-freeze` (30 November 2026). Dokumen ini melengkapi `docs/design_decisions.md` dan `docs/search_space.md` dengan alasan setiap pilihan dan rujukannya. Semua angka hasil berasal dari `results/tables/all_configs_k10.csv` dan `results/cp3_selection.json` (validation, 11.659 user, K = 10).

---

## 1. Ringkasan

| Pertanyaan | Jawaban singkat |
|---|---|
| Apakah pengaturan awal CP2 punya alasan? | Ya. Setiap nilai awal diambil dari makalah asli metode atau dokumentasi resmi model/library (bagian 2) |
| Apakah perlu membandingkan "pakai MiniLM vs tidak"? | Perbandingan itu **sudah menjadi eksperimen utama**: TF-IDF (tanpa encoder) vs Embedding MiniLM (E3 vs E4, RQ1) |
| Apakah perlu mencoba model embedding lain? | Tidak diwajibkan modul. Karena hanya MiniLM yang diuji, kesimpulan RQ1 berlaku untuk MiniLM; encoder lain dicatat sebagai keterbatasan dan penelitian lanjutan (bagian 3) |
| Apakah hyperparameter dipilih lewat eksperimen? | Ya. 18 config ALS, 3 TF-IDF, 3 Embedding dijalankan di validation, lalu dipilih NDCG@10 tertinggi (bagian 4) |
| Kenapa TF-IDF memvariasikan jumlah kata dan bigram, dan Embedding memvariasikan panjang token? | Karena dua hal itu yang paling mungkin mengubah apa yang "dilihat" masing-masing representasi dari teks produk (bagian 5) |

---

## 2. Pengaturan Awal CP2 dan Alasannya

Pengaturan awal dipakai untuk prototipe CP2 (1.000 user) sebelum search space CP3 ditetapkan.

| Model | Parameter | Nilai awal | Alasan | Rujukan |
|---|---|---|---|---|
| Semua | Relevan / positif | rating ≥ 4 | Aturan proyek; 85,9% rating training bernilai 4–5 | Spesifikasi proyek |
| Popularity | Skor | Jumlah interaksi positif di training | Baseline non-personal standar, wajib di proyek | Spesifikasi proyek; Dacrema dkk. 2019 |
| ALS | Model | Implicit ALS (confidence-weighted) | Data berupa sinyal suka/tidak, bukan prediksi rating | Hu dkk. 2008 |
| ALS | factors | 64 | Nilai tengah yang umum; cukup untuk 22.753 item tanpa terlalu lambat di CPU | Hu dkk. 2008; Rendle dkk. 2022 |
| ALS | reg (λ) | 0,1 | Nilai menengah; diuji ±10× di CP3 | Hu dkk. 2008 |
| ALS | alpha | 10 | Bobot confidence c = 1 + α·r. Hu dkk. melaporkan α sekitar 40 bekerja baik pada data TV; karena data kita jauh lebih jarang, mulai dari 10 lalu diuji 10 vs 40 | Hu dkk. 2008 |
| ALS | iterasi | 15 | Jumlah iterasi yang umum dipakai untuk ALS; tidak divariasikan agar waktu jalan wajar | – |
| TF-IDF | Teks | `content_text_basic` | Satu-satunya field yang dipakai **juga** oleh Embedding, sehingga perbandingan terkontrol | Spesifikasi proyek (Track E) |
| TF-IDF | ngram | (1,1) | Representasi leksikal paling dasar | Salton & Buckley 1988 |
| TF-IDF | min_df | 2 | Membuang kata yang muncul di 1 produk saja (salah ketik, kode unik) | Manning dkk. 2008 |
| TF-IDF | max_df | 0,5 | Membuang kata yang muncul di >50% produk karena tidak membedakan | Manning dkk. 2008 |
| TF-IDF | sublinear_tf | true | Kata berulang tidak dihitung berlipat (1 + log tf) | Manning dkk. 2008, bag. 6.4.1 |
| TF-IDF | stop words | English | Kata fungsi ("the", "and") tidak membawa isi produk | Pedregosa dkk. 2011 (scikit-learn) |
| TF-IDF | max_features | tanpa batas (26.547 kata) | Titik awal sebelum ukuran kosakata diuji | – |
| Embedding | Model | all-MiniLM-L6-v2 | Lihat bagian 3 | Reimers & Gurevych 2019; Wang dkk. 2020 |
| Embedding | max_seq_length | 256 | Batas bawaan model menurut model card | Model card all-MiniLM-L6-v2 |
| CBF (keduanya) | Profil user | Rata-rata vektor item positif, lalu L2 | Aturan profil CBF klasik; sama untuk TF-IDF dan Embedding | Lops dkk. 2011 |
| CBF (keduanya) | Skor | Cosine similarity | Tidak terpengaruh panjang teks; standar untuk kedua representasi | Lops dkk. 2011; Reimers & Gurevych 2019 |
| Semua | Seed | 42 | Agar hasil acak dapat diulang | – |

---

## 3. Pemilihan MiniLM

### 3.1 Kenapa MiniLM sebagai model track utama

Modul hanya mewajibkan *sentence embedding*; model spesifiknya pilihan kelompok.

| No | Alasan | Rujukan |
|---|---|---|
| 1 | Dibuat khusus untuk embedding kalimat (kalimat bermakna mirip → vektor mirip) | Reimers & Gurevych 2019 |
| 2 | Kecil (6 lapisan, 384 dimensi), cukup cepat di CPU untuk 22.753 item | Wang dkk. 2020 |
| 3 | Model bawaan yang paling banyak dipakai di `sentence-transformers`, mudah direproduksi | Reimers & Gurevych 2019 |
| 4 | Dipilih **sebelum** hasil dilihat (CP2), sehingga bukan hasil cherry-picking | `docs/design_decisions.md` |

### 3.2 Apakah perlu perbandingan "pakai MiniLM vs tidak"?

Sudah ada. Pertanyaan RQ1 justru adalah perbandingan itu:

| Kondisi | Eksperimen | Representasi |
|---|---|---|
| Tanpa encoder bahasa | E3 (TF-IDF) | Bobot kata |
| Dengan encoder MiniLM | E4 (Embedding) | 384 angka makna |

Semua komponen lain (teks, profil, skor, kandidat) sama, sehingga selisihnya murni efek representasi.

### 3.3 Encoder lain: keterbatasan, bukan bagian eksperimen

Hanya MiniLM yang diuji secara resmi. Karena itu kesimpulan "embedding tidak lebih baik dari TF-IDF" berlaku untuk MiniLM dengan pengaturan ini, belum untuk semua sentence embedding. Alasan ini penting ditulis:

1. Peringkat model embedding berbeda-beda antar tugas; tidak ada satu model yang terbaik di semua tugas (Muennighoff dkk. 2023, MTEB).
2. Encoder teks tidak otomatis mengungguli representasi lain untuk rekomendasi (Yuan dkk. 2023).
3. Penulis dataset melatih encoder khusus produk, BLaIR, yang dilaporkan menghasilkan representasi item lebih baik (Hou dkk. 2024).

Encoder lain tidak ditambahkan setelah FinalTest dibuka, karena menambah model setelah melihat hasil test melanggar aturan proyek. Menguji encoder umum yang lebih besar dan encoder khusus produk seperti BLaIR dicatat sebagai penelitian lanjutan.

### 3.4 Hipotesis

| Hipotesis | Isi | Validation | FinalTest |
|---|---|---|---|
| H1 (RQ1) | Embedding MiniLM mendapat NDCG@10 sedikit lebih tinggi dari TF-IDF | Ditolak (lebih rendah, signifikan) | Ditolak (lebih rendah, signifikan) |
| H2 (RQ2) | Keunggulan embedding terbesar untuk user aktivitas rendah | Ditolak sebagian (tidak unggul; selisih terkecil di user rendah) | Lihat `docs/cp4_final_results.md` |

---

## 4. Hyperparameter: Nilai yang Dicoba, Alasan, dan Bukti Pemilihan

Semua config dijalankan di validation pada 11.659 user. Pemenang dipilih otomatis oleh `scripts/select_best.py`: NDCG@10 tertinggi, Recall@10 jika seri, hanya dari run dengan `git_dirty = false`.

### 4.1 ALS (grid penuh, 18 config)

| Hyperparameter | Nilai dicoba | Alasan rentang |
|---|---|---|
| factors | 32, 64, 128 | Kecil, sedang, besar (kelipatan 2) di sekitar nilai awal 64 |
| reg (λ) | 0,01; 0,1; 1,0 | Skala logaritmik, ±10× dari nilai awal. Rendle dkk. 2022 menunjukkan iALS baru kompetitif bila regularisasi dan dimensi di-tuning dengan benar |
| alpha | 10, 40 | Nilai awal kita (10) dan nilai yang dilaporkan Hu dkk. 2008 (40) |
| iterations | 15 (tetap) | Tidak divariasikan agar waktu jalan wajar; bukan fokus penelitian |

Hasil: NDCG@10 berkisar 0,01161–0,01245 (selisih sekitar 7%). Terpilih **E2-07** (64, 0,01, 10). Tiga teratas semuanya factors 64 dan alpha 10. Semua config factors 32 ada di peringkat bawah; alpha 10 konsisten lebih baik daripada 40 untuk factors 32 dan 64.

Kenapa ALS diberi 18 config sedangkan CBF hanya 3: ALS adalah baseline. Memberi baseline tuning yang cukup mencegah perbandingan yang tidak adil terhadap baseline lemah (Dacrema dkk. 2019; Rendle dkk. 2022).

### 4.2 TF-IDF (3 config)

| Config | ngram | max_features | NDCG@10 | Recall@10 |
|---|---|---|---|---|
| E3 (awal CP2, referensi) | (1,1) | tanpa batas (26.547) | 0,00750 | 0,01272 |
| E3-A | (1,1) | 5.000 | 0,00710 | 0,01179 |
| **E3-B (terpilih)** | (1,1) | 20.000 | **0,00754** | **0,01275** |
| E3-C | (1,2) | 20.000 | 0,00741 | 0,01233 |

### 4.3 Embedding (3 config)

| Config | max_seq_length | NDCG@10 | Recall@10 |
|---|---|---|---|
| E4-A | 128 | 0,00469 | 0,00763 |
| **E4-B (terpilih, = awal CP2)** | 256 | **0,00523** | **0,00869** |
| E4-C | 512 | 0,00495 | 0,00828 |

### 4.4 Kesetaraan budget

TF-IDF dan Embedding sama-sama 3 config. Jika salah satu dicoba lebih banyak, ia punya peluang lebih besar terlihat unggul hanya karena lebih banyak mencoba.

### 4.5 Yang sengaja tidak di-tuning

| Komponen | Nilai tetap | Alasan tidak di-tuning |
|---|---|---|
| min_df, max_df, sublinear_tf, stop words | 2; 0,5; true; English | Nilai baku dari literatur IR; memvariasikannya akan menambah budget TF-IDF melebihi Embedding |
| Model encoder | MiniLM | Model track ditetapkan di CP2 sebelum hasil dilihat |
| Profil user | Rata-rata item positif | Harus identik untuk kedua CBF agar RQ1 terkontrol |
| Iterasi ALS | 15 | Bukan fokus penelitian; menjaga waktu jalan |

---

## 5. Alasan Variasi Eksperimen TF-IDF dan Embedding

### 5.1 TF-IDF: jumlah kata (max_features)

| Pertanyaan yang diuji | Penjelasan |
|---|---|
| Apakah kata langka penting? | Teks produk berisi banyak kata langka seperti merek dan kode model (misalnya "SM58", "9V"). Dengan 5.000 kata, kebanyakan kata langka itu terbuang; dengan 20.000 kata, hampir semua kosakata (26.547 setelah min_df/max_df) tetap ada |
| Hasil | 5.000 kata paling rendah; 20.000 dan tanpa batas hampir sama. Artinya kata langka **membantu**, dan setelah sekitar 20.000 kata tidak ada tambahan berarti |

### 5.2 TF-IDF: kata tunggal vs pasangan kata (ngram)

| Pertanyaan yang diuji | Penjelasan |
|---|---|
| Apakah frasa membantu? | Banyak makna produk ada di frasa: "acoustic guitar", "guitar strings", "bass drum". Bigram adalah cara leksikal paling sederhana untuk menangkap sebagian makna frasa tanpa encoder bahasa |
| Kenapa max_features tetap 20.000 | Agar efek bigram tidak tercampur dengan efek ukuran kosakata |
| Hasil | Bigram sedikit lebih rendah secara keseluruhan (0,00741 vs 0,00754), tetapi terbaik di antara TF-IDF untuk user aktivitas tinggi |

Kombinasi (1,2) dengan 5.000 kata tidak diuji. Grid TF-IDF sengaja tidak penuh (3 dari 4 kombinasi) agar budget sama dengan Embedding.

### 5.3 Embedding: panjang input (max_seq_length)

Encoder hanya membaca sejumlah token pertama dan mengabaikan sisanya. Teks produk rata-rata 187 kata (median 144, persentil 90 = 356 kata) dan 21,5% produk lebih panjang dari 256 kata, sehingga batas token menentukan berapa banyak deskripsi yang benar-benar terbaca.

| Nilai | Dasar | Pertanyaan yang diuji |
|---|---|---|
| 128 | Panjang input saat MiniLM dilatih (model card) | Apakah cukup membaca judul dan awal deskripsi? |
| 256 | Batas bawaan model (model card) | Kondisi standar |
| 512 | Batas maksimum arsitektur BERT (Devlin dkk. 2019) | Apakah membaca hampir seluruh teks membantu? |

Hasil: 256 terbaik; 512 tidak membantu. Dugaan: MiniLM dilatih dengan input pendek, sehingga teks yang sangat panjang menghasilkan vektor yang lebih "rata".

### 5.4 Bukti tambahan yang perlu dijalankan

`scripts/text_length_stats.py` menghitung dari `items.csv` (tanpa interaksi, jadi bebas leakage):

1. Panjang teks dalam token untuk tokenizer MiniLM, dan persentase produk yang terpotong pada 128 / 256 / 384 / 512 token.
2. Ukuran kosakata TF-IDF untuk unigram dan unigram+bigram, serta porsi kemunculan kata yang tertangkap oleh 5.000 dan 20.000 kata teratas.
3. Persentase kosakata yang mengandung angka (indikasi kode model).

Hasilnya (`results/text_length_stats.json`) dipakai sebagai bukti angka di Experimental Setup.

---

## 6. Referensi

1. Dacrema, M. F., Cremonesi, P., Jannach, D. 2019. Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches. RecSys 2019.
2. Devlin, J., Chang, M.-W., Lee, K., Toutanova, K. 2019. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL 2019.
3. Hou, Y., Li, J., He, Z., Yan, A., Chen, X., McAuley, J. 2024. Bridging Language and Items for Retrieval and Recommendation. arXiv:2403.03952.
4. Hu, Y., Koren, Y., Volinsky, C. 2008. Collaborative Filtering for Implicit Feedback Datasets. ICDM 2008, 263–272.
5. Lops, P., de Gemmis, M., Semeraro, G. 2011. Content-based Recommender Systems: State of the Art and Trends. Recommender Systems Handbook.
6. Manning, C. D., Raghavan, P., Schütze, H. 2008. Introduction to Information Retrieval. Cambridge University Press.
7. Muennighoff, N., Tazi, N., Magne, L., Reimers, N. 2023. MTEB: Massive Text Embedding Benchmark. EACL 2023.
8. Pedregosa, F. dkk. 2011. Scikit-learn: Machine Learning in Python. JMLR 12.
9. Reimers, N., Gurevych, I. 2019. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP-IJCNLP 2019.
10. Rendle, S., Krichene, W., Zhang, L., Koren, Y. 2022. Revisiting the Performance of iALS on Item Recommendation Benchmarks. RecSys 2022, 427–435.
11. Salton, G., Buckley, C. 1988. Term-Weighting Approaches in Automatic Text Retrieval. Information Processing & Management 24(5).
12. Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., Zhou, M. 2020. MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. NeurIPS 2020.
13. Yuan, Z. dkk. 2023. Where to Go Next for Recommender Systems? ID- vs. Modality-based Recommender Models Revisited. SIGIR 2023.
14. Model card all-MiniLM-L6-v2 (Hugging Face).
