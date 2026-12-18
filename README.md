# Prediksi Deposit Nasabah Bank — Analisis Kampanye Telemarketing & Machine Learning

Project portfolio ini menganalisis data **Kampanye** telemarketing bank untuk menemukan **Segmen** **Nasabah** yang paling prospek dan membangun model XGBoost yang memprediksi apakah seorang **Nasabah** akan **Deposit**. Dataset berisi 11.162 **Nasabah** dengan 17 kolom dan target `deposit` yang cukup seimbang (5.289 `yes`, 5.873 `no`). Analisis dijalankan lewat dua Jupyter notebook terpisah (EDA dan modeling) yang memakai modul Python bersama, dengan unit test dan verifikasi end-to-end di `pytest`.

## Pertanyaan bisnis

1. **Segmen** **Nasabah** mana yang paling prospek untuk **Deposit**, dan bagaimana **Efektivitas kampanye** berdasarkan bulan, kanal kontak, jumlah kontak, serta hasil kampanye sebelumnya?
2. Dapatkah kita membangun model klasifikasi yang memprediksi apakah seorang **Nasabah** akan **Deposit**, dengan kualitas model yang jujur dan dapat direproduksi?

Dua tantangan ditangani secara eksplisit:

- `duration` (lama panggilan) baru diketahui setelah panggilan berlangsung. Memakainya untuk memilih **Nasabah** sebelum dihubungi menyebabkan **data leakage**.
- `pdays = -1` berarti **Nasabah** belum pernah dikontak sebelumnya, dan kategori `unknown` diperlakukan sebagai kategori sah — bukan missing value.

## Insight EDA

Notebook EDA ada di [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) dan menjawab dua pertanyaan bisnis di atas. Data mentah sudah bebas missing value dan duplikat; kategori `unknown` hadir di `job` (0,6%), `education` (4,5%), `contact` (21,0%), dan `poutcome` (74,6%).

![Distribusi target Deposit](figures/01_distribusi_deposit.png)

### Segmen Nasabah paling prospek

- **Umur**: **Nasabah** berusia >60 tahun punya tingkat **Deposit** tertinggi (82,2%, n=611) dan kelompok <=30 tahun juga tinggi (57,1%, n=2.007), sedangkan kelompok 31–50 tahun lebih rendah (40,8%–43,3%).
- **Pekerjaan**: `student` (74,7%, n=360) dan `retired` (66,3%, n=778) paling prospek; `management` juga di atas rata-rata (50,7%, n=2.566), sedangkan `blue-collar` paling rendah (36,4%, n=1.944).
- **Status perkawinan & pendidikan**: `single` (54,3%, n=3.518) dan pendidikan `tertiary` (54,1%, n=3.689) lebih prospek daripada `married` (43,4%) dan `primary` (39,4%).
- **Housing & loan**: **Nasabah** tanpa `housing` (57,0%, n=5.881) dan tanpa `loan` (49,5%, n=9.702) lebih prospek.
- **Saldo**: tingkat **Deposit** naik konsisten dari kuintil saldo terendah Q1 (34,7%) ke tertinggi Q5 (58,0%).
- **Kanal kontak**: `cellular` paling prospek (54,3%, n=8.042), diikuti `telephone` (50,4%, n=774); `unknown` jauh lebih rendah (22,6%, n=2.346).

![Tingkat Deposit per Segmen kategorikal](figures/02_segmen_kategorikal.png)

![Tingkat Deposit per kelompok umur dan kuintil saldo](figures/03_segmen_umur_saldo.png)

### Efektivitas kampanye

- **Bulan**: `mar` (89,9%, n=276), `dec` (90,9%, n=110), `sep` (84,3%, n=319), dan `oct` (82,4%, n=392) punya tingkat **Deposit** tertinggi, tetapi volume sampelnya kecil. `may` adalah bulan dengan kontak terbanyak (2.824) namun tingkat **Deposit** terendah (32,8%).
- **Kanal kontak**: `cellular` lebih efektif dibanding `telephone` dan `unknown` (rincian tingkat **Deposit** ada pada bagian Segmen di atas).
- **Jumlah kontak**: **Nasabah** yang baru dikontak satu kali punya tingkat **Deposit** tertinggi (53,4%, n=4.798), dan tingkat **Deposit** cenderung turun seiring bertambahnya kontak (kontak >=6 hanya 29,2%, n=866).
- **Hasil Kampanye sebelumnya**: `poutcome = success` punya tingkat **Deposit** sangat tinggi (91,3%, n=1.071), jauh di atas `failure` (50,3%), `other` (57,2%), dan `unknown` (40,7%, n=8.326). **Nasabah** yang pernah dikontak sebelumnya (`pdays != -1`) juga lebih prospek (67,1%) dibanding yang belum pernah dikontak (`pdays = -1`, 40,7%).

![Tingkat Deposit per bulan Kampanye](figures/04_efektivitas_bulan.png)

![Tingkat Deposit berdasarkan kanal kontak](figures/05_efektivitas_kanal_kontak.png)

![Tingkat Deposit berdasarkan jumlah kontak](figures/06_efektivitas_jumlah_kontak.png)

![Tingkat Deposit berdasarkan hasil kampanye sebelumnya](figures/07_efektivitas_poutcome.png)

## Metodologi

Logika bersama berada di paket `src/nasabah_bank/` sehingga notebook EDA, notebook modeling, dan test memakai alur yang sama:

- **Load & cleaning** (`data.py`): memvalidasi skema 17 kolom, menangani missing value dan duplikat, memetakan target `deposit` `yes`/`no` ke 1/0, serta mempertahankan `pdays = -1` dan kategori `unknown` sebagai nilai sah.
- **Preprocessing** (`preprocessing.py`): pipeline scikit-learn dengan one-hot encoding untuk kolom kategorikal, kolom numerik passthrough, dan opsi menyertakan atau mengecualikan `duration`.
- **Split** (`data.py`): stratified train/test 80:20 dengan `random_state = 42`; validation set diambil dari data train (stratified 80:20 dari train) sehingga data test hanya dipakai untuk evaluasi akhir.
- **Training** (`modeling.py`): XGBoost parameter default dengan early stopping bermetrik ROC-AUC pada validation set, tanpa grid search, deterministik pada `random_state` yang sama.
- **Evaluasi**: accuracy, precision, recall, F1, ROC-AUC (metrik utama), confusion matrix, perbandingan skor train vs test, serta feature importance gain bawaan XGBoost.
- **Simpan/muat**: pipeline utuh (preprocessing + model) disimpan via joblib di `models/model_tanpa_duration.joblib`.

Notebook modeling ada di [`notebooks/02_modeling.ipynb`](notebooks/02_modeling.ipynb).

## Hasil evaluasi dua versi model

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Utama (tanpa `duration`) | 0,7318 | 0,7735 | 0,6134 | 0,6842 | **0,7871** |
| Pembanding (dengan `duration`) | 0,8661 | 0,8361 | 0,8922 | 0,8633 | **0,9277** |

Perbandingan skor train vs test:

| Model | Split | Accuracy | ROC-AUC |
| --- | --- | ---: | ---: |
| Utama (tanpa `duration`) | train | 0,7829 | 0,8673 |
| Utama (tanpa `duration`) | test | 0,7318 | 0,7871 |
| Pembanding (dengan `duration`) | train | 0,9311 | 0,9847 |
| Pembanding (dengan `duration`) | test | 0,8661 | 0,9277 |

Confusion matrix test set (threshold 0,5):

- Model utama: TN=985, FP=190, FN=409, TP=649.
- Model pembanding: TN=990, FP=185, FN=114, TP=944.

**Mengapa model pembanding tidak dipakai?** Model pembanding terlihat jauh lebih tinggi (ROC-AUC 0,9277 vs 0,7871), tetapi `duration` baru diketahui setelah panggilan selesai. Dalam pemakaian nyata, bank perlu memilih **Nasabah** sebelum menelepon, sehingga `duration` tidak tersedia. Memakainya adalah **data leakage** dan membuat kualitas model terlihat lebih baik daripada yang bisa direplikasi di lapangan. Model utama adalah model final; skor train vs test-nya juga menunjukkan overfit ringan (ROC-AUC 0,8673 vs 0,7871) yang wajar untuk model tanpa tuning berat.

![Perbandingan metrik kedua versi model](figures/08_perbandingan_metrik_model.png)

![Confusion matrix kedua versi model](figures/09_confusion_matrix_model.png)

## Feature importance

Pada model utama (tanpa `duration`), fitur dengan gain tertinggi adalah:

- `categorical__poutcome_success` (hasil kampanye sebelumnya sukses)
- `categorical__contact_unknown` (kanal kontak tidak tercatat)
- `categorical__month_mar`, `categorical__month_jun`, `categorical__month_apr` (bulan kontak)

Pada model pembanding, `numeric__duration` menempati posisi keempat gain tertinggi. Kemunculan `duration` di daftar atas memperkuat indikasi **data leakage**: model pembanding memanfaatkan informasi yang baru tersedia setelah panggilan berlangsung.

![Feature importance gain kedua versi model](figures/10_feature_importance_gain.png)

## Kesimpulan dan rekomendasi bisnis

- **Segmen prioritas**: fokuskan **Kampanye** pada **Nasabah** berusia >60 atau <=30 tahun, pekerjaan `student`/`retired`/`management`, status `single`, pendidikan `tertiary`, tanpa `housing` atau `loan`, saldo menengah ke atas (Q4–Q5), serta **Nasabah** dengan `poutcome = success` atau pernah dikontak sebelumnya.
- **Catatan ukuran Segmen**: **Segmen** kecil seperti `student`, `retired`, >60 tahun, dan `poutcome = success` punya tingkat **Deposit** tinggi tetapi jumlah sampelnya terbatas; keputusan bisnis sebaiknya mempertimbangkan jumlah sampel, bukan hanya persentase.
- **Efektivitas kampanye**: jadwalkan kontak prioritas pada `mar`, `sep`, `oct`, `dec` (dengan catatan volume kecil), gunakan kanal `cellular`, dan fokus pada kontak pertama karena tingkat **Deposit** menurun pada kontak berulang. `may` punya volume kontak sangat besar tetapi tingkat **Deposit** terendah.
- **Pemakaian model**: gunakan pipeline `models/model_tanpa_duration.joblib` untuk menilai probabilitas **Deposit** sebelum menghubungi **Nasabah**; contoh prediksi satu **Nasabah** dari data mentah ada di akhir `notebooks/02_modeling.ipynb` (probabilitas **Deposit** dan kelas pada threshold 0,5). Jangan memakai `duration` sebagai fitur prediksi.

## Cara menjalankan ulang

Prasyarat: Python 3.11+, [`uv`](https://docs.astral.sh/uv/), dan Jupyter. Dataset sudah tersedia di `data/bank.csv`.

```bash
git clone https://github.com/ramadhanchan/nasabah-bank-deposit-prediction.git
cd nasabah-bank-deposit-prediction

# Environment proyek memakai paket sistem yang sudah ada bila memungkinkan
uv venv .venv --system-site-packages
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e .

# Jalankan seluruh unit test dan verifikasi end-to-end kedua notebook
pytest

# Buka notebook untuk eksplorasi
jupyter lab notebooks/01_eda.ipynb notebooks/02_modeling.ipynb
```

`pytest` menjalankan unit test modul Python dan mengeksekusi kedua notebook dari kernel bersih lewat `nbclient`/`nbconvert`, lalu memeriksa grafik di `figures/`, pipeline di `models/`, dan contoh prediksi satu **Nasabah**. Versi dependensi di-pin di `requirements.txt` agar hasil dapat direproduksi.

## Sumber dataset dan atribusi

Dataset yang dipakai adalah file `bank.csv` (11.162 baris, 17 kolom) dari **Bank Marketing Dataset** di Kaggle oleh Janio Martinez Bachmann, dengan lisensi **CC0: Public Domain**:

- Kaggle: <https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset>
- Sumber asli: S. Moro, P. Cortez, dan P. Rita (2014), *A Data-Driven Approach to Predict the Success of Bank Telemarketing*, Decision Support Systems, Elsevier, 62:22–31. Dataset Bank Marketing juga tersedia di UCI Machine Learning Repository: <https://archive.ics.uci.edu/ml/datasets/Bank+Marketing>

Dataset ini berasal dari **Kampanye** telemarketing langsung sebuah bank di Portugal (2008–2010) untuk menawarkan deposito berjangka. Salinan dataset untuk project ini ada di `data/bank.csv`; target pada varian Kaggle ini bernama `deposit` (`yes`/`no`).

Istilah domain utama pada README ini mengikuti [`GLOSSARY.md`](GLOSSARY.md): **Nasabah**, **Deposit**, **Kampanye**, **Segmen**, dan **Efektivitas kampanye**.
