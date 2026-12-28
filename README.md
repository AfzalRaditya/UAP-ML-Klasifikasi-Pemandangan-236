# 🌄 Jelajah — Klasifikasi Pemandangan Perjalanan

### CNN Sederhana dan MobileNetV2 untuk Foto Perjalanan

**Afzal Raditya Dharma · 202310370311236 · Teknik Informatika · UAP Machine Learning · Tema Travel**

[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-orange)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.55.0-red)](https://streamlit.io/)

> Aplikasi web untuk mengelompokkan foto perjalanan menjadi Bangunan, Hutan, Gletser, Gunung, Laut, atau Jalan. Aplikasi membandingkan prediksi CNN Sederhana dan MobileNetV2 pada foto yang sama.

---

## 📑 Daftar Isi

- [Gambaran Proyek](#-gambaran-proyek)
- [Dataset](#-dataset)
- [Arsitektur Model](#-arsitektur-model)
- [Perbandingan Performa](#-perbandingan-performa)
- [Analisis Kesalahan](#-analisis-kesalahan)
- [Fitur Aplikasi](#-fitur-aplikasi)
- [Instalasi dan Penggunaan](#-instalasi-dan-penggunaan)
- [Struktur Proyek](#-struktur-proyek)
- [Notebook Hasil](#-notebook-hasil)
- [Keterbatasan](#-keterbatasan)

---

## 🎯 Gambaran Proyek

Jelajah membantu memilah foto perjalanan menurut jenis pemandangan. Proyek membandingkan CNN yang belajar dari awal dengan MobileNetV2 yang memakai bobot ImageNet. Aplikasi menampilkan pratinjau dan skor softmax relatif untuk enam kelas. Sistem mengenali kategori visual, bukan lokasi atau objek secara rinci.

### Sorotan

- ✅ Dua arsitektur CNN dengan pendekatan pembelajaran berbeda
- ✅ 17.034 gambar dari enam kelas
- ✅ Split train-validasi terstratifikasi dan test terpisah
- ✅ Accuracy, macro F1, classification report, dan confusion matrix dari 3.000 foto test
- ✅ Galeri enam foto contoh yang dapat dipilih langsung
- ✅ Upload JPG, JPEG, atau PNG, serta tempel screenshot dari clipboard
- ✅ Perbandingan dua model, dua kandidat teratas, dan penjelasan selisih skor
- ✅ Detail foto, riwayat sesi, dan unduh ringkasan hasil sebagai CSV
- ✅ Notebook evaluasi untuk masing-masing model

---

### Menjalankan aplikasi lokal

Python 3.13.7, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124 dan Streamlit 1.55.0 digunakan pada Windows. Dari folder proyek, jalankan perintah PowerShell berikut untuk lingkungan baru.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address localhost
```

Untuk inferensi CPU, lewati baris instalasi CUDA. Buka [Jelajah lokal](http://localhost:8501) saat server aktif. Aplikasi memerlukan kode, dependensi, dua checkpoint di folder `models/`, serta foto contoh di `assets/examples/`. Demo publik belum diterbitkan.

## 📊 Dataset

Unduh [Intel Image Classification](https://huggingface.co/datasets/sfarrukhm/intel-image-classification) jika ingin melatih ulang. Simpan folder kelas di bawah `dataset/data/seg_train` dan `dataset/data/seg_test`. Dataset dan lingkungan virtual dikecualikan dari Git.

| Folder | Label | Train asli | Test |
|---|---|---:|---:|
| buildings | Bangunan | 2191 | 437 |
| forest | Hutan | 2271 | 474 |
| glacier | Gletser | 2404 | 553 |
| mountain | Gunung | 2512 | 525 |
| sea | Laut | 2274 | 510 |
| street | Jalan | 2382 | 501 |
| Total | 6 kelas | 14034 | 3000 |

Sebanyak 17.034 JPG digunakan tanpa augmentasi. Stratified split dengan seed 42 membagi data train asli menjadi 11.227 foto latih dan 2.807 validasi dengan proporsi kelas terjaga. Kedua model memakai indeks dan urutan batch yang sama. Test bawaan dipakai sesudah pemilihan checkpoint.

## 🧠 Arsitektur Model dan Training

```powershell
python train.py --smoke --batch-size 64
python train.py --epochs 30 --batch-size 64 --model both
python compare.py
python check_app.py
```

Perintah pertama menguji satu batch tanpa menyimpan bobot. Perintah kedua menjalankan training utama dan menulis checkpoint serta metrik ke folder models dan results. Perintah ketiga memeriksa konsistensi hasil. Gunakan `--model cnn` atau `--model mobilenet` untuk melatih satu model. Pelatihan memerlukan beberapa GB RAM serta akses internet jika bobot ImageNet belum tersedia. `python check_app.py` memeriksa galeri, prediksi model, ringkasan perbandingan, CSV, dan validasi gambar tempel.

Semua gambar RGB diubah menjadi 160 × 160 piksel, diskalakan ke [0, 1] dan dinormalisasi dengan rerata ImageNet (0,485, 0,456, 0,406) serta simpangan baku (0,229, 0,224, 0,225). Fungsi yang sama di scenery.py dipakai untuk pelatihan, evaluasi dan aplikasi.

- **CNN sederhana** belajar dari awal dengan tiga konvolusi 3 × 3 berisi 32, 64 dan 128 kanal, ReLU, dua max pooling, adaptive average pooling 3 × 3 dan lapisan linear enam keluaran. Adam memakai laju belajar 0,001.
- **MobileNetV2** memakai bobot awal ImageNet dan classifier enam keluaran. Seluruh lapisan diperbarui dengan Adam pada laju belajar 0,0001. Konvolusi depthwise memproses tiap kanal secara terpisah dan konvolusi 1 × 1 mencampur informasi antarkanal.

Keduanya memakai cross-entropy dan mixed precision di RTX 4050 saat pelatihan. Validasi dan pengujian memakai mode evaluasi. Checkpoint menyimpan bobot, urutan kelas dan epoch dengan loss validasi terendah. Seed membantu pengulangan, tetapi hasil GPU dapat sedikit bervariasi.

## 📈 Perbandingan Performa

| Model | Epoch checkpoint | Benar | Accuracy | Macro F1 | Training (s) | Uji (s) |
|---|---:|---:|---:|---:|---:|---:|
| CNN Sederhana | 27 | 2609 | 86,97% | 87,16% | 226,64 | 6,16 |
| MobileNetV2 | 3 | 2799 | 93,30% | 93,44% | 577,22 | 5,26 |

**MobileNetV2 memberi hasil test lebih tinggi pada eksperimen ini.** Model ini menjawab 190 foto lebih banyak dengan benar, unggul 6,33 poin persentase accuracy dan 6,28 poin macro F1. Karena inisialisasi, arsitektur, dan laju belajar berbeda, satu percobaan ini belum mengisolasi pengaruh pretraining.

CNN mencapai checkpoint pada epoch 27. Untuk MobileNetV2, checkpoint dipilih pada epoch 3 berdasarkan loss validasi terendah sebesar 0,1973. Setelah itu loss latih terus turun, sedangkan loss validasi memburuk pada beberapa epoch berikutnya. Pola tersebut menunjukkan overfitting selama training lanjutan. Checkpoint terbaik tetap ditentukan dari validasi, bukan dari test.

![Matriks kebingungan kedua model](results/perbandingan.png)

Gletser paling sering tertukar dengan gunung. Dari 553 foto gletser, CNN menyebut 61 sebagai gunung dan MobileNetV2 menyebut 51 sebagai gunung. Arah sebaliknya terjadi 45 kali pada MobileNetV2. Gabungan 96 kasus ini mencakup sekitar 48% dari 201 kesalahan MobileNetV2. Foto dengan lereng bersalju mungkin memuat ciri kedua kelas. Audit contoh salah prediksi diperlukan untuk menguji dugaan tersebut.

Waktu latih mencakup validasi tiap epoch. CNN mengisi cache RAM yang kemudian dipakai MobileNetV2. Waktu uji mencakup pemuatan foto dan dapat dipengaruhi cache sistem operasi. Angka ini belum mengukur kecepatan inferensi murni.

| Model | Kurva | Rincian |
|---|---|---|
| CNN | [Loss](results/cnn_loss.png) · [Accuracy](results/cnn_accuracy.png) | [Riwayat](results/cnn_history.csv) · [Laporan per kelas](results/cnn_report.txt) |
| MobileNetV2 | [Loss](results/mobilenet_loss.png) · [Accuracy](results/mobilenet_accuracy.png) | [Riwayat](results/mobilenet_history.csv) · [Laporan per kelas](results/mobilenet_report.txt) |

Jalankan `python compare.py` setelah kedua eksperimen selesai untuk memeriksa epoch terpilih, urutan kelas, jumlah foto dan konsistensi [metrik](results/metrics.json) terhadap matriks, lalu membuat kembali grafik perbandingan. Urutan baris dan kolom CSV mengikuti tabel data di atas.

### Analisis per kelas dan kesalahan

Pada MobileNetV2 proyek, kelas **Hutan** memperoleh F1 tertinggi (98,64%), sedangkan **Gletser** terendah (88,62%). Kesalahan paling menonjol adalah 51 foto gletser diprediksi sebagai gunung. Sebaliknya, 45 foto gunung diklasifikasikan sebagai gletser. Pola ini konsisten dengan kemiripan visual lanskap bersalju. Lihat confusion matrix untuk rincian semua kelas.

![Confusion matrix proyek](results/perbandingan.png)

Accuracy validasi MobileNetV2 pada checkpoint epoch 3 adalah 93,41%, berdekatan dengan accuracy test 93,30%. Ketika training diteruskan setelah epoch 3, loss validasi memburuk walau loss train menurun. Karena itu checkpoint dipilih dengan validation loss dan early stopping.

[Detail proyek](results/metrics.json) · [Grafik perbandingan proyek](results/perbandingan.png)

---

## 🎨 Fitur Aplikasi

- Pilih satu dari enam foto contoh untuk langsung menjalankan prediksi. Galeri dapat digeser ke samping dengan scroll wheel.
- Upload gambar JPG, JPEG, atau PNG dari komputer.
- Tempel screenshot dari clipboard. Ambil screenshot dengan `Win + Shift + S`, kembali ke dashboard, lalu tekan `Ctrl + V`.
- Lihat pratinjau, nama berkas, dan dimensi foto.
- Bandingkan CNN Sederhana dan MobileNetV2 pada foto yang sama.
- Lihat kategori utama, kandidat kedua, skor relatif, dan selisih skor. Selisih skor bukan jaminan prediksi benar.
- Lihat ringkasan kesepakatan atau perbedaan model, riwayat sementara sesi, dan unduh ringkasan sesi sebagai CSV.
- Tampilkan keadaan kosong, proses analisis, serta pesan pemulihan untuk file atau model yang bermasalah.

Aplikasi saat ini dijalankan lokal. Demo publik belum diterbitkan.

## 🚀 Instalasi dan Penggunaan

Setelah instalasi, jalankan `python -m streamlit run app.py --server.address localhost`, lalu buka http://localhost:8501. Pilih foto contoh atau upload foto. Untuk screenshot, tekan `Win + Shift + S`, pilih area, kembali ke dashboard, lalu tekan `Ctrl + V`. Tombol CSV mengunduh ringkasan foto yang sudah dianalisis selama sesi browser. Foto diproses untuk prediksi dan tidak disimpan sebagai riwayat oleh aplikasi.

Untuk mengevaluasi notebook, buka salah satu berkas di folder `notebooks/` dengan Jupyter dari direktori proyek. Jalankan `python check_app.py` untuk memeriksa galeri, prediksi, ringkasan, ekspor CSV, dan validasi gambar tempel.


## 📁 Struktur Proyek

```text
UAP/
├── app.py
├── train.py
├── scenery.py
├── dataset/data/seg_train/ dan seg_test/
├── assets/examples/        foto contoh enam kelas
├── components/             komponen tempel screenshot
├── models/                 checkpoint proyek
├── results/                metrik, grafik, laporan, confusion matrix
├── notebooks/              evaluasi masing-masing model
├── model_info/             metadata bobot dan panduan
├── check_app.py
├── compare.py
├── DEMO.md                 panduan demo dan latihan tanya jawab
├── requirements.txt
└── README.md
```

## 📓 Notebook Hasil

- [Evaluasi CNN Sederhana](notebooks/hasil_cnn.ipynb)
- [Evaluasi MobileNetV2](notebooks/hasil_mobilenet.ipynb)
- [Panduan demo dan latihan tanya jawab](DEMO.md)

## ⚠️ Keterbatasan

Dataset test berasal dari sumber yang sama dengan data training. Hasil ini mengukur generalisasi pada test set tersebut, bukan pada seluruh jenis foto perjalanan. Model selalu memilih satu dari enam kelas, sehingga gambar di luar kategori tetap mendapat label. Skor softmax adalah keyakinan relatif dan belum dikalibrasi.

## 🛠️ Teknologi

Python, PyTorch, torchvision, scikit-learn, Pillow, Matplotlib, Jupyter, dan Streamlit.
