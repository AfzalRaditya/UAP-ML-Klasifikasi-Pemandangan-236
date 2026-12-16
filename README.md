# Klasifikasi Pemandangan Alam dan Perkotaan pada Foto Perjalanan Berbasis Web Menggunakan CNN Sederhana dan MobileNetV2

**Afzal Raditya Dharma · 202310370311236 · Teknik Informatika · UAP Machine Learning · Travel**

Jelajah mengelompokkan foto perjalanan ke satu dari enam jenis pemandangan. Pengguna dapat mencoba kedua model pada foto yang sama dan membaca distribusi skor softmax. Model tidak menentukan lokasi geografis.

## Demo lokal

Python 3.13.7, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124 dan Streamlit 1.55.0 digunakan pada Windows. Dari folder proyek, jalankan perintah PowerShell berikut untuk lingkungan baru.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address localhost
```

Untuk inferensi CPU, lewati baris instalasi CUDA. Buka [Jelajah lokal](http://localhost:8501) saat server aktif. Aplikasi hanya memerlukan kode, dependensi dan dua checkpoint di folder models. Belum ada demo publik.

## Data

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

## Eksperimen

```powershell
python train.py --smoke --batch-size 64
python train.py --epochs 10 --batch-size 64 --model both
python check_app.py
```

Perintah pertama menguji satu batch latih dan validasi tanpa menyimpan bobot. Perintah kedua mengganti hasil eksperimen dan checkpoint di folder models. Gunakan --model cnn atau --model mobilenet untuk satu model. Pelatihan memerlukan beberapa GB RAM untuk cache tensor serta akses internet saat bobot ImageNet belum tersedia. Perintah terakhir menguji antarmuka dengan simulasi unggahan.

Semua gambar RGB diubah menjadi 160 × 160 piksel, diskalakan ke [0, 1] dan dinormalisasi dengan rerata ImageNet (0,485, 0,456, 0,406) serta simpangan baku (0,229, 0,224, 0,225). Fungsi yang sama di scenery.py dipakai untuk pelatihan, evaluasi dan aplikasi.

- **CNN sederhana** belajar dari awal dengan tiga konvolusi 3 × 3 berisi 32, 64 dan 128 kanal, ReLU, dua max pooling, adaptive average pooling 3 × 3 dan lapisan linear enam keluaran. Adam memakai laju belajar 0,001.
- **MobileNetV2** memakai bobot awal ImageNet dan classifier enam keluaran. Seluruh lapisan diperbarui dengan Adam pada laju belajar 0,0001. Konvolusi depthwise memproses tiap kanal secara terpisah dan konvolusi 1 × 1 mencampur informasi antarkanal.

Keduanya memakai cross-entropy dan mixed precision di RTX 4050 saat pelatihan. Validasi dan pengujian memakai mode evaluasi. Checkpoint menyimpan bobot, urutan kelas dan epoch dengan loss validasi terendah. Seed membantu pengulangan, tetapi hasil GPU dapat sedikit bervariasi.

## Hasil pada 3.000 foto uji

| Model | Epoch terpilih | Benar | Accuracy | Macro F1 | Latih + validasi (s) | Uji (s) |
|---|---:|---:|---:|---:|---:|---:|
| CNN sederhana | 10 | 2527 | 84,23% | 84,46% | 160,97 | 24,34 |
| MobileNetV2 | 3 | 2791 | 93,03% | 93,20% | 138,51 | 5,46 |

**MobileNetV2 menjadi pilihan awal aplikasi.** Model ini menjawab 264 foto lebih banyak dengan benar, unggul 8,80 poin persentase accuracy dan 8,74 poin macro F1. F1 meningkat di semua kelas. Karena inisialisasi, arsitektur dan laju belajar berbeda, hasil satu percobaan ini belum mengisolasi pengaruh pretraining.

CNN mencapai loss validasi 0,4933 pada epoch 10. Pada MobileNetV2, loss latih turun dari 0,1276 pada epoch 3 ke 0,0134 pada epoch 10, sementara loss validasi naik dari 0,2041 ke 0,3175. Pola ini menunjukkan overfitting. Accuracy validasi epoch 4 (93,52%) sedikit lebih tinggi daripada epoch 3 (93,20%), tetapi aturan pemilihan berdasarkan loss mempertahankan epoch 3.

![Matriks kebingungan kedua model](results/perbandingan.png)

Gletser paling sering tertukar dengan gunung. Dari 553 foto gletser, CNN menyebut 102 sebagai gunung dan MobileNetV2 menyebut 61 sebagai gunung. Arah sebaliknya masih terjadi 45 kali pada MobileNetV2. Gabungan 106 kasus ini mencakup sekitar 51% dari 209 kesalahannya. Foto dengan lereng bersalju mungkin memuat ciri kedua kelas. Audit contoh salah prediksi diperlukan untuk menguji dugaan tersebut.

Waktu latih mencakup validasi tiap epoch. CNN mengisi cache RAM yang kemudian dipakai MobileNetV2. Waktu uji mencakup pemuatan foto dan dapat dipengaruhi cache sistem operasi. Angka ini belum mengukur kecepatan inferensi murni.

| Model | Kurva | Rincian |
|---|---|---|
| CNN | [Loss](results/cnn_loss.png) · [Accuracy](results/cnn_accuracy.png) | [Riwayat](results/cnn_history.csv) · [Laporan per kelas](results/cnn_report.txt) |
| MobileNetV2 | [Loss](results/mobilenet_loss.png) · [Accuracy](results/mobilenet_accuracy.png) | [Riwayat](results/mobilenet_history.csv) · [Laporan per kelas](results/mobilenet_report.txt) |

Jalankan `python compare.py` setelah kedua eksperimen selesai untuk memeriksa epoch terpilih, urutan kelas, jumlah foto dan konsistensi [metrik](results/metrics.json) terhadap matriks, lalu membuat kembali grafik perbandingan. Urutan baris dan kolom CSV mengikuti tabel data di atas.

Lihat [panduan demo dan isian spreadsheet](DEMO.md).
