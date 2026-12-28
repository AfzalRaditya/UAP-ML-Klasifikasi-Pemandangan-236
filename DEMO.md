# Panduan demo Jelajah

## Alur dua menit

1. Buka terminal di folder UAP dan jalankan `python -m streamlit run app.py --server.address localhost`. Buka http://localhost:8501.
2. Jelaskan masalah pengguna yang ingin memilah album perjalanan. Tunjukkan struktur data dan tiga pembagian di README.
3. Pilih foto dari folder seg_test/forest atau ambil screenshot dengan `Win + Shift + S`, kembali ke dashboard, lalu tekan `Ctrl + V`. Tunjukkan pratinjau, prediksi utama dan keenam skor. Coba foto gletser yang juga memperlihatkan pegunungan.
4. Bandingkan prediksi dengan nama folder. Bila salah, lihat kelas pesaing dan hubungkan dengan confusion matrix. Satu contoh hanya memperlihatkan perilaku aplikasi. Gunakan seluruh 3.000 foto untuk menyimpulkan performa.
5. Buka grafik loss dan jelaskan cara memilih checkpoint. Tutup dengan hasil uji dan keterbatasan di README.

## Baris spreadsheet lokal

Format kolom NIM sebagai teks. Kolom GitHub dan demo dibiarkan kosong sampai publikasi diizinkan. Keunikan topik perlu dicocokkan dengan daftar kelas.

```tsv
Tema	Nama	NIM	Judul	Jenis	Dataset	GitHub	Live demo
Travel	Afzal Raditya Dharma	202310370311236	Klasifikasi Pemandangan Alam dan Perkotaan pada Foto Perjalanan Berbasis Web Menggunakan CNN Sederhana dan MobileNetV2	Image Data	https://huggingface.co/datasets/sfarrukhm/intel-image-classification
```
