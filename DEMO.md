# Panduan demo Jelajah

## Alur dua menit

1. Buka terminal di folder UAP dan jalankan `python -m streamlit run app.py --server.address localhost`. Buka http://localhost:8501.
2. Jelaskan masalah pengguna yang ingin memilah album perjalanan. Tunjukkan struktur data dan tiga pembagian di README.
3. Pilih foto dari folder seg_test/forest atau ambil screenshot dengan `Win + Shift + S`, kembali ke dashboard, lalu tekan `Ctrl + V`. Tunjukkan pratinjau, prediksi utama dan keenam skor. Coba foto gletser yang juga memperlihatkan pegunungan.
4. Bandingkan prediksi dengan nama folder. Bila salah, lihat kelas pesaing dan hubungkan dengan confusion matrix. Satu contoh hanya memperlihatkan perilaku aplikasi. Gunakan seluruh 3.000 foto untuk menyimpulkan performa.
5. Buka grafik loss dan jelaskan cara memilih checkpoint. Tutup dengan hasil uji dan keterbatasan di README.

## Pertanyaan latihan

**Mengapa memakai dua CNN?** CNN kecil menjadi acuan yang belajar dari nol. MobileNetV2 menguji manfaat praktis transfer learning. Arsitektur, inisialisasi dan laju belajar berbeda sehingga eksperimen ini tidak memisahkan efek tiap faktor.

**Mengapa stratifikasi?** Setiap kelas tetap terwakili secara proporsional. Memakai indeks yang sama mengurangi pengaruh perbedaan sampel terhadap perbandingan.

**Mengapa tidak memilih berdasarkan test?** Pemilihan berulang pada test dapat membuat hasil terlalu optimistis. Validasi digunakan untuk memilih epoch dan test disisihkan untuk pengukuran akhir.

**Mengapa loss dapat naik saat accuracy tetap?** Cross-entropy menghukum prediksi salah yang sangat yakin. Accuracy hanya menghitung apakah kelas dengan skor tertinggi cocok.

**Apa arti macro F1?** Precision menghitung bagian prediksi suatu kelas yang benar. Recall menghitung bagian anggota kelas itu yang ditemukan. F1 adalah rata-rata harmonik keduanya. Macro F1 merata-ratakan F1 enam kelas dengan bobot sama.

**Bagaimana membaca matriks?** Baris adalah kelas asli dan kolom adalah prediksi. Diagonal berisi jawaban benar. Jumlah satu baris menjadi penyebut recall, sedangkan jumlah satu kolom menjadi penyebut precision.

**Apa batasannya?** Satu foto hanya mendapat satu label. Foto jalan dengan banyak gedung dapat ambigu. Foto di luar kategori juga dipaksa masuk ke salah satu kelas. Skor softmax belum diuji kalibrasinya.

## Baris spreadsheet lokal

Format kolom NIM sebagai teks. Kolom GitHub dan demo dibiarkan kosong sampai publikasi diizinkan. Keunikan topik perlu dicocokkan dengan daftar kelas.

```tsv
Tema	Nama	NIM	Judul	Jenis	Dataset	GitHub	Live demo
Travel	Afzal Raditya Dharma	202310370311236	Klasifikasi Pemandangan Alam dan Perkotaan pada Foto Perjalanan Berbasis Web Menggunakan CNN Sederhana dan MobileNetV2	Image Data	https://huggingface.co/datasets/sfarrukhm/intel-image-classification
```
