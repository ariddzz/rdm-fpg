# Analisis Pola Transaksi Penjualan Menggunakan FP-Growth

Aplikasi berbasis **Streamlit** untuk melakukan analisis pola transaksi penjualan menggunakan algoritma **FP-Growth**. Aplikasi ini digunakan untuk mengidentifikasi pola keterkaitan antarproduk berdasarkan data transaksi penjualan.

## Deskripsi

Aplikasi ini merupakan implementasi penelitian:

**"Analisis Pola Transaksi Penjualan Menggunakan Algoritma FP-Growth untuk Menentukan Produk Signifikan pada PT Restu Doro Mandiri"**

Analisis dilakukan terhadap data transaksi penjualan untuk memperoleh informasi mengenai:

* Produk yang sering muncul dalam transaksi
* Kombinasi produk yang sering dibeli bersama
* Aturan asosiasi antarproduk
* Produk signifikan berdasarkan nilai **Lift > 1**
* Rekomendasi yang dapat digunakan sebagai informasi pendukung perencanaan produksi

## Metode

Algoritma yang digunakan adalah **FP-Growth (Frequent Pattern Growth)** untuk menemukan frequent itemset dan pola keterkaitan antarproduk.

Parameter analisis yang digunakan pada aplikasi:

* **Minimum Support**
* **Minimum Confidence**
* **Lift > 1** sebagai kriteria hubungan asosiasi yang digunakan untuk menentukan produk signifikan.

## Fitur Aplikasi

### 1. Upload Dataset

Pengguna dapat mengunggah dataset dalam format:

* `.xlsx`
* `.xls`
* `.csv`

Dataset utama menggunakan atribut:

| Atribut    | Keterangan                            |
| ---------- | ------------------------------------- |
| No Invoice | Nomor transaksi/invoice               |
| Item       | Nama atau kode produk dalam transaksi |

Aplikasi juga menyediakan template dataset dalam format CSV dan Excel.

### 2. Data Preparation

Aplikasi melakukan beberapa proses persiapan data, antara lain:

* Standardisasi nama atribut
* Pembersihan data
* Penghapusan data kosong
* Penghapusan duplikasi item dalam transaksi
* Pemisahan transaksi multiproduk
* Transformasi data transaksi menjadi format yang dapat diproses oleh FP-Growth

### 3. Analisis FP-Growth

Aplikasi menghasilkan:

* Frequent itemset
* Kombinasi produk
* Support
* Confidence
* Lift
* Association rules
* Produk signifikan

### 4. Dashboard Analisis

Dashboard menampilkan informasi mengenai:

* Ringkasan transaksi
* Tren transaksi berdasarkan periode
* Produk terlaris
* Variasi produk
* Pola hubungan antarproduk
* Rekomendasi perencanaan produksi

### 5. Laporan

Aplikasi menyediakan laporan hasil analisis dalam format **PDF** yang dapat digunakan sebagai dokumentasi hasil analisis.

## Teknologi

Aplikasi dikembangkan menggunakan:

* Python
* Streamlit
* Pandas
* NumPy
* MLxtend
* Scikit-learn
* OpenPyXL
* ReportLab

## Struktur Project

```text
fp-growth-streamlit/
│
├── app.py
├── requirements.txt
├── head.jpg
├── doro.jpeg
└── README.md
```

## Menjalankan Secara Lokal

Clone repository:

```bash
git clone 
```

Masuk ke folder project:

```bash
cd NAMA-REPOSITORY
```

Install dependency:

```bash
pip install -r requirements.txt
```

Jalankan aplikasi:

```bash
streamlit run app.py
```

## Deployment

Aplikasi dapat di-deploy menggunakan **Streamlit Community Cloud** dengan menghubungkan repository GitHub yang berisi:

```text
app.py
requirements.txt
```

File pendukung seperti `head.jpg` dan `doro.jpeg` juga perlu berada pada direktori yang sama apabila ingin mempertahankan tampilan aplikasi.

## Penggunaan

1. Buka aplikasi.
2. Masuk menggunakan akses yang tersedia.
3. Upload dataset transaksi.
4. Pastikan dataset memiliki atribut **No Invoice** dan **Item**.
5. Pilih karakter pemisah item jika transaksi berisi lebih dari satu produk.
6. Tentukan nilai **Minimum Support** dan **Minimum Confidence**.
7. Jalankan analisis.
8. Lihat hasil frequent itemset dan association rules.
9. Analisis produk signifikan berdasarkan **Lift > 1**.
10. Gunakan dashboard dan laporan PDF untuk melihat hasil analisis.

## Tujuan Penggunaan

Hasil analisis digunakan sebagai **informasi pendukung** untuk memahami pola transaksi dan membantu perencanaan produksi serta pengelolaan produk berdasarkan pola pembelian yang ditemukan dari data transaksi.

---

**PT Restu Doro Mandiri**

Aplikasi Analisis Pola Transaksi Penjualan
Menggunakan Algoritma FP-Growth
