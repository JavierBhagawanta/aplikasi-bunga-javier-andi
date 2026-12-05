# Kenali Bunga — Javier & Andi

Aplikasi Streamlit untuk klasifikasi Daisy, Dandelion, Mawar, Bunga matahari, dan Tulip.

Model yang digunakan adalah S3, MobileNetV2 tanpa augmentasi dengan backbone ImageNet beku,
dari run `seed42_555d0f4708c2`. Bobot model dan fungsi inferensi dipertahankan dari paket
aplikasi lokal yang digunakan dalam penelitian. Akurasi uji Colab 91,11% dan macro-F1
0,9083 berasal dari evaluasi pada 551 foto uji; skor prediksi satu foto berbeda dari metrik itu.

## Hosting melalui Streamlit Community Cloud

1. Simpan isi folder ini di akar repositori GitHub. `app.py`, `prediksi.py`, dan
   `requirements.txt` harus sejajar dengan folder `model`, `contoh`, dan `.streamlit`.
2. Buka https://share.streamlit.io dan masuk menggunakan akun GitHub pemilik repositori.
3. Pilih Create app, pilih repositori, branch, dan entrypoint `app.py`.
4. Pada Advanced settings pilih Python 3.12, kemudian lakukan deploy.
5. Setelah status aplikasi berjalan, buka link aplikasinya dan periksa halaman awal,
   prediksi foto contoh, serta unduhan JSON sebelum link dibagikan.

Paket ini tidak menyertakan lingkungan Python Windows. Dependensi dipasang oleh server
melalui `requirements.txt`. Nama subdomain baru dapat dipastikan setelah deploy berhasil.

## Perbedaan dari paket lokal

- Pengaturan pengikatan ke 127.0.0.1 dihapus agar pengaturan server dapat mengikuti hosting.
- Teks bantuan unggah tidak lagi menyatakan foto diproses secara lokal; pada hosting,
  pemrosesan berlangsung pada server aplikasi.
- Model, praproses, urutan label, foto contoh, serta perhitungan prediksi tidak diubah.

## Batasan

Aplikasi selalu memilih satu dari lima kelas. Model belum memiliki mekanisme penolakan
menyeluruh untuk foto bukan bunga atau jenis bunga di luar lima kelas. Skor softmax tinggi
belum menjamin ketepatan label. Foto unggahan digunakan untuk pemrosesan dalam sesi;
aplikasi ini tidak menambahkan kode untuk menyimpan foto unggahan ke berkas atau melatih model.

Sumber serta lisensi foto contoh tercantum di LISENSI_FOTO.md. Paket ini tidak menyertakan
foto pribadi yang dicoba dalam percakapan.

## Identitas model

SHA-256: `7433fbbc9c80ba6708f5df36bb1e80e2ac279153038096471011ebc8f45304f2`

Dokumentasi deploy: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
