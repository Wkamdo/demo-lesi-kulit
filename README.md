# Aplikasi Web Demonstrasi Skripsi: Klasifikasi Lesi Kulit HAM10000 dengan Explainable AI (Grad-CAM)

Aplikasi berbasis web ini dibuat menggunakan **Streamlit** dan **TensorFlow/Keras** untuk menguji dan mendemonstrasikan model klasifikasi 7 kelas lesi kulit dataset HAM10000 hasil penelitian skripsi, lengkap dengan visualisasi atensi **Grad-CAM (Explainable AI)**.

> **Bobot model tidak disertakan di repositori ini.** Setiap berkas 337 MB, jadi disimpan di
> Hugging Face Hub: [`wkamdo/efficientnetb4-lesi-kulit-ham10000`](https://huggingface.co/wkamdo/efficientnetb4-lesi-kulit-ham10000)
> (lisensi `cc-by-nc-4.0`). Yang dipublikasikan **hanya bobot skenario usulan S5**; aplikasi
> mengunduhnya otomatis saat pertama dijalankan, lalu di-cache. Bobot S1 (baseline) tidak
> diunggah — pilihan itu tetap ada di antarmuka dan hanya bekerja kalau kamu menaruh berkasnya
> sendiri di folder `weights/`.

---


## 🌟 Fitur Utama
1. **Dua Pilihan Model Penelitian:**
   - **Skenario S5 (Usulan Utama):** EfficientNetB4 + Class Weight + Focal Loss (`weights/S5_seed1337_terbaik.weights.h5`).
   - **Skenario S1 (Baseline):** EfficientNetB4 Baseline Standar Cross-Entropy (`weights/S1_seed42_baseline.weights.h5`).
2. **Praproses Otomatis CLAHE:**
   - Gambar otomatis diproses dengan CLAHE (*Contrast Limited Adaptive Histogram Equalization*, `clipLimit=2.0`, `tileGridSize=(8,8)` pada kanal L ruang warna LAB) persis seperti saat pelatihan model.
3. **Visualisasi Atensi Grad-CAM:**
   - Mengekstrak gradien dari layer konvolusi terakhir (`top_activation`) pada backbone EfficientNetB4.
   - Menghasilkan heatmap atensi berwarna yang dioverlay di atas foto lesi kulit untuk menunjukkan fitur apa yang dilihat model dalam mendiagnosis.
4. **Distribusi Probabilitas 7 Kelas:**
   - Tabel dan bar chart interaktif untuk melihat persentase keyakinan model terhadap seluruh 7 kelas lesi kulit (Melanoma, Basal Cell Carcinoma, Actinic Keratoses, Benign Keratosis, Dermatofibroma, Melanocytic Nevi, Vascular Lesion).
5. **Sudah Disertakan 28 Sampel Citra Uji HAM10000:**
   - Penguji tidak perlu mencari foto sendiri; sudah disediakan 4 contoh foto nyata untuk masing-masing kelas (total 28 citra) di folder `samples-test/` yang bisa langsung dipilih dari menu dropdown.
   - Ke-28 citra itu diambil dari testing set (tidak pernah dipakai saat pelatihan), jadi demo menunjukkan performa model pada data uji yang sebenarnya.
   - Sebagian citra itu memang diprediksi salah oleh model (mis. melanoma terbaca sebagai nevi/keratosis) — itu keterbatasan model yang juga terlihat pada confusion matrix di Bab IV, bukan bug aplikasi.

---

## 🚀 Cara Menjalankan Menggunakan Docker (Rekomendasi)

Aplikasi ini sudah dipaketkan ke dalam Docker container sehingga tidak memerlukan instalasi dependensi Python yang rumit di komputer lokal.

### Langkah 1: Jalankan Container
Cukup jalankan satu perintah berikut di terminal (WSL/Linux):
```bash
bash run.sh
```
Atau jika berada di Windows (Command Prompt / PowerShell):
```cmd
run.bat
```
*(Atau ketik manual: `docker compose up -d --build`)*

### Langkah 2: Buka Aplikasi
Setelah proses build selesai, buka browser dan akses alamat:
👉 **[http://localhost:8501](http://localhost:8501)**

### Perintah Berguna Lainnya:
- Melihat log aplikasi:
  ```bash
  docker logs -f skripsi-lesi-kulit-web
  ```
- Menghentikan aplikasi:
  ```bash
  docker compose down
  ```

---

## 💻 Cara Menjalankan Secara Native (Tanpa Docker)

Jika kamu ingin menjalankan langsung menggunakan Python lokal:

1. Buat dan aktifkan virtual environment (Python 3.10 atau 3.11 disarankan):
   ```bash
   python -m venv venv
   source venv/bin/activate  # Di Windows: venv\Scripts\activate
   ```
2. Pasang dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```

---

## 📁 Struktur Direktori
```text
streamlit-lesi-kulit/
├── app.py                      # Kode antarmuka UI Streamlit utama
├── model_engine.py             # Logika arsitektur EfficientNetB4, CLAHE, & Grad-CAM
├── requirements.txt            # Daftar pustaka Python
├── Dockerfile                  # Konfigurasi image Docker
├── docker-compose.yml          # Konfigurasi container service
├── run.sh                      # Skrip peluncur cepat (Linux/WSL)
├── run.bat                     # Skrip peluncur cepat (Windows)
├── samples-test/               # 28 sampel citra UJI HAM10000 yang dipakai demo (4 per kelas: akiec, bcc, bkl, df, mel, nv, vasc)
├── samples/                    # 7 citra LATIH (tidak dipakai demo; disimpan hanya sebagai arsip)
├── tests/                      # Uji logika pemuatan bobot (tanpa TensorFlow)
├── Makefile                    # make test / make run / make docker
└── weights/                    # opsional — diunduh otomatis dari HF Hub
    ├── S5_seed1337_terbaik.weights.h5   # skenario usulan S5 (macro F1 uji 0,6544)
    └── S1_seed42_baseline.weights.h5    # baseline S1 (macro F1 uji 0,6890)
```

## 🧪 Uji

```bash
make test        # 10 uji: pemetaan bobot lokal/HF, validasi skenario, kebersihan repo
```
