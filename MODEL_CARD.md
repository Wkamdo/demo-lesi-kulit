---
license: cc-by-nc-4.0
library_name: keras
pipeline_tag: image-classification
tags:
  - skin-lesion
  - ham10000
  - efficientnet
  - keras
  - grad-cam
  - skripsi
---

# EfficientNetB4 — Klasifikasi 7 Kelas Lesi Kulit (HAM10000)

Bobot hasil eksperimen skripsi: klasifikasi multi-kelas lesi kulit pada dataset HAM10000
dengan EfficientNetB4 (transfer learning) dan desain faktorial 2 × 2
(class weight × focal loss).

Repositori ini **hanya berisi bobot** untuk keperluan demo. Kode pelatihan, split beku,
45 luaran run, dan pengujian angkanya ada di repositori GitHub terpisah
(lihat bagian *Konteks eksperimen*).

## Berkas bobot

| Berkas | Skenario | Seed | Macro F1 (uji) | Accuracy (uji) | Macro F1 validasi |
|---|---|---:|---:|---:|---:|
| `weights/S5_seed1337_terbaik.weights.h5` | S5 — class weight + focal loss (usulan) | 1337 | **0,6544** | 0,8146 | 0,6736 |

Angka di atas dibaca langsung dari berkas `hasil.json` run tersebut, bukan dari ingatan.
Konteks skenario (rerata 9 seed): S5 = 0,6558 ± 0,0335 · ROC-AUC makro = 0,9582 ± 0,0022.

**Kenapa S5 (dan kenapa S1 tidak disertakan).** Skenario usulan penelitian ini adalah **S5**
(class weight + focal loss). Dasar pemilihannya adalah **ROC-AUC**: nilainya naik monoton dari
S1 ke S5 dengan keragaman yang menyempit — S1 0,9553 ± 0,0072 → S5 0,9582 ± 0,0022. Macro F1
tertinggi memang dipegang baseline S1 (0,6768 vs 0,6558), tetapi penurunan itu berasal dari
pergeseran kalibrasi dan ambang keputusan, bukan hilangnya kemampuan diskriminatif. Karena
itu S5 yang diposisikan sebagai model usulan, sedangkan S1 cukup dilaporkan sebagai pembanding
di naskah dan tidak disertakan di sini.

**Catatan tentang seed.** Bobot yang tersedia di sini adalah S5 **seed 1337**
(AUC 0,9583 · macro F1 uji 0,6544 · accuracy 0,8146) — praktis pada rata-rata S5
(0,9582). Visualisasi Grad-CAM pada Bab IV memakai S5 **seed 424242**
(AUC 0,9581 · val F1 0,6901) yang berkas bobotnya tidak tersedia.
Keduanya skenario S5; selisih AUC-nya 0,0002.

## Cara memakai

Berkas ini menyimpan **bobot saja** (`save_weights`), bukan model utuh. Jadi arsitektur harus
dibangun dulu, baru bobotnya dimuat:

```python
import tensorflow as tf
from tensorflow.keras import layers

IMG_SIZE = 224
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

base = tf.keras.applications.EfficientNetB4(
    input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=None)
base.trainable = True
inp = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
x = base(inp, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.5)(x)
out = layers.Dense(len(CLASSES), activation="softmax", dtype="float32")(x)
model = tf.keras.Model(inp, out, name="EfficientNetB4_lesi_kulit")

model.load_weights("weights/S5_seed1337_terbaik.weights.h5")
```

Pra-pemrosesan gambar harus sama seperti saat pelatihan: resize 224 × 224 dengan
`cv2.INTER_AREA`, lalu CLAHE (`clipLimit=2.0`, `tileGridSize=(8, 8)`) pada kanal L ruang warna
LAB, dan piksel **tetap** pada rentang 0–255 — pembagian 1/255 dilakukan oleh layer praproses
di dalam EfficientNetB4, jadi jangan dibagi dua kali.

Mengunduh dari sisi program:

```python
from huggingface_hub import hf_hub_download
path = hf_hub_download(
    repo_id="wkamdo/efficientnetb4-lesi-kulit-ham10000",
    filename="weights/S5_seed1337_terbaik.weights.h5")
```

## Konteks eksperimen

- Dataset: HAM10000 — 10.015 citra dermoskopi, 7.470 lesi, 7 kelas
- Pembagian data: level `lesion_id` (tanpa kebocoran antar subset), stratified, seed 42, dibekukan
- Pelatihan: 5 skenario × 9 seed = 45 run; total 84,0 jam GPU, 1.155 epoch
- Metrik utama macro F1 (bukan accuracy), karena kelas nv mendominasi 67,5% data uji
- Uji Friedman χ² = 19,9111 (p = 0,00052); post-hoc Wilcoxon + koreksi Holm

## Lisensi dan atribusi

- Dataset **HAM10000**: Tschandl, P., Rosendahl, C., & Kittler, H. (2018), *Scientific Data* 5, 180161 —
  dirilis dengan lisensi **CC BY-NC 4.0** (atribusi wajib, **non-komersial**).
- Bobot di repositori ini adalah karya turunan dari dataset tersebut, sehingga
  **mengikuti lisensi yang sama: `cc-by-nc-4.0`** — bukan MIT/Apache.
- Penggunaan yang diizinkan: penelitian, pendidikan, dan demonstrasi non-komersial, dengan
  atribusi ke penulis dataset dan ke penelitian ini.

## Batasan

- Citra masukan adalah **foto dermoskopi** (lensa pembesar), bukan foto kamera ponsel.
- Resolusi kerja 224 × 224; detail halus lesi sebagian hilang — inilah salah satu penyebab
  kesalahan klasifikasi antar kelas yang morfologinya mirip (mel, bkl, nv).
- Kelas `df` (115 citra) dan `vasc` (142 citra) sangat sedikit, sehingga metriknya berinterval
  kepercayaan lebar.
- Keluaran model ini **bukan diagnosis medis** dan tidak boleh dipakai sebagai dasar
  keputusan klinis.
