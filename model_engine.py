import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
import matplotlib.cm as cm

IMG_SIZE = 224
DROPOUT_RATE = 0.5
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

# Bobot tidak disertakan di repo aplikasi ini (337 MB per berkas). Yang dipublikasikan di
# Hugging Face Hub hanya skenario usulan S5; bobot S1 (baseline) tidak diunggah.
HF_REPO_ID = "wkamdo/efficientnetb4-lesi-kulit-ham10000"
BOBOT_HF = {                                  # boleh diunduh dari HF Hub
    "S5": "weights/S5_seed1337_terbaik.weights.h5",
}
BOBOT_LOKAL = {                               # hanya dipakai kalau berkasnya ada di folder weights/
    "S1": "weights/S1_seed42_baseline.weights.h5",
}


def siapkan_bobot(nama="S5", folder_lokal="weights"):
    """Path berkas bobot untuk nama skenario.

    S5 diunduh dari Hugging Face Hub kalau belum ada salinan lokal.
    S1 tidak dipublikasikan: dipakai hanya kalau berkasnya tersedia di folder lokal.
    """
    if nama in BOBOT_HF:
        lokal = os.path.join(folder_lokal, os.path.basename(BOBOT_HF[nama]))
        if os.path.exists(lokal):
            return lokal
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id=HF_REPO_ID, filename=BOBOT_HF[nama])
    if nama in BOBOT_LOKAL:
        lokal = os.path.join(folder_lokal, os.path.basename(BOBOT_LOKAL[nama]))
        if os.path.exists(lokal):
            return lokal
        raise FileNotFoundError(
            f"Bobot {nama} tidak dipublikasikan di Hugging Face Hub. "
            f"Letakkan berkasnya di {lokal} kalau kamu memilikinya.")
    raise ValueError(f"skenario tidak dikenal: {nama} (pilihan: "
                     f"{list(BOBOT_HF) + list(BOBOT_LOKAL)})")


CLASS_DETAILS = {
    "akiec": {
        "nama_lengkap": "Actinic Keratoses / Intraepithelial Carcinoma (Bowen's disease)",
        "tipe": "Pra-Kanker / Ganas Awal",
        "bahaya": "Tinggi (Potensi berkembang menjadi Squamous Cell Carcinoma)",
        "deskripsi": "Lesi kulit berkerak atau bersisik akibat paparan sinar UV kronis. Memerlukan penanganan dermatologis segera."
    },
    "bcc": {
        "nama_lengkap": "Basal Cell Carcinoma",
        "tipe": "Kanker Kulit Ganas",
        "bahaya": "Sedang-Tinggi (Jarang bermetastasis tetapi destruktif lokal)",
        "deskripsi": "Bentuk kanker kulit paling umum yang tumbuh lambat dari lapisan basal epidermis. Memerlukan eksisi atau terapi medis."
    },
    "bkl": {
        "nama_lengkap": "Benign Keratosis-like Lesions",
        "tipe": "Jinak (Benign)",
        "bahaya": "Rendah (Non-kanker)",
        "deskripsi": "Kelompok lesi jinak meliputi keratosis seboroik, lentigo surya, dan keratosis mirip lichen planus. Tidak berbahaya."
    },
    "df": {
        "nama_lengkap": "Dermatofibroma",
        "tipe": "Jinak (Benign)",
        "bahaya": "Rendah (Non-kanker)",
        "deskripsi": "Tumor kulit jinak fibrosa mesenkimal yang sering muncul di ekstremitas bawah. Umumnya tidak memerlukan tindakan medis."
    },
    "mel": {
        "nama_lengkap": "Melanoma",
        "tipe": "Kanker Kulit Sangat Ganas",
        "bahaya": "SANGAT TINGGI (Risiko metastasis cepat ke organ lain)",
        "deskripsi": "Kanker kulit paling mematikan yang berkembang dari melanosit. Deteksi dini sangat krusial untuk menyelamatkan nyawa pasien."
    },
    "nv": {
        "nama_lengkap": "Melanocytic Nevi",
        "tipe": "Jinak (Benign)",
        "bahaya": "Rendah (Tahi lalat biasa)",
        "deskripsi": "Proliferasi jinak melanosit. Mayoritas tidak berbahaya, namun perubahan ukuran/warna (aturan ABCDE) harus selalu diawasi."
    },
    "vasc": {
        "nama_lengkap": "Vascular Lesions",
        "tipe": "Jinak (Benign)",
        "bahaya": "Rendah (Kelainan pembuluh darah)",
        "deskripsi": "Proliferasi jinak pembuluh darah seperti cherry angioma, angiokeratoma, atau granuloma piogenik. Jinak dan tidak ganas."
    }
}


def bangun_arsitektur():
    """Membangun arsitektur EfficientNetB4 sesuai proposal skripsi.

    `weights="imagenet"` WAJIB, bukan `None`: dengan `None` Keras tidak membangun
    lapisan input Rescaling yang ada pada model hasil pelatihan (backbone 474 vs
    475 layer), sehingga `load_weights()` memetakan bobot ke graf yang berbeda dan
    akurasi jatuh dari 0,8176 ke 0,6223 walau tanpa error. Bobot asli tetap ditimpa
    oleh berkas .weights.h5 setelahnya.
    """
    base = tf.keras.applications.EfficientNetB4(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    base.trainable = True
    inp = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = base(inp, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(DROPOUT_RATE)(x)
    out = layers.Dense(len(CLASSES), activation="softmax", dtype="float32")(x)
    model = tf.keras.Model(inp, out, name="EfficientNetB4_lesi_kulit")
    return model


def muat_model(weights_path):
    """Membangun arsitektur dan memuat bobot dari berkas .weights.h5.

    `weights_path` boleh berisi nama skenario ("S1" / "S5") — nanti dicari di folder lokal
    atau diunduh dari Hugging Face Hub — atau path berkas langsung.
    """
    if weights_path in BOBOT_HF or weights_path in BOBOT_LOKAL:
        weights_path = siapkan_bobot(weights_path)
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Berkas bobot model tidak ditemukan di: {weights_path}")
    
    model = bangun_arsitektur()
    model.load_weights(weights_path)
    return model


def praproses_clahe(img_rgb):
    """
    Menerapkan pipeline praproses CLAHE sesuai skripsi:
    1. Input RGB dalam rentang [0, 255]
    2. Resize ke 224x224 (cv2.INTER_AREA)
    3. Konversi ke ruang warna LAB
    4. Terapkan CLAHE pada kanal L (clipLimit=2.0, tileGridSize=(8, 8))
    5. Konversi kembali ke RGB [0, 255]
    """
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img_resized, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)
    
    lab_clahe = cv2.merge((l_clahe, a, b))
    img_enhanced = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)
    return img_enhanced


def bangun_gradcam_model(model):
    """
    Membangun model ekstraksi gradien untuk layer konvolusi terakhir (top_activation).
    """
    base = None
    for l in model.layers:
        if isinstance(l, tf.keras.Model):
            base = l
            break
    if base is None:
        raise ValueError("Backbone EfficientNetB4 tidak ditemukan di dalam model.")

    layer_target = None
    for l in reversed(base.layers):
        shp = getattr(l.output, "shape", None)
        if shp is not None and len(shp) == 4:
            layer_target = l
            break
    if layer_target is None:
        raise ValueError("Layer konvolusi terakhir tidak ditemukan.")

    sub = tf.keras.Model(inputs=base.input, outputs=[layer_target.output, base.output])

    head_layers = [l for l in model.layers if l is not base and not isinstance(l, tf.keras.layers.InputLayer)]

    inp_gc = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    conv_t, feat_t = sub(inp_gc)
    t = feat_t
    for l in head_layers:
        if isinstance(l, tf.keras.layers.Dropout):
            t = l(t, training=False)
        else:
            t = l(t)
            
    grad_model = tf.keras.Model(inputs=inp_gc, outputs=[conv_t, t])
    return grad_model


def hitung_gradcam(grad_model, img_clahe, kelas_target=None):
    """
    Menghitung heatmap Grad-CAM 224x224 untuk citra input.
    """
    img_batch = np.expand_dims(img_clahe, axis=0).astype(np.float32)
    
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_batch, training=False)
        if kelas_target is None:
            kelas_target = int(tf.argmax(preds[0]))
        skor = preds[:, kelas_target]
        
    grads = tape.gradient(skor, conv_out)
    if grads is None:
        return None, kelas_target, preds[0].numpy()
        
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heat = tf.reduce_sum(conv_out[0] * pooled, axis=-1)
    heat = tf.nn.relu(heat)
    
    max_heat = tf.reduce_max(heat)
    if max_heat > 0:
        heat = heat / max_heat
    else:
        heat = heat / (max_heat + 1e-10)
        
    heat = tf.image.resize(heat[..., tf.newaxis], (IMG_SIZE, IMG_SIZE))
    heatmap_2d = np.squeeze(heat.numpy())
    return heatmap_2d, kelas_target, preds[0].numpy()


def buat_superimposed(img_rgb, heatmap, alpha=0.45):
    """
    Menggabungkan heatmap berwarna JET di atas citra asli menggunakan OpenCV native.
    """
    heat_uint8 = np.uint8(255 * np.clip(heatmap, 0, 1))
    heat_color_bgr = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    heat_color_rgb = cv2.cvtColor(heat_color_bgr, cv2.COLOR_BGR2RGB)
    
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    superimposed = cv2.addWeighted(img_resized, 1 - alpha, heat_color_rgb, alpha, 0)
    return superimposed
