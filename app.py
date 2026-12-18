import os
import glob
import streamlit as st
import numpy as np
from PIL import Image
import pandas as pd
import model_engine as engine

st.set_page_config(
    page_title="Klasifikasi Lesi Kulit & Explainable AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F3F4F6;
        border-radius: 8px;
        padding: 16px;
        border-left: 4px solid #3B82F6;
        margin-bottom: 12px;
    }
    .danger-card {
        background-color: #FEF2F2;
        border-radius: 8px;
        padding: 16px;
        border-left: 4px solid #EF4444;
        margin-bottom: 12px;
    }
    .safe-card {
        background-color: #F0FDF4;
        border-radius: 8px;
        padding: 16px;
        border-left: 4px solid #10B981;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_all_models(weights_path):
    """Cache loading model dan grad-cam extractor agar cepat saat inferensi."""
    model = engine.muat_model(weights_path)
    grad_model = engine.bangun_gradcam_model(model)
    return model, grad_model


# -------------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/color/96/dermatology.png", width=64)
    st.title("Pengaturan Model")
    
    # 1. Pilih Model
    # Angka pada label = metrik run yang bobotnya BENAR-BENAR dimuat di aplikasi
    # (satu run), bukan agregat 9 seed yang dilaporkan di Bab IV.
    model_options = {
        "S5 — Class Weight + Focal Loss (seed 1337 | val F1 0,6736 | test F1 0,6544)": "S5",
        "S1 — Baseline cross-entropy (seed 42 | val F1 0,6588 | test F1 0,6890)": "S1",
    }
    
    pilihan_model = st.selectbox(
        "Pilih Varian Model:",
        options=list(model_options.keys()),
        index=0
    )
    # S5 diunduh otomatis dari Hugging Face Hub kalau belum ada di folder weights/.
    try:
        weights_file = engine.siapkan_bobot(model_options[pilihan_model])
    except (FileNotFoundError, ValueError) as e:
        st.error(str(e))
        st.stop()
        
    st.info(f"Model aktif: **{pilihan_model.split('(')[0].strip()}**\n\nArsitektur: **EfficientNetB4** (Full Fine-tuning)\n\n"
            "Angka pada nama model adalah metrik **run tunggal** yang bobotnya dimuat di sini. "
            "Hasil penelitian di Bab IV adalah agregat 9 seed (lihat tab Metrik).")
    
    st.markdown("---")
    st.subheader("Pilih Sumber Citra")
    sumber_citra = st.radio(
        "Metode Input:",
        ["Unggah Citra Sendiri", "Pilih dari Sampel Dataset HAM10000"]
    )
    
    img_input = None
    label_info = ""
    
    if sumber_citra == "Unggah Citra Sendiri":
        uploaded_file = st.file_uploader(
            "Unggah foto dermoskopi (JPG/PNG):",
            type=["jpg", "jpeg", "png"]
        )
        if uploaded_file is not None:
            img_input = Image.open(uploaded_file).convert("RGB")
            label_info = f"File: {uploaded_file.name}"
    else:
        sample_files = sorted(glob.glob("samples-test/*.jpg"))
        if sample_files:
            sample_names = [os.path.basename(f) for f in sample_files]
            sample_choice = st.selectbox(
                "Pilih Sampel Citra Uji:",
                options=sample_names,
                index=4  # buka demo dengan kasus yang model klasifikasi BENAR (bcc).
                         # Semua citra uji tetap bisa dipilih; jangan klaim semuanya benar.
            )
            selected_path = os.path.join("samples-test", sample_choice)
            img_input = Image.open(selected_path).convert("RGB")
            label_info = f"Sampel Uji: {sample_choice}"
            st.caption(
                "Semua sampel berasal dari **testing set** (tidak dipakai saat pelatihan). "
                "Sebagian prediksinya bisa salah — itu keterbatasan model yang tampak juga pada "
                "confusion matrix di Bab IV, bukan kesalahan aplikasi."
            )
        else:
            st.warning("Folder `samples-test/` kosong.")
            
    st.markdown("---")
    st.caption("Skripsi: Klasifikasi Multi-Kelas Lesi Kulit HAM10000 dengan EfficientNetB4 dan Explainable AI (Grad-CAM)")


# -------------------------------------------------------------
# MAIN CONTENT
# -------------------------------------------------------------
st.markdown('<div class="main-header">Deteksi & Klasifikasi Lesi Kulit (HAM10000)</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Demonstrasi Model Deep Learning EfficientNetB4 dengan Explainable AI (Grad-CAM)</div>', unsafe_allow_html=True)

if img_input is None:
    st.info("👈 Silakan unggah foto lesi kulit atau pilih sampel citra dari menu di bilah sisi kiri untuk memulai pengujian.")
    
    st.markdown("### Daftar 7 Kelas Lesi Kulit HAM10000:")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        - **`mel` (Melanoma):** Kanker ganas melanotik (sangat berbahaya).
        - **`bcc` (Basal Cell Carcinoma):** Kanker kulit non-melanoma paling umum.
        - **`akiec` (Actinic Keratoses):** Lesi pra-kanker / karsinoma intraepitelial.
        - **`bkl` (Benign Keratosis-like):** Lesi jinak (keratosis seboroik / lentigo).
        """)
    with col2:
        st.markdown("""
        - **`df` (Dermatofibroma):** Tumor jinak jaringan mesenkimal (minoritas).
        - **`vasc` (Vascular Lesions):** Kelainan pembuluh darah jinak (minoritas).
        - **`nv` (Melanocytic Nevi):** Tahi lalat biasa (kelas mayoritas ~67%).
        """)
    st.stop()

# Load model via cache
with st.spinner("Memuat model dan bobot neural network..."):
    model, grad_model = load_all_models(weights_file)

# Preprocessing
img_np = np.array(img_input)
img_clahe = engine.praproses_clahe(img_np)

# Inferensi & Grad-CAM
with st.spinner("Menghitung prediksi dan menghasilkan heatmap Grad-CAM..."):
    heatmap, pred_idx, all_probs = engine.hitung_gradcam(grad_model, img_clahe)
    superimposed = engine.buat_superimposed(img_clahe, heatmap, alpha=0.45)

pred_class = engine.CLASSES[pred_idx]
pred_conf = all_probs[pred_idx] * 100
info_kelas = engine.CLASS_DETAILS[pred_class]

# Layout Hasil
st.markdown("---")
tab1, tab2, tab3, tab4 = st.tabs([
    "🖼️ Visualisasi & Explainable AI (Grad-CAM)",
    "📊 Distribusi Probabilitas 7 Kelas",
    "🩺 Informasi Klinis & Interpretasi Medis",
    "📈 Evaluasi & Metrik Model Skripsi"
])

# -------------------------------------------------------------
# TAB 1: VISUALISASI
# -------------------------------------------------------------
with tab1:
    # Summary Banner
    is_ganas = pred_class in ["mel", "akiec", "bcc"]
    card_class = "danger-card" if is_ganas else "safe-card"
    status_icon = "⚠️" if is_ganas else "✅"
    
    st.markdown(f"""
    <div class="{card_class}">
        <h3>{status_icon} Hasil Prediksi: <b>{info_kelas['nama_lengkap']}</b> ({pred_class.upper()})</h3>
        <p>Tingkat Keyakinan (Confidence): <b>{pred_conf:.2f}%</b> &nbsp;|&nbsp; Kategori: <b>{info_kelas['tipe']}</b> &nbsp;|&nbsp; Tingkat Bahaya: <b>{info_kelas['bahaya']}</b></p>
    </div>
    """, unsafe_allow_html=True)
    
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.subheader("1. Citra Asli (Original)")
        st.image(img_input, use_container_width=True, caption=label_info)
        
    with col_b:
        st.subheader("2. Praproses CLAHE")
        st.image(img_clahe, use_container_width=True, caption="Peningkatan Kontras CLAHE (clipLimit=2.0, tile 8x8)")
        
    with col_c:
        st.subheader("3. Explainable AI (Grad-CAM)")
        st.image(superimposed, use_container_width=True, caption=f"Area Fokus Atensi Layer top_activation untuk Kelas {pred_class.upper()}")
        
    st.caption("Penjelasan Grad-CAM: Area berwarna **merah hingga kuning** menunjukkan bagian fitur lesi kulit yang paling dipertimbangkan oleh model EfficientNetB4 dalam mengambil keputusan klasifikasi.")

# -------------------------------------------------------------
# TAB 2: PROBABILITAS
# -------------------------------------------------------------
with tab2:
    st.subheader("Distribusi Probabilitas Kelas")
    
    df_probs = pd.DataFrame({
        "Kode": [c.upper() for c in engine.CLASSES],
        "Nama Penyakit": [engine.CLASS_DETAILS[c]["nama_lengkap"] for c in engine.CLASSES],
        "Probabilitas (%)": [p * 100 for p in all_probs],
        "Status": [engine.CLASS_DETAILS[c]["tipe"] for c in engine.CLASSES]
    }).sort_values(by="Probabilitas (%)", ascending=False)
    
    st.dataframe(
        df_probs.style.format({"Probabilitas (%)": "{:.2f}%"}),
        use_container_width=True,
        hide_index=True
    )
    
    st.bar_chart(
        data=df_probs.set_index("Kode")["Probabilitas (%)"]
    )

# -------------------------------------------------------------
# TAB 3: INFORMASI KLINIS
# -------------------------------------------------------------
with tab3:
    st.subheader(f"Detail Medis: {info_kelas['nama_lengkap']}")
    st.write(info_kelas["deskripsi"])
    
    st.markdown("#### Rekomendasi Klinis:")
    if is_ganas:
        st.warning("""
        - **Tindakan Lanjutan:** Segera konsultasikan dengan Dokter Spesialis Dermatologi dan Venereologi (Sp.D.V.E).
        - **Pemeriksaan Standar:** Disarankan melakukan biopsi lesi kulit atau pemeriksaan histopatologi untuk konfirmasi definitif.
        - **Peringatan:** Model AI ini berfungsi sebagai sistem pendukung keputusan skrining awal (Computer-Aided Diagnosis), bukan sebagai penentu vonis medis akhir.
        """)
    else:
        st.success("""
        - **Kategori Jinak:** Lesi teridentifikasi sebagai varian non-kanker jinak.
        - **Rekomendasi:** Lakukan pemantauan mandiri secara berkala menggunakan panduan ABCDE (Asymmetry, Border, Color, Diameter, Evolving). Jika terjadi perubahan bentuk atau perdarahan, segera periksakan ke fasilitas kesehatan.
        """)

# -------------------------------------------------------------
# TAB 4: METRIK MODEL SKRIPSI
# -------------------------------------------------------------
with tab4:
    st.subheader("Perbandingan Kinerja Metrik Skripsi (Agregat 9 Seed per Skenario)")

    st.markdown("""
    Tabel di bawah adalah **agregat 9 seed** yang dilaporkan di Bab IV (Tabel 4.2).
    Model yang dimuat aplikasi ini hanya **satu run** dari S5 (seed 1337), sehingga metriknya
    tidak harus sama dengan rata-rata sembilan seed di tabel.
    """)

    tabel_metrik = pd.DataFrame({
        "Skenario": ["S1 (Baseline)", "S2 (+ data-level)", "S3 (+ class weight)",
                     "S4 (+ focal loss)", "S5 (usulan utama: CW + focal)"],
        "Test Macro F1 (Mean ± SD)": ["0.6768 ± 0.0111", "0.6135 ± 0.0271",
                                      "0.6634 ± 0.0227", "0.6252 ± 0.0203",
                                      "0.6558 ± 0.0335"],
        "Komponen yang ditambahkan": [
            "Tidak ada — cross-entropy standar",
            "Augmentasi geometris + MixUp/selective oversampling minoritas",
            "Class weight inverse-frequency (clamp 1–20) di dalam loss",
            "Focal loss (gamma 2,0; alpha 1,0) pada label lunak MixUp",
            "Class weight + focal loss sekaligus"
        ]
    })

    st.table(tabel_metrik)
    st.caption(
        "Macro F1 tertinggi justru dimiliki S1 (0,6768). S5 unggul pada AUC makro (0,9582 vs 0,9553) "
        "dan pada run terbaik dari seluruh 45 run (0,7108, seed 271828). Uji Wilcoxon–Holm: S2 dan S4 "
        "signifikan lebih rendah dari S1; S3 dan S5 tidak berbeda signifikan dari S1."
    )
