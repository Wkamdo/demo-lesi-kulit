"""Uji logika pemuatan bobot folder demo — tanpa TensorFlow.

TensorFlow tidak terpasang di mesin ini, jadi `model_engine` diimpor dengan modul tiruan.
Yang diuji adalah logika kita sendiri: pemilihan berkas (lokal vs Hugging Face), validasi nama
skenario, dan kebersihan folder (tidak ada berkas yang seharusnya tidak di-commit).

Jalankan:  make test   (atau python3 -m unittest discover)
"""
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.dont_write_bytecode = True            # jangan tinggalkan jejak __pycache__ di folder demo
DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tiruan(nama, **attrs):
    m = types.ModuleType(nama)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[nama] = m
    return m


# TensorFlow / OpenCV / matplotlib tidak dipakai di uji ini — cukup tiruan.
_tf = _tiruan("tensorflow")
_tf.keras = _tiruan("tensorflow.keras", layers=_tiruan("tensorflow.keras.layers"))
_tiruan("cv2", COLOR_RGB2LAB=0, COLOR_LAB2RGB=0, INTER_AREA=0)
_tiruan("matplotlib")
_tiruan("matplotlib.cm")
_tiruan("numpy")

spec = importlib.util.spec_from_file_location("model_engine", os.path.join(DIR, "model_engine.py"))
me = importlib.util.module_from_spec(spec)
spec.loader.exec_module(me)


class UjiKonstanta(unittest.TestCase):
    def test_repo_tujuan(self):
        self.assertEqual(me.HF_REPO_ID, "wkamdo/efficientnetb4-lesi-kulit-ham10000")

    def test_hanya_s5_yang_dipublikasikan(self):
        self.assertEqual(set(me.BOBOT_HF), {"S5"})
        self.assertTrue(me.BOBOT_HF["S5"].endswith("S5_seed1337_terbaik.weights.h5"))

    def test_s1_hanya_lokal(self):
        self.assertEqual(set(me.BOBOT_LOKAL), {"S1"})
        self.assertTrue(me.BOBOT_LOKAL["S1"].endswith("S1_seed42_baseline.weights.h5"))


class UjiSiapkanBobot(unittest.TestCase):
    def test_pakai_lokal_kalau_ada(self):
        with tempfile.TemporaryDirectory(prefix="hermes-demo-") as td:
            lokal = os.path.join(td, os.path.basename(me.BOBOT_HF["S5"]))
            Path(lokal).write_bytes(b"x")
            self.assertEqual(me.siapkan_bobot("S5", folder_lokal=td), lokal)

    def test_unduh_kalau_tidak_ada(self):
        panggilan = {}
        modul = _tiruan("huggingface_hub")

        def hf_hub_download(**kw):
            panggilan.update(kw)
            return "/tmp/palsu.weights.h5"

        modul.hf_hub_download = hf_hub_download
        with tempfile.TemporaryDirectory(prefix="hermes-demo-") as td:
            dapat = me.siapkan_bobot("S5", folder_lokal=td)
        self.assertEqual(dapat, "/tmp/palsu.weights.h5")
        self.assertEqual(panggilan.get("repo_id"), me.HF_REPO_ID)
        self.assertEqual(panggilan.get("filename"), me.BOBOT_HF["S5"])

    def test_s1_tanpa_berkas_ditolak_dengan_pesan_jelas(self):
        with tempfile.TemporaryDirectory(prefix="hermes-demo-") as td:
            with self.assertRaises(FileNotFoundError) as cm:
                me.siapkan_bobot("S1", folder_lokal=td)
        self.assertIn("tidak dipublikasikan", str(cm.exception))

    def test_s1_pakai_lokal_kalau_ada(self):
        with tempfile.TemporaryDirectory(prefix="hermes-demo-") as td:
            lokal = os.path.join(td, os.path.basename(me.BOBOT_LOKAL["S1"]))
            Path(lokal).write_bytes(b"x")
            self.assertEqual(me.siapkan_bobot("S1", folder_lokal=td), lokal)

    def test_skenario_asing_ditolak(self):
        with self.assertRaises(ValueError) as cm:
            me.siapkan_bobot("S9")
        self.assertIn("S9", str(cm.exception))

    def test_muat_model_menerima_nama_skenario(self):
        sumber = Path(DIR, "model_engine.py").read_text(encoding="utf-8")
        self.assertIn("if weights_path in BOBOT_HF or weights_path in BOBOT_LOKAL:", sumber)
        self.assertIn("FileNotFoundError", sumber)     # fallback path tetap ada


class UjiArsitektur(unittest.TestCase):
    def test_backbone_dibangun_dengan_bobot_pratlatih(self):
        # weights=None membuat Keras melewati lapisan Rescaling input (474 vs 475 layer pada
        # model hasil pelatihan), sehingga load_weights() menaruh bobot ke graf lain TANPA
        # error: akurasi jatuh 0,8176 -> 0,6223. Jangan dikembalikan ke None.
        sumber = Path(DIR, "model_engine.py").read_text(encoding="utf-8")
        badan = sumber.split("def bangun_arsitektur")[1].split("\ndef ")[0]
        self.assertTrue('weights="imagenet"' in badan and "weights=None" not in badan,
                        'bangun_arsitektur() wajib weights="imagenet"')


class UjiKebersihanRepo(unittest.TestCase):
    def test_tidak_ada_berkas_cadangan(self):
        self.assertFalse(os.path.exists(os.path.join(DIR, "app.py.bak-sebelum-label-jujur")))

    def test_demo_memakai_citra_uji(self):
        # Revisi penguji: demo tidak boleh menampilkan citra latih. app.py wajib membaca
        # samples-test/ (28 citra testing set), bukan samples/ (7 citra training set).
        sumber = Path(DIR, "app.py").read_text(encoding="utf-8")
        self.assertIn('glob.glob("samples-test/*.jpg")', sumber)
        self.assertNotIn('glob.glob("samples/*.jpg")', sumber)
        self.assertNotIn('os.path.join("samples", sample_choice)', sumber)
        for nama in os.listdir(os.path.join(DIR, "samples-test")):
            self.assertTrue(nama.lower().endswith((".jpg", ".jpeg", ".png")), nama)
        self.assertEqual(len(os.listdir(os.path.join(DIR, "samples-test"))), 28)

    def test_tidak_ada_berkas_cache_yang_lolos_ke_commit(self):
        # __pycache__ memang bisa muncul saat menjalankan uji; yang penting .gitignore menutupnya
        # (diperiksa di test_gitignore...). Di sini yang dijaga: tidak ada sisa cadangan manual.
        sisa = [n for n in os.listdir(DIR) if n.endswith((".bak", ".tmp", ".orig"))]
        self.assertEqual(sisa, [])

    def test_gitignore_menutup_bobot_dan_kredensial(self):
        isi = Path(DIR, ".gitignore").read_text(encoding="utf-8")
        for pola in ("weights/", "weights-ramping/", "*.weights.h5", "__pycache__/", ".env"):
            self.assertIn(pola, isi, f".gitignore tidak memuat {pola}")

    def test_requirements_memuat_huggingface_hub(self):
        isi = Path(DIR, "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("huggingface_hub", isi)


if __name__ == "__main__":
    unittest.main(verbosity=2)
