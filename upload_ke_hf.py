#!/usr/bin/env python3
"""Unggah bobot + model card ke Hugging Face Hub.

Dipakai setelah `hf auth login` (token milikmu sendiri; skrip ini tidak menyimpan kredensial).

Jalankan:
    python3 upload_ke_hf.py --cek          # hanya memeriksa, tidak mengunggah
    python3 upload_ke_hf.py                # unggah bobot + model card
"""
from __future__ import annotations

import argparse
import os
import sys

REPO_ID = "wkamdo/efficientnetb4-lesi-kulit-ham10000"
DIR = os.path.dirname(os.path.abspath(__file__))

BERKAS = {
    "weights/S5_seed1337_terbaik.weights.h5": os.path.join(DIR, "weights", "S5_seed1337_terbaik.weights.h5"),
    "weights/S1_seed42_baseline.weights.h5": os.path.join(DIR, "weights", "S1_seed42_baseline.weights.h5"),
    "README.md": os.path.join(DIR, "MODEL_CARD.md"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cek", action="store_true", help="hanya periksa berkas & login, tanpa mengunggah")
    a = ap.parse_args()

    hilang = [(n, p) for n, p in BERKAS.items() if not os.path.exists(p)]
    if hilang:
        print("berkas tidak ditemukan:")
        for n, p in hilang:
            print(f"  - {n}")
            print(f"    dicari di: {p}")
        return 1

    total = sum(os.path.getsize(p) for p in BERKAS.values())
    print(f"tujuan : {REPO_ID}")
    for n, p in BERKAS.items():
        print(f"  {n:52s} {os.path.getsize(p)/1024**2:7.1f} MB")
    print(f"  {'total':52s} {total/1024**2:7.1f} MB")

    try:
        from huggingface_hub import HfApi
        api = HfApi()
        siapa = api.whoami()
    except Exception as e:
        print("\nGAGAL memeriksa login:", type(e).__name__, e)
        print("jalankan dulu:  hf auth login")
        return 2

    nama = siapa.get("name") or siapa.get("fullname") or "?"
    print(f"\nlogin sebagai: {nama}")
    if not REPO_ID.startswith(str(nama)):
        print(f"peringatan: repo tujuan '{REPO_ID}' bukan milik akun '{nama}'")

    if a.cek:
        print("\nmode --cek: tidak ada yang diunggah.")
        return 0

    for nama_file, path in BERKAS.items():
        print(f"mengunggah {nama_file} ...", flush=True)
        api.upload_file(
            path_or_fileobj=path,
            path_in_repo=nama_file,
            repo_id=REPO_ID,
            repo_type="model",
        )
        print("  selesai")

    print("\nverifikasi berkas di repo:")
    for f in api.list_repo_files(REPO_ID, repo_type="model"):
        print("  -", f)
    print(f"\nselesai: https://huggingface.co/{REPO_ID}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
