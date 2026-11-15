#!/usr/bin/env bash
set -e

echo "=== Menjalankan Web Streamlit Lesi Kulit via Docker ==="
docker compose up -d --build

echo ""
echo "=========================================================="
echo "🚀 Aplikasi berhasil dijalankan!"
echo "Buka di browser: http://localhost:8501"
echo "Untuk melihat log: docker logs -f skripsi-lesi-kulit-web"
echo "Untuk mematikan: docker compose down"
echo "=========================================================="
