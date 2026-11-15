@echo off
echo ========================================================
echo Membangun dan Menjalankan Web Streamlit via Docker...
echo ========================================================

docker compose up -d --build

echo.
echo ========================================================
echo Aplikasi berhasil dinyalakan!
echo Silakan buka browser di: http://localhost:8501
echo Untuk mematikan ketik: docker compose down
echo ========================================================
pause
