FROM python:3.11-slim

WORKDIR /app

# Install dependensi sistem untuk OpenCV dan kompilasi minimal
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Salin file requirements terlebih dahulu untuk caching layer Docker
COPY requirements.txt .

# Install dependensi Python
RUN pip install --no-cache-dir -U pip && \
    pip install --no-cache-dir -r requirements.txt

# Salin seluruh kode aplikasi, sampel gambar, dan bobot model
COPY . .

# Konfigurasi port Streamlit
EXPOSE 8501

# Healthcheck untuk memastikan web server Streamlit hidup
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Perintah menjalankan Streamlit
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
