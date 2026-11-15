.PHONY: test run docker

test:                 ## uji logika pemuatan bobot + kebersihan repo (tanpa TensorFlow)
	python3 -m unittest discover

run:                  ## jalankan aplikasi demo secara lokal
	streamlit run app.py

docker:               ## jalankan lewat Docker Compose
	docker compose up --build
