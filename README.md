# RitmaGula Multimodal AI v2

Implementasi riset end-to-end untuk skrining awal risiko disglikemia dari foto makanan,
aktivitas tujuh/empat belas hari, jurnal nutrisi terkonfirmasi, dan profil minimum.
Sistem ini **bukan alat diagnosis**. Semua artifact menetapkan
`clinical_use_allowed=false`; model dan dataset berlisensi nonkomersial tidak boleh
dipakai secara komersial.

## Status implementasi yang jujur

Pipeline tidak memakai kohort, gambar, peserta, SMOTE, atau label sintetis. Baseline
risiko telah dilatih pada NHANES 2011–2012 dan dibekukan sebelum satu kali evaluasi
temporal pada NHANES 2013–2014. AUROC eksternal 0,722 dan sensitivitas 0,842 belum
mencapai gate 0,75/0,85; karena itu artifact tetap berstatus eksperimen, meskipun gate
kalibrasi, spesifisitas, conformal coverage, dan subgroup yang dapat dinilai lulus.

Komponen food menggunakan sumber nyata dengan provenance checksum. Kedua tautan
Dropbox In-TFK yang diterbitkan penulis sudah dihapus saat diakses 2026-08-03. Kode
tidak diam-diam menggantinya: fallback `Indonesian Food Image` dari Mendeley dicatat
eksplisit dan memakai klaster perceptual-hash untuk mencegah near-duplicate leakage.
Hasil food terbaru ada di `reports/food_recognition_metrics.json` setelah training.
Pada release ini recognition gagal gate (macro-F1 0,616; top-3 0,854), dan nutrition
CGMacros juga gagal (calorie MAE 293,6 kcal; MAPE 74,7%; bias −230,9 kcal). Keduanya
tetap eksperimen; karena tidak ada model food-presence/recognition yang dipromosikan,
`food-api` sengaja berstatus not-ready daripada menyajikan estimasi yang belum layak.

## Arsitektur

```text
foto -> quality gate -> segmenter (bila lolos gate) -> top-3 food recognizer
     -> nutrition ensemble + interval 90% -> konfirmasi pengguna
     -> jurnal 14 hari -> 2 x window tujuh hari -> weighted ensemble
     -> temperature scaling -> conformal set / abstention -> respons risiko
```

Layanan dipisah menjadi `food-api` dan `risk-api`. Inference hanya menggunakan
ONNX Runtime CPU; PyTorch dibutuhkan saat training, bukan pada request path.

## Menjalankan native

Python 3.12 direkomendasikan.

```powershell
cd model
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements-dev.txt
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe scripts\create_example_payloads.py
.venv\Scripts\python.exe scripts\smoke_test.py
.venv\Scripts\python.exe -m pytest -q
```

Risk API:

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m uvicorn ritmagula.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Food API:

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m uvicorn ritmagula.food_api:app --host 127.0.0.1 --port 8001 --no-access-log
```

Gunakan `X-API-Key` bila `RITMAGULA_API_KEY` diatur. Semua respons prediksi membawa
`request_id`, `Cache-Control: no-store`, dan `clinical_use_allowed=false`.

## Menjalankan dengan Compose

```powershell
Copy-Item .env.example .env
docker compose config
docker compose up --build
```

- risk: `http://localhost:8000/v2/health`
- food: `http://localhost:8001/v2/health`
- OpenAPI: `contracts/openapi-risk-v2.json` dan `contracts/openapi-food-v2.json`

Container berjalan sebagai user non-root, read-only, `no-new-privileges`, seluruh
Linux capabilities dibuang, access log dimatikan, dan foto tidak ditulis ke disk.

## Data nyata dan provenance

Raw data dan hasil ekstraksi tidak masuk Git. Downloader menulis URL final, DOI,
versi, lisensi, waktu akses UTC, SHA-256, ukuran, dan jumlah sampel ke
`data/manifests/`.

```powershell
# Dataset yang sudah digunakan untuk artifact risiko
.venv\Scripts\python.exe scripts\download_datasets.py nhanes
.venv\Scripts\python.exe scripts\prepare_nhanes.py

# Food CV
.venv\Scripts\python.exe scripts\download_datasets.py uecfoodpixcomplete
.venv\Scripts\python.exe scripts\download_datasets.py cgmacros
.venv\Scripts\python.exe scripts\download_datasets.py indonesian_food_mendeley
```

Sumber yang diizinkan tercatat di `configs/datasets.json`: UECFoodPixComplete,
CGMacros, NHANES, In-TFK (bila sumber resmi kembali tersedia), serta fallback
Mendeley yang disebut di atas. Loader menolak manifest selain
`synthetic=false` dan memverifikasi ulang checksum sebelum membuka data.

## Training dan evaluasi

Pasang dependensi training secara terpisah:

```powershell
.venv\Scripts\pip.exe install -r requirements-train.txt
```

Risk baseline dan satu kali temporal test:

```powershell
.venv\Scripts\python.exe scripts\train_risk_v2.py
# Jalankan hanya setelah konfigurasi dibekukan:
.venv\Scripts\python.exe scripts\train_risk_v2.py --unlock-temporal-test
```

Recognition, segmentation, dan nutrition:

```powershell
.venv\Scripts\python.exe scripts\train_food_recognition.py --seeds 3
# Setelah konfigurasi recognition dibekukan, buka test satu kali:
.venv\Scripts\python.exe scripts\train_food_recognition.py --seeds 3 --unlock-test
.venv\Scripts\python.exe scripts\train_food_segmentation.py
.venv\Scripts\python.exe scripts\train_food_nutrition.py --seeds 3
# Setelah konfigurasi nutrisi dibekukan, buka test peserta satu kali:
.venv\Scripts\python.exe scripts\train_food_nutrition.py --seeds 3 --unlock-test
```

Opsi `--max-development-per-class` pada recognizer hanya untuk hardware terbatas;
sampelnya tetap foto nyata dan pemilihannya deterministik. Test set tidak digunakan
untuk memilih arsitektur, seed, threshold, atau interval scale.

## Kontrak API ringkas

`POST /v2/food/analyze` menerima multipart `image` (maksimum 10 MB) dan
`plate_diameter_cm` opsional. Hasil top-3 dan nutrisi selalu meminta konfirmasi
pengguna. Gambar rusak, MIME palsu, decompression bomb, atau kualitas buruk ditolak
atau menghasilkan abstention.

`POST /v2/risk/predict` menerima dua window tujuh hari, hanya menghitung nutrisi yang
memiliki `confirmed_by_user=true`, menggabungkan window menurut kualitas, dan abstain
bila tidak ada window valid. `/v1/risk/*` dipertahankan satu versi sebagai adapter
konservatif dan tidak mengarang fitur v2 yang tidak tersedia.

## Dokumentasi

- `docs/METHODOLOGY_V2.md` — metodologi rinci dan batas inferensi.
- `docs/RitmaGula_Metodologi_AI_v2.pdf` — versi PDF yang dirender dan diperiksa.
- `docs/DATASET_CARD.md` — provenance, lisensi, dan risiko bias.
- `docs/MODEL_CARD_RISK.md` dan `docs/MODEL_CARD_FOOD.md` — hasil per gate.
- `reports/*.json` — metrik machine-readable.

Tidak ada hasil di repository ini yang merupakan validasi populasi Indonesia untuk
skrining diabetes. CGMacros terlalu kecil dan bukan kohort validasi Indonesia;
NHANES berasal dari Amerika Serikat; fallback foto hanya menguji sepuluh kelas
hidangan. Pilot multisitus dengan label laboratorium dan persetujuan etik tetap wajib.
