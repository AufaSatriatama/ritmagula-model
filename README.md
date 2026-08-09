# RitmaGula Multimodal AI v2

Implementasi riset end-to-end untuk skrining awal risiko disglikemia dari foto makanan,
aktivitas tujuh/empat belas hari, jurnal nutrisi terkonfirmasi, dan profil minimum.
Sistem ini **bukan alat diagnosis**. Semua artifact menetapkan
`clinical_use_allowed=false`; model dan dataset berlisensi nonkomersial tidak boleh
dipakai secara komersial.

## Status implementasi yang jujur

Pipeline tidak memakai kohort, gambar, peserta, SMOTE, atau label sintetis. Model
risiko produksi-riset adalah fallback two-stage logistic berbobot survei dengan fitur
stabil (usia, BMI, lingkar pinggang/tinggi, sex, dan hipertensi). Pada NHANES
2013–2014 model mencapai AUROC 0,751, sensitivitas 0,881, spesifisitas 0,452, ECE
0,028, slope 1,130, dan conformal coverage 0,952; seluruh gate risiko lulus. Cycle
temporal tersebut pernah dibuka oleh kandidat sebelumnya, sehingga hasil ini adalah
benchmark temporal reuse yang transparan, bukan external test baru atau validasi
populasi Indonesia.

Komponen food menggunakan sumber nyata dengan provenance checksum. Transport Kaggle
In-TFK menyediakan 1.643 foto profesional untuk 34 kelas dan recognizer
EfficientNetV2-S telah dilatih serta diekspor ke ONNX. Skor pHash-held-out internal
1,000/1,000/0,023 (macro-F1/top-3/ECE) tidak dipakai untuk promosi: 64 dari 66 proxy
capture burst melintasi split. Audit lintas-dataset pada 700 foto alami yang overlap
hanya mencapai macro-F1 0,213; subset smartphone 1.020 foto dari paper tidak tersedia
di transport publik. Recognizer karena itu tetap eksperimen.

Estimator nutrisi terbaik dari iterasi calibration-only (DINOv2 last blocks) mencapai
calorie MAE 204,5 kcal, MAPE 67,8%, dan bias -50,3 kcal pada 328 foto/9 peserta
CGMacros. Semua proxy gate error tetap gagal, test baru tidak dibuka, dan model tidak
dipromosikan. Foto RGB tunggal tidak cukup mengidentifikasi massa, kedalaman, minyak,
atau bahan tersembunyi; API tetap mewajibkan koreksi/konfirmasi pengguna.

Untuk MVP yang dapat dipakai, `food-api` sekarang mempunyai mode eksplisit
`mvp_assist`. Segmenter dan recognizer yang belum promoted hanya memberi mask/crop
dan kandidat top-3. Endpoint analyze tidak mengeluarkan kalori. Pengguna kemudian
memilih label, ukuran/timbangan porsi, jumlah yang dimakan, serta minyak, santan,
gula, atau susu kental manis pada `POST /v2/food/confirm`. Baru setelah itu API
menghasilkan estimasi dan interval 90% berbasis TKPI 2020, sekaligus payload jurnal
terkonfirmasi. Mapping analog selalu diberi tanda dan rentangnya dibuat lebih lebar.

Kandidat deep gated-fusion sekarang juga telah benar-benar dilatih tiga seed. Pada
temporal test yang sama, AUROC meningkat menjadi 0,741 (+0,019 dari LightGBM), tetapi
Brier memburuk dari 0,173 menjadi 0,277; ECE, calibration slope, spesifisitas, dan
conformal coverage juga gagal. Artifact `artifacts/risk_deep/` karena itu tetap
eksperimen dan tidak menggantikan fallback two-stage logistic yang lolos gate.

## Arsitektur

```text
foto -> quality gate -> segmenter eksperimen -> top-3 kandidat
     -> konfirmasi label + porsi + modifier -> TKPI/analog + interval 90%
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
$env:RITMAGULA_FOOD_MODE = "mvp_assist"
.venv\Scripts\python.exe -m uvicorn ritmagula.food_api:app --host 127.0.0.1 --port 8001 --no-access-log
```

Mode development dapat berjalan tanpa autentikasi. Staging/production menolak startup
tanpa autentikasi. API mendukung `X-API-Key` (dibandingkan constant-time) atau JWT
HS256 dengan claim `sub`, `iat`, dan `exp`; issuer/audience dapat diwajibkan. Rate
limiter process-local, body limit, request-ID sanitization, security headers, serta
metrik agregat tanpa payload aktif pada kedua layanan. Untuk deployment multi-replica,
rate limiting tetap harus ditegakkan kembali di API gateway/shared store.

## Menjalankan dengan Compose

```powershell
Copy-Item .env.example .env
New-Item -ItemType Directory -Path .\secrets -Force
[Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(32)) |
    Set-Content -NoNewline .\secrets\api_key.txt
docker compose config
docker compose up --build risk-api food-api
```

- risk: `http://localhost:8000/v2/health`
- food: `http://localhost:8001/v2/health`
- OpenAPI: `contracts/openapi-risk-v2.json` dan `contracts/openapi-food-v2.json`

Container berjalan sebagai user non-root, read-only, `no-new-privileges`, seluruh
Linux capabilities dibuang, access log dimatikan, dan foto tidak ditulis ke disk.
`food-api` siap dalam mode `mvp_assist`; health/model metadata tetap menyatakan
`experimental_assist`, sedangkan promotion ketiga komponen food tetap `false`.
Jangan menyalin API key ke APK/IPA; aplikasi mobile sebaiknya memperoleh JWT singkat
dari backend/gateway yang melakukan autentikasi pengguna.

Endpoint operasi:

- `/v2/health`: liveness/readiness dan status promoted/fallback;
- `/v2/model`: versi, provenance, dan release gates (terautentikasi);
- `/v2/metrics`: counter status, abstention, quality flag, latency bucket, tanpa foto,
  nilai kesehatan, subject, atau request payload (terautentikasi).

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
.venv\Scripts\python.exe scripts\download_kaggle_dataset.py arizbw `
    traditional-food-knowledge-of-indonesia --version 3 `
    --output data\raw\intfk_kaggle\traditional-food-knowledge-of-indonesia.zip
# Verifikasi checksum, safe-extract, audit capture burst, dan bangun locked index:
.venv\Scripts\python.exe scripts\prepare_intfk.py
```

Jika server resmi UEC terlalu lambat, `scripts/prepare_uec_mirror.py` menerima tiga
Parquet dari mirror Hugging Face yang dipatok pada commit. Manifest tetap menyatakan
UEC sebagai sumber/lisensi otoritatif, mencatat mirror hanya sebagai transport, dan
memverifikasi SHA-256 setiap shard, 10.000 pasangan JPEG/PNG, dimensi, ID, serta
rentang label. Raw data dan mirror tidak masuk Git.

Release lokal ini sudah menyelesaikan verifikasi tersebut: 9.000 train + 1.000
official test, 721.976.398 byte, dan tiga checksum cocok. Full SegFormer-B0 run memakai
7.647 development/1.353 calibration image. Official test hanya dapat dibuka bila
frozen calibration mencapai mIoU 0,50 dan macro-Dice 0,60. Setelah 12 epoch dan
horizontal-flip TTA, calibration mencapai mIoU 0,485 dan macro-Dice 0,634: Dice
lolos, tetapi mIoU gagal. Official test tetap terkunci dan segmenter tidak
dipromosikan. Hasil dan promotion decision selalu dibaca dari
`reports/food_segmentation_metrics.json`.

Sumber yang diizinkan tercatat di `configs/datasets.json`: UECFoodPixComplete,
CGMacros, NHANES, professional transport In-TFK, serta Mendeley external audit yang
disebut di atas. TKPI 2020 Kementerian Kesehatan menjadi sumber prior estimasi
nutrisi setelah konfirmasi pengguna. Loader menolak manifest selain
`synthetic=false` dan memverifikasi ulang checksum sebelum membuka data.

## Training dan evaluasi

Pasang dependensi training secara terpisah:

```powershell
.venv\Scripts\pip.exe install -r requirements-train.txt
```

Risk stable fallback dan temporal benchmark reuse:

```powershell
.venv\Scripts\python.exe scripts\train_risk_stable_logistic.py
# Cycle H sudah pernah dibuka; flag berikut mencatat reuse secara eksplisit:
.venv\Scripts\python.exe scripts\train_risk_stable_logistic.py --unlock-temporal-test `
    --artifact-dir artifacts\risk_v2 --report-path reports\risk_metrics.json

# Kandidat deep TCN + gated ordinal fusion; tidak mengganti fallback bila gate gagal
.venv\Scripts\python.exe scripts\train_deep_risk.py
.venv\Scripts\python.exe scripts\train_deep_risk.py --unlock-temporal-test
```

Recognition, segmentation, dan nutrition:

```powershell
.venv\Scripts\python.exe scripts\train_food_recognition.py --seeds 3
# Setelah konfigurasi recognition dibekukan, buka test satu kali:
.venv\Scripts\python.exe scripts\train_food_recognition.py --seeds 3 --unlock-test
.venv\Scripts\python.exe scripts\train_food_segmentation.py --epochs 8 --size 256 `
    --batch-size 8 --workers 2 --candidates segformer_b0
# Buka official test hanya setelah kandidat dipilih dari calibration:
.venv\Scripts\python.exe scripts\train_food_segmentation.py --epochs 8 --size 256 `
    --batch-size 8 --workers 2 --candidates segformer_b0 --unlock-test
.venv\Scripts\python.exe scripts\train_food_nutrition.py --seeds 3
# Setelah konfigurasi nutrisi dibekukan, buka test peserta satu kali:
.venv\Scripts\python.exe scripts\train_food_nutrition.py --seeds 3 --unlock-test
```

Opsi `--max-development-per-class` pada recognizer hanya untuk hardware terbatas;
sampelnya tetap foto nyata dan pemilihannya deterministik. Test set tidak digunakan
untuk memilih arsitektur, seed, threshold, atau interval scale.

Opsi `--max-development`, `--max-calibration`, dan `--max-test` pada segmenter hanya
untuk smoke run CPU. Run dengan salah satu batas tersebut otomatis gagal gate
`full_dataset_evaluation` sehingga tidak dapat dipromosikan.

## Aktivasi dan rollback artifact

Aktivasi memverifikasi schema, `synthetic=false`, batas clinical-use, ukuran, path
containment, dan SHA-256 seluruh model. Artifact yang gagal gate ditolak kecuali
operator secara eksplisit memilih mode research fallback.

```powershell
.venv\Scripts\python.exe scripts\manage_release.py activate risk .\artifacts\risk_v2
.venv\Scripts\python.exe scripts\build_food_mvp_release.py
.venv\Scripts\python.exe scripts\manage_release.py activate food .\artifacts\food

# Setelah ada dua release berbeda dalam history:
.venv\Scripts\python.exe scripts\manage_release.py rollback risk
```

Set `RITMAGULA_USE_RELEASE_REGISTRY=true` untuk resolving artifact melalui
`artifacts/release_registry.json`. Compose sudah me-mount `artifacts/` read-only dan
mengaktifkan registry untuk kedua service; restart satu worker setelah activation atau
rollback agar session ONNX lama tidak tetap berada di memori.

## Kontrak API ringkas

`POST /v2/food/analyze` menerima multipart `image` (maksimum 10 MB) dan
`plate_diameter_cm` opsional. Dalam `mvp_assist`, respons memuat kandidat top-3,
saran porsi, dan pertanyaan bahan tambahan, tetapi `nutrition=null`.
`POST /v2/food/confirm` menerima pilihan dan porsi yang sudah diperiksa pengguna,
lalu mengembalikan interval nutrisi serta `journal_meal`. Gambar rusak, MIME palsu,
decompression bomb, atau kualitas buruk ditolak atau menghasilkan abstention.

`POST /v2/risk/predict` menerima dua window tujuh hari, hanya menghitung nutrisi yang
memiliki `confirmed_by_user=true`, menggabungkan window menurut kualitas, dan abstain
bila tidak ada window valid. `/v1/risk/*` dipertahankan satu versi sebagai adapter
konservatif dan tidak mengarang fitur v2 yang tidak tersedia.

## Dokumentasi

- `docs/METHODOLOGY_V2.md` — metodologi rinci dan batas inferensi.
- `output/pdf/RitmaGula_Metodologi_AI_v2.pdf` — PDF final yang dirender dan diperiksa
  (`docs/` menyimpan compatibility copy dengan isi identik).
- `docs/MOBILE_INTEGRATION.md` — alur JWT, foto, konfirmasi, retry, dan safe UI.
- `docs/DATASET_CARD.md` — provenance, lisensi, dan risiko bias.
- `docs/MODEL_CARD_RISK.md` dan `docs/MODEL_CARD_FOOD.md` — hasil per gate.
- `reports/*.json` — metrik machine-readable.

Tidak ada hasil di repository ini yang merupakan validasi populasi Indonesia untuk
skrining diabetes. CGMacros terlalu kecil dan bukan kohort validasi Indonesia;
NHANES berasal dari Amerika Serikat; external recognition audit hanya memiliki tujuh
kelompok label yang overlap. Pilot multisitus dengan label laboratorium dan
persetujuan etik tetap wajib.
