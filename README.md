# RitmaGula AI Risk Service

Implementasi referensi yang dapat dideploy untuk **skrining risiko diabetes tipe 2**
berdasarkan pola aktivitas, makan, dan minum selama 14 hari. Layanan ini bukan alat
diagnosis dan tidak menggantikan HbA1c, glukosa plasma puasa, OGTT, atau penilaian
tenaga kesehatan.

## Apa yang sudah diimplementasikan

- quality gate yang abstain jika cakupan sensor atau jurnal asupan belum memadai;
- ekstraksi fitur multimodal 14 hari yang deterministik dan dapat diaudit;
- baseline regresi logistik dengan regularisasi, kalibrasi probabilitas, dan
  atribusi fitur lokal;
- pemisahan peserta untuk development, calibration, dan evaluation;
- metrik diskriminasi, kalibrasi, klasifikasi, bootstrap confidence interval,
  serta audit subgroup;
- API FastAPI tervalidasi dengan autentikasi API key opsional;
- container Docker non-root, health/readiness check, dan Docker Compose;
- contoh request cukup-data dan kurang-data;
- test unit dan test kontrak API;
- dokumentasi metodologi PDF di `docs/`.

## Batas keselamatan penting

Artifact bawaan dilatih dengan kohort **sintetis** dan memiliki:

```text
mode = demonstration
clinical_use_allowed = false
```

Skor dari artifact ini hanya untuk demonstrasi integrasi perangkat lunak. Jangan
menampilkan skor demonstrasi kepada pengguna sebagai hasil kesehatan. Sebelum pilot,
latih ulang memakai data berlabel laboratorium, lakukan validasi eksternal,
kalibrasi lokal, review etik/regulasi, uji human factors, dan persetujuan release.

## Menjalankan cepat dengan Docker

```bash
cd model
docker compose up --build
```

Layanan tersedia di `http://localhost:8000`, dokumentasi interaktif di
`http://localhost:8000/docs`, dan readiness check di:

```bash
curl http://localhost:8000/v1/health
```

Contoh prediksi:

```bash
curl -X POST http://localhost:8000/v1/risk/predict \
  -H "Content-Type: application/json" \
  --data @examples/complete_request.json
```

Jika `RITMAGULA_API_KEY` diatur, tambahkan header `X-API-Key` pada endpoint selain
health dan metadata model.

## Menjalankan lokal

Python 3.12 direkomendasikan.

```bash
cd model
python -m venv .venv
.venv/Scripts/pip install -r requirements-dev.txt
set PYTHONPATH=src
python scripts/generate_demo_data.py --output data/demo_cohort.csv
python scripts/train_model.py --data data/demo_cohort.csv
uvicorn ritmagula.api:app --host 0.0.0.0 --port 8000
```

PowerShell:

```powershell
$env:PYTHONPATH = "src"
python scripts/generate_demo_data.py --output data/demo_cohort.csv
python scripts/train_model.py --data data/demo_cohort.csv
python -m uvicorn ritmagula.api:app --host 0.0.0.0 --port 8000
```

## Training dengan data studi

`scripts/train_model.py` menerima CSV satu atau beberapa window per peserta. Kolom
minimum:

- `participant_id`;
- seluruh nama fitur pada `ritmagula.features.FEATURE_NAMES`;
- `label` berisi 0/1 berdasarkan definisi outcome protokol;
- `sex` dan `age_band` untuk audit subgroup (bukan fitur model).

Contoh:

```bash
python scripts/train_model.py \
  --data data/study_features.csv \
  --artifact artifacts/model.json \
  --evaluation artifacts/evaluation.json \
  --mode research
```

Split dilakukan berdasarkan `participant_id`; satu peserta tidak dapat muncul pada
lebih dari satu split. Script training selalu menulis `clinical_use_allowed=false`.
Perubahan status penggunaan harus melalui proses release terpisah dan terdokumentasi,
bukan melalui parameter training.

## Kontrak input makanan

Computer vision diposisikan sebagai alat bantu pencatatan, bukan sumber kebenaran.
Input nutrisi dari foto baru masuk ke model risiko setelah dikonfirmasi pengguna.
Field `source` membedakan `manual`, `barcode`, `ocr_confirmed`, dan `cv_confirmed`.
Kontrak integrasi kandidat CV tersedia di `contracts/food_cv_openapi.yaml`.

## Integrasi dengan backend utama

Spring Boot sebaiknya tetap menjadi system of record. Backend mengagregasi atau
mengambil data pengguna, memanggil `POST /v1/risk/predict`, lalu menyimpan hanya
response yang diperlukan bersama `model_version`, `request_id`, dan timestamp audit.
Layanan model ini tidak menyimpan payload pengguna.

## Pemeriksaan

```bash
pytest -q
python scripts/smoke_test.py
```

Artifact utama:

- `artifacts/model.json` - parameter model yang portabel dan dapat diaudit;
- `artifacts/evaluation.json` - hasil evaluasi demonstrasi;
- `docs/RitmaGula_Metodologi_AI.pdf` - dokumentasi metodologi lengkap.

