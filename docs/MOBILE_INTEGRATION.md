# Integrasi Aplikasi Mobile

Dokumen ini menjelaskan kontrak integrasi, bukan menaruh model atau secret di APK/IPA.
Mobile mengunggah foto dan jurnal melalui HTTPS; ONNX inference berjalan di dua API
backend. Seluruh hasil tetap `clinical_use_allowed=false`.

## Alur yang aman

1. Pengguna login ke backend aplikasi.
2. Backend/gateway menerbitkan JWT berumur singkat dengan `sub`, `iat`, `exp`, `iss`,
   dan `aud=ritmagula-mobile`. API key layanan tidak pernah disisipkan ke aplikasi.
3. Mobile memanggil `POST /v2/food/analyze` sebagai multipart. Jangan menyimpan foto
   pada retry/log analytics; bila perlu retry, simpan sementara di sandbox aplikasi.
4. Dalam mode MVP, UI menampilkan kandidat top-3, porsi kecil/sedang/besar, dan
   pertanyaan bahan tambahan. Kandidat bukan hasil final; pengguna wajib memilih
   atau mengoreksi jenis makanan.
5. Mobile mengirim pilihan tersebut ke `POST /v2/food/confirm`. Nilai nutrisi baru
   boleh masuk jurnal dari `journal_meal` pada respons ini.
6. Setelah dua window tujuh hari tersedia, mobile mengirim `POST /v2/risk/predict`.
7. UI membedakan `ok`, `partial`, dan `insufficient_data`; conformal prediction set
   dan abstention reason tidak boleh disembunyikan.

## Request food

```http
POST /v2/food/analyze HTTP/1.1
Authorization: Bearer <short-lived-token>
X-Request-ID: 550e8400-e29b-41d4-a716-446655440000
Content-Type: multipart/form-data; boundary=...

image=<JPEG/PNG maksimum 10 MB>
plate_diameter_cm=25
```

Respons MVP sengaja memiliki `status=partial`, kandidat top-3, dan `nutrition=null`.
UI tidak boleh menganggap kandidat pertama sebagai jawaban otomatis atau mengarang
kalori sebelum konfirmasi.

## Konfirmasi dan provenance

```http
POST /v2/food/confirm HTTP/1.1
Authorization: Bearer <short-lived-token>
Content-Type: application/json

{
  "analysis_request_id": "550e8400-e29b-41d4-a716-446655440000",
  "selected_label": "gado-gado",
  "portion_preset": "medium",
  "servings": 1,
  "eaten_fraction": 1,
  "modifiers": {"added_oil_teaspoons": 1},
  "meal_time": "12:30:00",
  "confirmed_by_user": true
}
```

Untuk `portion_preset="custom"`, `portion_mass_g` wajib diisi. Tampilkan
`basis.exact_food_match`, catatan analog, dan interval 90% kepada pengguna.

Salin `journal_meal` dari respons confirm ke meal entry. Bentuk ringkasnya:

```json
{
  "calories_kcal": 420,
  "carbohydrate_g": 58,
  "protein_g": 19,
  "fat_g": 13,
  "provenance": {
    "source": "tkpi_user_confirmed",
    "confirmed_by_user": true,
    "source_version": "tkpi-assist-2020-1.0.0"
  }
}
```

Untuk input manual di luar katalog, gunakan `source="manual"` dan versi katalog
nutrisi yang dipakai. Jangan menulis `source="food_cv"`: estimator MVP bersumber
dari TKPI/analog dan konfirmasi pengguna, bukan regresi kalori dari piksel.

Gunakan kontrak lengkap pada `contracts/openapi-food-v2.json` dan
`contracts/openapi-risk-v2.json`. Client harus mematuhi `Retry-After` pada 429,
memperbarui token pada 401, tidak retry otomatis pada 422, dan melakukan backoff
berjitter pada 503. Jangan cache respons karena server mengirim `Cache-Control:
no-store`.

## Konfigurasi gateway sebelum distribusi

- TLS 1.2+ dan certificate pinning hanya bila organisasi memiliki proses rotasi pin.
- Validasi OAuth/OIDC asymmetric token di gateway untuk deployment multi-organisasi.
- Shared rate limiting, batas body, timeout, WAF, serta idempotency untuk upload retry.
- Redaksi `Authorization`, foto, payload nutrisi, HbA1c/FPG, dan identifier dari log.
- Pisahkan consent analitik dari consent pemrosesan kesehatan.
- Alert hanya memakai agregat readiness, latency, rate error, abstention, dan drift;
  jangan mengirim nilai kesehatan individual ke telemetry umum.

## Checklist UI

- Tampilkan bahwa hasil adalah skrining riset dan bukan diagnosis.
- Tampilkan rentang nutrisi, bukan hanya point estimate.
- Minta konfirmasi eksplisit untuk jenis makanan dan porsi.
- Tampilkan alasan foto ditolak dan cara mengambil ulang foto.
- Pada risiko tinggi/diabetes-range, arahkan ke pemeriksaan HbA1c/FPG dan tenaga
  kesehatan; jangan memberi rekomendasi obat atau dosis insulin.
- Pada abstention, minta data tambahan atau tawarkan alur skrining non-AI.
