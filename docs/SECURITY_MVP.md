# Security and quality controls — MVP

Status: research-only. Kontrol ini mengurangi risiko operasional, tetapi tidak
mengubah model menjadi perangkat medis atau membuktikan kepatuhan regulasi.

## Threat model minimum

- pihak tanpa izin mencoba memakai endpoint inference atau menghabiskan CPU;
- API key/token bocor dari aplikasi mobile, log, image layer, atau source control;
- payload berukuran besar, MIME palsu, decompression bomb, dan gambar rusak;
- request ID atau URL arbitrer dipakai untuk menambah cardinality/log injection;
- artifact ONNX diganti, rusak, atau diaktifkan walaupun gate gagal;
- foto, profil, dan nilai kesehatan bocor melalui cache, metrics, atau access log.

## Kontrol yang diimplementasikan

- Production/staging menolak startup bila auth disabled. Tersedia API key dari
  environment/secret file dan JWT HS256; secret minimum 32 karakter untuk produksi.
- API key dibandingkan dengan `hmac.compare_digest`. JWT hanya menerima HS256 dan
  mewajibkan `sub`, `iat`, `exp`; `iss` dan `aud` diverifikasi jika dikonfigurasi.
- Sliding-window limiter membatasi identity terautentikasi. Implementasi process-local
  cocok untuk satu worker; gateway/shared limiter wajib untuk beberapa replica.
- Risk body dibatasi 2 MB; multipart food dibatasi 12 MB dan file gambar 10 MB.
- Decoder memeriksa signature/MIME, format, piksel maksimum, corruption, blur,
  luminance, resolusi, dan aspect ratio sebelum inference.
- Endpoint confirm memakai label allow-list 34 kelas, batas porsi/massa, batas
  modifier, dan `confirmed_by_user=true`; nutrisi tidak pernah dibuat oleh endpoint
  analyze pada mode MVP.
- Respons memakai `Cache-Control: no-store`, `Pragma: no-cache`, CSP deny-all,
  `X-Frame-Options: DENY`, `nosniff`, no-referrer, permissions policy, serta HSTS
  pada staging/production.
- Request ID hanya menerima alfabet bounded sepanjang 64; nilai lain diganti UUID.
- Access log dimatikan. `/v2/metrics` hanya memuat counter enumerasi dan latency
  bucket—tidak menyimpan payload, foto, subject, client reference, atau nilai risiko.
- Container non-root, read-only, capability drop, no-new-privileges, pids/memory/CPU
  limit, bounded container logs, dan secret file di `/run/secrets`.
- Release registry memverifikasi containment, ukuran, SHA-256, provenance, dan status
  clinical/synthetic. Artifact strict yang gagal gate membutuhkan flag
  research-fallback eksplisit. Mode `mvp_assist` hanya dapat aktif jika recognizer,
  katalog ter-checksum, konfirmasi wajib, dan penekanan nutrisi foto-only tervalidasi;
  history activation memungkinkan rollback ke artifact berbeda yang masih valid.

## Konfigurasi token

```text
RITMAGULA_ENV=production
RITMAGULA_AUTH_MODE=jwt
RITMAGULA_JWT_SECRET_FILE=/run/secrets/jwt_secret
RITMAGULA_JWT_ISSUER=https://auth.example.id
RITMAGULA_JWT_AUDIENCE=ritmagula-mobile
RITMAGULA_RATE_LIMIT_REQUESTS=60
RITMAGULA_RATE_LIMIT_WINDOW_SECONDS=60
```

JWT HMAC hanya pilihan MVP single-organization. Untuk deployment eksternal, gateway
sebaiknya memvalidasi OAuth/OIDC asymmetric token, melakukan revocation/rate limit,
dan meneruskan identity terverifikasi. Secret atau API key tidak boleh ditanam di
APK/IPA. TLS harus berhenti pada gateway/reverse proxy yang dikelola.

## Residual risk dan syarat sebelum pilot eksternal

- Distributed rate limiting, WAF, audit identity, key rotation otomatis, dependency
  scanning, backup/restore, alerting, penetration test, dan incident exercise belum
  dibuktikan pada lingkungan produksi.
- Metrics process-local hilang saat restart; ekspor ke monitoring store harus tetap
  mempertahankan daftar label bounded yang sama.
- Foto diproses in-memory tetapi OS/runtime masih perlu hardening dan observability
  eksternal. Jangan mengaktifkan body/request logging di proxy.
- Setiap silent/canary deployment harus memiliki dashboard abstention, missingness,
  latency/error, prediction-set size, dan versi model serta prosedur rollback teruji.
