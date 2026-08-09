# Metodologi RitmaGula Multimodal AI v2.1

## 1. Tujuan dan batas klaim

RitmaGula adalah sistem skrining riset, bukan alat diagnosis. Foto makanan, jurnal
asupan terkonfirmasi, aktivitas, dan profil pengguna diproses untuk menghasilkan
quality-aware response, uncertainty, dan rekomendasi tindak lanjut HbA1c/FPG.
Seluruh manifest menetapkan `clinical_use_allowed=false`; lisensi nonkomersial
menetapkan `commercial_use_allowed=false`.

Populasi risk training dibatasi pada usia 20-60 tahun, tidak hamil, dan belum
memiliki diagnosis/pengobatan diabetes. Label primer:

- normal: HbA1c <5,7%;
- prediabetes: 5,7-6,4%;
- diabetes-range: >=6,5%.

Diabetes-range adalah label laboratorium, bukan diagnosis aplikasi. FPG hanya
sensitivity analysis.

## 2. Prinsip implementasi

1. Natural-data-only: loader menolak `synthetic=true`; tidak ada SMOTE, gambar
   generatif, peserta buatan, atau label buatan.
2. Split leakage-aware: NHANES dipisah menurut cycle; CGMacros menurut peserta;
   foto menurut pHash dan, bila tersedia, capture session.
3. Test discipline: calibration memilih kandidat. Test hanya dibuka setelah freeze
   dan reuse harus dicatat.
4. Safe failure: model yang gagal gate tidak diganti dummy dan tidak aktif di API.
5. Research promotion bukan clinical validation.

## 3. Data dan provenance

| Dataset | Peran | Skala | Lisensi / status |
|---|---|---:|---|
| UECFoodPixComplete | segmentasi | 10.000 foto, 103 label mask | riset nonkomersial |
| In-TFK professional | recognition Indonesia | 1.643 foto berlabel, 34 kelas | CC BY-SA 4.0 pada transport Kaggle |
| Indonesian Food Image | external recognition audit | 700 known + 300 unknown | CC BY 4.0 |
| CGMacros | nutrisi/end-to-end | 45 peserta, 10 hari | CC BY-NC-SA 4.0 |
| NHANES 2011-2012 / 2013-2014 | risk development / temporal benchmark | 2.808 / 2.940 | public domain AS |

Setiap manifest menyimpan URL, resolved URL, DOI, versi, lisensi, waktu akses UTC,
jumlah byte, jumlah sampel, SHA-256, dan lokasi raw/extract. Safe extractor menolak
path traversal dan link. Raw data tidak masuk Git.

### 3.1 In-TFK capture-burst audit

Professional subset berisi rangkaian 30-50 sudut pengambilan untuk satu jenis/hidangan.
Audit proxy menemukan 66 capture burst dan 64 melintasi reconstructed pHash split,
mencakup 1.619 dari 1.643 foto. Sebagian besar kelas memiliki kurang dari tiga burst,
sehingga split development/calibration/test independen pada tingkat capture session
tidak dapat dibuat dari archive ini. Subset smartphone 1.020 foto yang disebut paper
tidak terdapat di transport publik. Karena itu skor internal tidak valid untuk
promosi.

## 4. Food computer vision

### 4.1 Quality dan security gate

Decoder memvalidasi MIME versus magic bytes, ukuran maksimum 10 MB, maksimum 20 MP,
format, resolusi, blur, pencahayaan, decompression bomb, dan food-presence evidence.
Foto diproses in-memory dan tidak dicatat.

### 4.2 Segmentasi

SegFormer-B0 menghasilkan 103 logits. Training memakai pretrained ADE weights,
inverse-sqrt class weights dari development masks, background cap 0,25, cross-entropy
plus soft-Dice, dan augmentasi non-generatif. Loss dihitung pada native logit grid
agar full-data CPU training feasible; calibration/test metric tetap dihitung setelah
logits dinaikkan ke mask resolution.

Kandidat hanya dapat membuka official UEC test jika frozen calibration mencapai
mIoU >=0,50 dan macro-Dice >=0,60. ONNX parity wajib <=1e-4. Hasil frozen selalu
ditulis ke `reports/food_segmentation_metrics.json`.

Full run 12 epoch pada 7.647 development/1.353 calibration images menghasilkan
best single-pass mIoU 0,475 dan macro-Dice 0,625. Horizontal-flip TTA menaikkan
calibration menjadi mIoU 0,485, macro-Dice 0,634, dan pixel accuracy 0,810; ONNX
parity max abs 4,29e-6. Karena mIoU masih di bawah 0,50, official test 1.000 foto
tidak dibuka dan `promotion.segmenter=false`.

### 4.3 Recognition dan unknown detection

EfficientNetV2-S dilatih untuk 34 label In-TFK. Training menggunakan crop, flip,
rotasi, dan color jitter natural; output dikalibrasi dengan temperature scaling.
Respons memuat top-3. Unknown ditentukan dari maximum probability dan entropy yang
dipilih pada calibration.

Internal pHash-held-out test (237 foto) menghasilkan macro-F1 1,000, top-3 1,000,
dan ECE 0,023. Angka tersebut ditolak sebagai promotion evidence karena capture-burst
leakage. External natural audit pada 700 foto/tujuh kelompok label overlap hanya
menghasilkan coarse macro-F1 0,213 dan accuracy 0,204. Pada 300 foto unknown, recall
0,960 tetapi known acceptance hanya 0,054. `promotion.recognizer=false`.

### 4.4 Estimasi nutrisi

Target adalah massa, kalori, karbohidrat, protein, dan lemak. Kandidat memakai
log-target, heteroscedastic uncertainty, Atwater consistency, dan participant-safe
CGMacros split 27/9/9. Nutrition5k checkpoint menginisialisasi representasi tanpa
mengunduh archive 181 GB.

Enam kandidat natural-data dibandingkan pada calibration participants. Kandidat
terbaik, DINOv2 last-block fine-tuning, mencapai calorie MAE 204,5 kcal, MAPE 67,8%,
dan bias -50,3 kcal pada 328 foto/9 peserta. Gate 120 kcal/30%/30 kcal gagal; test
kandidat baru tidak dibuka dan `promotion.nutrition=false`.

CGMacros tidak menyediakan measured mass per foto dan satu RGB image tidak
mengidentifikasi depth, hidden oil, saus, atau bahan resep. Karena itu nutrition
selalu interval, mewajibkan koreksi pengguna, dan tidak masuk risk inference sebelum
`confirmed_by_user=true`.

### 4.5 Jalur deployable MVP assist

Kegagalan gate foto-only tidak disembunyikan. Jalur deployment memakai model CV
eksperimen hanya untuk membuat mask/crop dan kandidat top-3. `POST /v2/food/analyze`
tidak menyajikan nutrisi. Pengguna memilih label, porsi preset atau massa terukur,
jumlah porsi/bagian yang dimakan, serta modifier minyak, santan, gula, dan susu
kental manis pada `POST /v2/food/confirm`.

Setelah konfirmasi, profil TKPI 2020 per 100 g atau analog yang ditandai diskalakan
menurut massa. Interval 90% menggabungkan rentang porsi dan ketidakpastian resep;
analog memakai rentang lebih lebar. Respons memuat basis exact/analog, catatan,
versi katalog, dan `journal_meal` terkonfirmasi. Jalur ini tetap
`clinical_use_allowed=false` dan tidak mengubah seluruh `promotion.*=false`.

## 5. Risk AI

### 5.1 Perbaikan data dan model selection

NHANES dietary loader memakai `DR1TKCAL` dan `DR2TKCAL` untuk total energy. Fitur
waist circumference dan waist-to-height ratio ditambahkan. LightGBM dan deep gated
fusion lama tidak stabil pada cycle waktu berikutnya.

Fallback aktif adalah survey-weighted two-stage logistic:

1. tahap dysglycemia: normal versus HbA1c >=5,7%;
2. tahap conditional: prediabetes versus diabetes-range di antara kasus positif;
3. weighted Platt calibration pada kedua tahap;
4. probabilitas tiga kelas dibentuk dari dua probabilitas terkalibrasi;
5. split conformal menghasilkan prediction set target coverage 90%.

Fitur skor aktif: usia, sex, BMI, waist circumference, waist-to-height ratio, dan
hipertensi. Jurnal 14 hari tetap dinilai untuk validity/abstention dan provenance,
tetapi tidak diklaim berkontribusi pada skor fallback ini.

### 5.2 Temporal benchmark

| Metrik | Hasil | Gate | Status |
|---|---:|---:|---|
| AUROC disglikemia | 0,751 | >=0,750 | lulus |
| Sensitivitas | 0,881 | >=0,850 | lulus |
| Spesifisitas | 0,452 | >=0,400 | lulus |
| ECE multiclass | 0,028 | <=0,050 | lulus |
| Calibration slope | 1,130 | 0,8-1,2 | lulus |
| Conformal coverage | 0,952 | >=0,900 | lulus |
| Sensitivity gap sex | 0,049 | <=0,100 | lulus |

Brier disglikemia 0,129. Bootstrap peserta 1.000 replikasi menghasilkan AUROC CI
95% 0,725-0,775. ONNX aktif adalah
`nhanes-stable-two-stage-logistic-2.1.0`; release registry berstatus `promoted`.

### 5.3 Caveat temporal test reuse

NHANES 2013-2014 pernah dibuka oleh kandidat sebelumnya. Perbaikan loader dan
penggantian ke fitur stabil dilakukan setelah kegagalan itu. Hasil di atas merupakan
benchmark temporal reuse yang transparan, bukan untouched external test baru.
Model tidak boleh dituning lagi pada cycle H; bukti berikutnya harus berasal dari
kohort baru.

### 5.4 Ablation dan deep fallback rule

Audit tanpa refit memberi AUROC 0,751 untuk full model, 0,751 setelah activity
removed, 0,751 setelah nutrition removed, dan 0,500 setelah profile removed. Ini
membuktikan cabang aktif. Deep fusion lama mencapai AUROC 0,741 dan Brier 0,277,
sehingga kalah dari stable fallback (0,751/0,129) dan tetap tidak promoted.

## 6. API dan deployment

`food-api` dan `risk-api` berada pada container terpisah. PyTorch hanya untuk
training; inference memakai ONNX Runtime CPU.

- `POST /v2/food/analyze`: multipart image dan optional plate diameter;
- `POST /v2/food/confirm`: label/porsi/modifier terkonfirmasi menjadi interval
  nutrisi dan payload jurnal;
- `POST /v2/risk/predict`: 14-day journal, confirmed meal totals, dan provenance;
- `/v1/risk/*`: compatibility adapter satu versi yang dapat abstain;
- seluruh respons: request ID, `Cache-Control: no-store`, model versions, dan
  `clinical_use_allowed=false`.

Risk ONNX p95 adalah 8,33 ms pada 200 request CPU, di bawah target 100 ms. Audit
MVP food pada delapan foto alami CGMacros/24 inference memberi p95 793 ms, seluruh
run menghasilkan top-3, dan bundle container aktif 91,53 MiB. Audit ini menguji
kontrak dan deployment, bukan akurasi recognition/nutrisi.

## 7. Security, privacy, dan operations

Container berjalan non-root, read-only, no-new-privileges, cap-drop ALL, tmpfs,
pids/concurrency limit, dan health/readiness terpisah. API mendukung API key/JWT,
constant-time comparison, production auth requirement, rate limit, body limit,
no-store, nosniff, HSTS/CSP, dan aggregate metrics tanpa payload/identity.

Release registry memverifikasi path containment, SHA-256, ukuran, schema,
`synthetic=false`, clinical flag, dan promotion status sebelum aktivasi. Artifact
strict yang unpromoted hanya dapat digunakan dengan research-fallback flag eksplisit;
mode `mvp_assist` mempunyai aktivasi tersendiri yang mensyaratkan recognizer,
katalog ter-checksum, konfirmasi wajib, dan penekanan nutrisi foto-only. Compose
membaca secret file; production multi-replica membutuhkan gateway/shared rate
limiter dan OAuth/OIDC asymmetric token.

## 8. Reproducibility dan test matrix

Tests mencakup checksum/provenance, synthetic rejection, safe extract, label klinis,
pHash/capture-burst leakage, participant split, Atwater consistency, native-logit
segmentation loss, calibration/conformal, MIME mismatch, corrupted image,
decompression bomb, auth/JWT, rate limit, headers, release promotion/rollback,
corrupted artifact, ONNX determinism/parity, v1 compatibility, dan end-to-end
photo-confirmation-to-risk flow.

`scripts/build_release_summary.py` menyatukan frozen metrics, external audit,
calibration-only nutrition iterations, registry state, test result, dan deployment
evidence. Docker Compose perlu diuji pada host yang memiliki daemon Docker.

## 9. Interpretasi akhir

Risk gap berhasil diperbaiki untuk research deployment, dengan caveat external-test
reuse dan non-Indonesian population. Segmentasi menjalani full-data frozen gate,
lolos Dice tetapi gagal mIoU calibration (0,485 < 0,50), sehingga official test
tetap terkunci. Recognition dan nutrition telah diimplementasikan serta dilatih
lebih serius, tetapi tidak promoted karena evidence data nyata menunjukkan
generalization/identifiability yang belum memadai. Food API kini siap sebagai alat
bantu terkonfirmasi berbasis TKPI/analog, bukan estimator kalori foto-only; risk API
memakai artifact yang dipromosikan.

Evidence berikutnya yang sah:

- smartphone food dataset 34 kelas dengan participant/capture-session split;
- measured portion mass atau multi-view/depth plus recipe metadata;
- kohort prospektif multisitus Indonesia dengan observasi 14 hari dan HbA1c/FPG;
- external risk test baru yang belum pernah dibuka.

## Referensi utama

- Concept Paper RitmaGula, Datathon 2026.
- UECFoodPixComplete: https://mm.cs.uec.ac.jp/uecfoodpix/
- In-TFK: https://doi.org/10.1186/s40537-023-00728-1
- Indonesian Food Image: https://doi.org/10.17632/vtjd68bmwt.1
- CGMacros: https://doi.org/10.13026/8teq-qw13
- Nutrition5k: https://github.com/google-research-datasets/Nutrition5k
- TKPI 2020: https://repository.kemkes.go.id/book/668
- NHANES: https://wwwn.cdc.gov/nchs/nhanes/
