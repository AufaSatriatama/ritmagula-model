# RitmaGula Multimodal AI v2 — Dokumentasi Metodologi

Versi 2.0.0, 3 Agustus 2026. Status: research-only, noncommercial untuk komponen
berlisensi NC, dan `clinical_use_allowed=false`.

## 1. Tujuan dan konsistensi dengan concept paper

RitmaGula memprioritaskan orang dewasa usia 20–60 tahun tanpa diagnosis diabetes
untuk pemeriksaan HbA1c/FPG, bukan menetapkan diagnosis. Ini konsisten dengan concept
paper: observasi 14 hari, aktivitas passive-first, foto/jurnal makan yang dapat
dikoreksi, baseline LightGBM, gated multimodal fusion sebagai kandidat, probabilitas
tiga kelas, kalibrasi, penjelasan, dan abstention bila input tidak memadai.

Keluaran primer adalah probabilitas disglikemia; keluaran sekunder adalah
probabilitas normal, prediabetes, dan diabetes-range. Istilah `diabetes_range`
menjelaskan rentang laboratorium pada label riset dan bukan diagnosis pengguna.

## 2. Prinsip metodologis

1. Baseline-first: kompleksitas hanya dipromosikan bila memberikan peningkatan pada
   data yang tidak dipakai untuk pemilihan model.
2. Natural-data-only: loader menolak `synthetic=true`; tidak ada SMOTE atau peserta
   buatan.
3. Group separation: peserta atau klaster pHash menjadi unit split.
4. Calibration-first: AUROC saja tidak cukup; ECE, slope, Brier, dan conformal
   coverage wajib dilaporkan.
5. Safe failure: kualitas rendah atau modalitas tidak memadai menghasilkan
   abstention, bukan imputasi yang menyamarkan ketiadaan data.
6. Traceability: input provenance, model version, checksum, dan request ID dibawa
   sepanjang pipeline.

## 3. Data dan provenance

UECFoodPixComplete digunakan untuk eksperimen segmentasi; In-TFK direncanakan untuk
recognition Indonesia; CGMacros untuk nutrisi; NHANES untuk model risiko. Karena
tautan resmi In-TFK sudah dihapus, implementasi memakai fallback sepuluh kelas dari
Mendeley secara eksplisit. Perubahan ini menurunkan kekuatan validasi dan tidak
disembunyikan dalam artifact.

Setiap downloader membuat manifest immutable berisi URL, resolved URL, DOI, versi,
lisensi, waktu akses UTC, SHA-256, byte count, jumlah sampel, dan lokasi raw/extract.
Safe extractor menolak path traversal serta symbolic/hard link di archive. Checksum
dihitung ulang pada setiap training.

## 4. Food computer vision

### 4.1 Quality gate

API menerima JPEG, PNG, atau WebP maksimum 10 MB. File diperiksa berdasarkan magic
signature, bukan ekstensi. Decoder membatasi 20 megapixel, menolak decompression
bomb dan gambar korup, lalu menghitung resolusi, aspect ratio, mean luminance, dan
variance of Laplacian pada thumbnail terbatas. Quality flags mencakup terlalu kecil,
gelap, terang, blur, atau aspect ratio ekstrem.

### 4.2 Segmentasi

SegFormer-B0 dan DeepLabV3+-MobileNet dilatih dengan mask UECFoodPixComplete.
Cross-entropy memakai ignore index; augmentasi hanya geometrik/fotometrik
non-generatif. Kandidat dipilih pada calibration split berdasarkan mean IoU, lalu
test dibuka setelah freeze. Promosi memerlukan mIoU >=0,50 dan macro-Dice >=0,60.
ONNX mengeluarkan logits NCHW; kelas non-background dikonversi menjadi mask RLE dan
bounding box pada resolusi foto asli.

### 4.3 Recognition dan unknown food

EfficientNetV2-S diinisialisasi ImageNet, head dilatih lebih dahulu, kemudian stage
terakhir dapat dibuka dengan learning rate lebih kecil. Perceptual hashes membentuk
connected groups pada jarak Hamming <=4. Klaster lintas-label dikeluarkan seluruhnya
sebagai label conflict. Temperature scaling dipasang pada calibration split.
Respons memberikan top-3. Foto ditandai unknown bila maximum probability terlalu
rendah atau entropy melewati quantile calibration.

### 4.4 Estimasi nutrisi

Regresor mengeluarkan lima mean log-target dan lima log-variance untuk massa, kalori,
karbohidrat, protein, dan lemak. Loss adalah Gaussian heteroscedastic pada
`log1p(target)` ditambah smooth-L1 terhadap identitas Atwater
`kalori ≈ 4*karbohidrat + 4*protein + 9*lemak`. Ensemble tiga seed menggabungkan
aleatoric dan epistemic variance. Faktor scale dari diameter piring dibatasi 0,5–2,0
dan tidak dianggap rekonstruksi 3D. Interval 90% dikalibrasi pada sembilan peserta
CGMacros calibration dan dievaluasi sekali pada sembilan peserta test.

Nilai nutrisi tidak masuk risk pipeline sampai pengguna memilih label, mengoreksi
porsi bila perlu, dan mengirim `confirmed_by_user=true` beserta versi sumber.

## 5. Model risiko

### 5.1 Cohort dan label

NHANES dibatasi ke usia 20–60, tidak hamil, dan belum didiagnosis atau diobati untuk
diabetes. Label HbA1c: normal <5,7%; prediabetes 5,7–6,4%; diabetes-range >=6,5%.
FPG dianalisis terpisah. Survey examination weights dipakai pada baseline dan metrik
yang mendukung weight.

### 5.2 Representasi window

Request 14 hari dibagi menjadi dua window tujuh hari. Fitur meliputi 24 nilai
aktivitas per jam, mean/variability, steps, ringkasan energi dan makro, late-meal
ratio, profil statis, coverage, serta explicit missingness masks. Window valid
memerlukan setidaknya empat hari aktivitas dan tiga hari meal terkonfirmasi.

### 5.3 Kandidat dan fallback

Fallback adalah ensemble tiga seed survey-weighted LightGBM. Kandidat deep memakai
TCN aktivitas, MLP nutrisi, MLP profil statis, missingness masks, quality gates, dan
ordinal gated fusion. Deep model hanya boleh dipromosikan bila AUROC meningkat >=0,01
tanpa memperburuk Brier >0,01. Kondisi promosi belum tercapai pada realisasi ini;
kode kandidat dipertahankan sebagai eksperimen, bukan artifact produksi.

### 5.4 Kalibrasi, uncertainty, dan interpretasi

Probabilitas setiap seed diubah menjadi logits, dibagi temperature calibration, lalu
dirata-rata. Window digabung dengan quality weight. Split conformal memakai score
`1-p_y` dan finite-sample higher quantile pada alpha 0,10. Faktor pendorong runtime
adalah ringkasan association yang stabil; SHAP dipakai untuk audit baseline offline.
Keduanya tidak menyatakan kausalitas.

## 6. Desain evaluasi dan iteration discipline

Iteration 1 melakukan data QA dan baseline; iteration 2 mencoba regularisasi dan
kalibrasi; iteration 3 dibatasi pada ONNX parity, quantization, latency, dan hardening.
NHANES 2013–2014 dibuka sekali setelah freeze. Karena gate AUROC dan sensitivitas
gagal, tidak ada penyesuaian threshold/model berdasarkan test tersebut.

Risk test melaporkan AUROC 0,722 (bootstrap peserta 95%: 0,697–0,749), sensitivitas
0,842, spesifisitas 0,450, ECE 0,041, slope 0,838, Brier 0,173, dan conformal
coverage 0,943. Selisih sensitivitas subgroup sex yang dapat dinilai 0,017.

Audit perturbasi tanpa refit menunjukkan AUROC 0,746 saat fitur aktivitas diganti
reference development, 0,713 saat nutrisi dihilangkan, dan 0,554 saat profil
dihilangkan (input penuh 0,722). Kenaikan setelah menghilangkan aktivitas merupakan
red flag generalisasi, bukan alasan untuk merancang ulang model pada test yang sama.

Food gate dilaporkan per komponen. Bila salah satu model belum lolos, API tetap bisa
menyajikan komponen yang lolos dengan `status=partial`, `warnings`, dan reason yang
eksplisit. Tidak ada dummy model untuk membuat readiness tampak hijau.

Hasil food release: recognition macro-F1 0,616, top-3 0,854, dan ECE 0,044;
nutrition CGMacros calorie MAE 293,6 kcal, MAPE 74,7%, bias −230,9 kcal, dan
coverage 0,922. Recognition dan nutrition sama-sama gagal gate utama. Karena tidak
ada segmenter/recognizer yang dipromosikan, food API sengaja not-ready; nutrition
tidak boleh disajikan sendirian tanpa pemeriksaan keberadaan makanan.

## 7. API dan deployment

Risk dan food berada pada container berbeda agar memori CV tidak membebani layanan
tabular. PyTorch hanya untuk training; ONNX Runtime CPU untuk inference. Container
non-root, filesystem read-only, no-new-privileges, cap-drop ALL, tmpfs terbatas,
health/readiness terpisah, dan access log dimatikan. Model file diverifikasi checksum
sebelum session ONNX dibuat.

`POST /v2/food/analyze` menerima multipart foto. `POST /v2/risk/predict` menerima
jurnal 14 hari dan provenance. `/v1/risk/*` tetap satu versi sebagai adapter yang
abstain bila fitur v2 tak dapat direkonstruksi. Middleware memaksa no-store,
request ID, dan nosniff. API key opsional untuk development dan wajib di deployment.

## 8. Privacy, security, dan governance

Foto diproses in-memory dan tidak dicatat. Nilai kesehatan tidak masuk access log.
Raw data studi berada di luar Git. Untuk pilot nyata diperlukan informed consent,
persetujuan etik, encryption at rest/in transit, RBAC, audit log, retensi/penghapusan,
data subject withdrawal, DPIA, review klinis, canary release, serta rollback.

Prompt atau model generatif tidak digunakan untuk memberi diagnosis, dosis, atau
saran terapi. Sistem tidak boleh digunakan untuk mengecualikan pemeriksaan seseorang
yang memiliki gejala atau indikasi klinis.

## 9. Reproducibility dan test matrix

Unit tests mencakup checksum, manifest synthetic rejection, safe extraction,
threshold label, pHash split leakage, window validity, Atwater penalty, calibration,
conformal set, RLE, MIME mismatch, corrupted image, decompression bomb, API key,
no-store, v1 adapter, dan corrupted artifact. Training melakukan ONNX parity dan
quantization drift check sebelum artifact ditulis. OpenAPI diekspor deterministik.

Metrik machine-readable, model cards, dataset card, manifest, source code, dan PDF
ini adalah satu release bundle. Container Compose perlu diverifikasi lagi pada host
yang menyediakan Docker; lingkungan pembuatan artifact ini tidak memiliki daemon
Docker.

## 10. Interpretasi akhir dan pekerjaan lanjutan

Engineering pipeline dapat direproduksi dan gagal secara aman, tetapi acceptance
klinis/model belum penuh. Risk artifact belum lolos AUROC/sensitivity; source In-TFK
tidak tersedia; segmentasi/nutrisi tergantung dataset besar yang harus menyelesaikan
benchmark. Langkah sah berikutnya bukan menyesuaikan test, melainkan mengumpulkan
kohort prospektif multisitus Indonesia dengan observasi 14 hari, device diversity,
dan HbA1c/FPG dekat periode observasi.

## Referensi utama

- Concept paper RitmaGula, Datathon 2026.
- UECFoodPixComplete: https://mm.cs.uec.ac.jp/uecfoodpix/
- In-TFK: https://doi.org/10.1186/s40537-023-00728-1
- Indonesian Food Image: https://doi.org/10.17632/vtjd68bmwt.1
- CGMacros: https://doi.org/10.13026/8teq-qw13
- Nutrition5k: https://github.com/google-research-datasets/Nutrition5k
- NHANES: https://wwwn.cdc.gov/nchs/nhanes/
