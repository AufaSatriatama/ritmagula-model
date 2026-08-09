# Model Card - Risk AI v2.1

## Ringkasan

Artifact aktif `nhanes-stable-two-stage-logistic-2.1.0` adalah model two-stage
logistic berbobot survei. Tahap pertama memperkirakan disglikemia dan tahap kedua
membagi probabilitas positif menjadi prediabetes versus diabetes-range. Model kecil
ini dipilih sebagai fallback karena kandidat LightGBM/deep dengan fitur aktivitas dan
diet tidak stabil lintas cycle.

Status: **dipromosikan untuk API riset** (`promoted_for_research_api=true`) dan
**bukan alat klinis** (`clinical_use_allowed=false`). Promosi berarti seluruh gate
engineering/statistik yang ditentukan lulus pada benchmark yang tersedia; ini tidak
berarti tervalidasi untuk Indonesia atau layak mendiagnosis diabetes.

## Training dan input

- Development/calibration: NHANES 2011-2012, n=2.808.
- Temporal benchmark: NHANES 2013-2014, n=2.940.
- Fitur stabil: usia, sex, BMI, lingkar pinggang, waist-to-height ratio, hipertensi.
- Kalibrasi: weighted Platt calibration yang tertanam di ONNX.
- Ketidakpastian: split-conformal, target coverage 90%.
- Runtime: ONNX Runtime CPU; graph 3.699 byte; parity memenuhi 1e-5.

Jurnal aktivitas dan asupan 14 hari tetap divalidasi oleh kontrak API dan dipakai
untuk quality/abstention. Fallback terpilih tidak memakai cabang tersebut untuk skor
karena kontribusinya tidak stabil pada cycle waktu berikutnya. Respons menyatakan
faktor yang benar-benar dipakai dan tetap memuat kualitas modalitas.

## Hasil benchmark temporal

| Metrik | Hasil | Gate | Status |
|---|---:|---:|---|
| AUROC disglikemia | 0,751 | >=0,750 | lulus |
| Sensitivitas | 0,881 | >=0,850 | lulus |
| Spesifisitas | 0,452 | >=0,400 | lulus |
| ECE multiclass | 0,028 | <=0,050 | lulus |
| Calibration slope | 1,130 | 0,8-1,2 | lulus |
| Conformal coverage | 0,952 | >=0,900 | lulus |
| Sensitivity gap sex | 0,049 | <=0,100 | lulus |
| Brier disglikemia | 0,129 | laporan | - |

Bootstrap peserta 1.000 replikasi memberi CI 95% AUROC 0,725-0,775. Distribusi
kelas test adalah 2.294 normal, 587 prediabetes, dan 59 diabetes-range.

## Caveat test reuse

NHANES 2013-2014 telah dibuka untuk kandidat model sebelumnya. Perbaikan loader
kalori dan penggantian ke fitur antropometri stabil dilakukan setelah kegagalan itu,
sehingga angka di atas adalah **temporal benchmark reuse**, bukan untouched external
test baru. Konfigurasi dan reuse dicatat di manifest. Bukti selanjutnya yang sah
adalah kohort Indonesia baru; benchmark ini tidak boleh dituning ulang.

## Kandidat deep yang ditahan

TCN aktivitas, MLP nutrisi/profil, missingness masks, quality gates, dan ordinal
fusion tiga seed tersedia di `artifacts/risk_deep/`. Kandidat tersebut mencapai
AUROC 0,741 dan sensitivitas 0,906, tetapi gagal Brier, ECE, slope, spesifisitas,
coverage, dan improvement rule terhadap fallback baru. Registry tidak mengaktifkan
artifact deep.

## Perilaku inference

Request tanpa window berkualitas cukup menghasilkan abstention. Request valid
menghasilkan probabilitas tiga kelas, probabilitas disglikemia, conformal prediction
set, risk level, quality per window, uncertainty, dan faktor pendorong. Penjelasan
adalah association model, bukan kausalitas.

## Penggunaan yang dilarang

Model tidak boleh dipakai untuk diagnosis, dosis insulin/obat, menyingkirkan
pemeriksaan pada orang bergejala, atau menggantikan HbA1c/FPG dan tenaga kesehatan.
Threshold perlu dikalibrasi ulang untuk lokasi baru. Validasi prospektif multisitus
Indonesia dengan observasi 14 hari dan label laboratorium tetap wajib sebelum pilot
klinis.
