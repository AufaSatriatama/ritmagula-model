# Model Card — Risk AI v2

## Ringkasan

Artifact `nhanes-lightgbm-ensemble-2.0.0` adalah ensemble tiga seed LightGBM
survey-weighted yang diekspor ke ONNX. Inputnya dua window tujuh hari berisi pola
aktivitas per jam, ringkasan nutrisi terkonfirmasi, missingness masks, usia, jenis
kelamin saat lahir, BMI, riwayat keluarga bila tersedia, dan hipertensi.

Status: **eksperimen, tidak dipromosikan** (`promoted_for_research_api=false`,
`clinical_use_allowed=false`). Deep gated-fusion tersedia sebagai implementasi
kandidat, tetapi tidak dipromosikan karena sumber NHANES hanya memberi satu periode
aktivitas tujuh hari dan baseline belum lolos gate temporal.

## Training dan kalibrasi

- Development/calibration: NHANES 2011–2012, n=2.808.
- Calibration holdout: 25%, group-exclusive.
- Ensemble seeds: 17, 43, 89.
- Kalibrasi: temperature scaling, T=1,696.
- Ketidakpastian: split-conformal, target coverage 90%.
- Temporal test: NHANES 2013–2014, n=2.940; dibuka sekali setelah freeze.
- ONNX parity max absolute drift: 2,61e-7.

## Hasil temporal external test

| Metrik | Hasil | Gate | Status |
|---|---:|---:|---|
| AUROC disglikemia | 0,722 | >=0,750 | gagal |
| Sensitivitas | 0,842 | >=0,850 | gagal |
| Spesifisitas | 0,450 | >=0,400 | lulus |
| ECE multiclass | 0,041 | <=0,050 | lulus |
| Calibration slope | 0,838 | 0,8–1,2 | lulus |
| Conformal coverage | 0,943 | >=0,900 | lulus |
| Brier disglikemia | 0,173 | laporan | — |

Bootstrap peserta 1.000 replikasi memberi CI 95% AUROC 0,697–0,749. Selisih
sensitivitas antar-kode sex NHANES adalah 0,017; masing-masing subgroup memiliki
lebih dari 100 outcome event sehingga gate dapat dinilai dan lulus.

Audit perturbasi reporting-only (tanpa refit) menghasilkan AUROC 0,746 ketika fitur
aktivitas diganti reference development, dibanding 0,722 pada input penuh. Ini
menunjukkan cabang aktivitas belum memberi generalisasi temporal yang andal dan
memperkuat keputusan untuk tidak mempromosikan deep fusion. Penghilangan nutrisi
memberi 0,713; penghilangan profil 0,554. Risk inference native memiliki p95 7,59 ms
pada 200 request, lulus target 100 ms; drift RSS selama loop 16 KB.

## Perilaku inference

Setiap window harus memiliki sedikitnya empat hari aktivitas valid dan tiga hari
jurnal meal terkonfirmasi. Dua logits window dikalibrasi lalu digabung menurut
kualitas. Tidak ada window valid menghasilkan abstention. Respons memuat
probabilitas tiga kelas, disglikemia, prediction set, kualitas modalitas, faktor
pendorong, ketidakpastian, dan semua versi model.

Penjelasan runtime adalah aproksimasi teragregasi dari importance/association pada
development set dan tidak boleh dibaca sebagai sebab-akibat. Laporan offline dapat
menggunakan SHAP untuk baseline.

## Keterbatasan

Ini bukan validasi Indonesia, bukan prediksi kejadian diabetes masa depan, dan bukan
alat diagnosis. Performance gate utama belum terpenuhi. Threshold tidak boleh
dituning pada temporal test yang sudah dibuka. Langkah berikut yang sah adalah
kohort multisitus baru dengan observasi 14 hari yang benar, perangkat yang beragam,
dan label laboratorium prospektif.
