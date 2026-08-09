# Model Card - Food AI v2.1

## Tujuan dan keluaran

Food AI memeriksa security/quality foto. Mode strict hanya menyajikan komponen yang
promoted. Mode deployable `mvp_assist` memakai segmenter/recognizer eksperimen untuk
mask/crop dan kandidat top-3, lalu menahan seluruh nilai nutrisi sampai pengguna
mengonfirmasi label, porsi, jumlah yang dimakan, dan bahan tambahan.

Status keseluruhan: research-only, `clinical_use_allowed=false`, dan nonkomersial
untuk artifact/dataset NC. Promotion dinilai per komponen; API tidak memuat model
yang gagal gate sebagai hasil final. Mode assist diberi label evidence
`experimental_assist` dan tidak mengubah status promotion.

## Mode MVP assist

Setelah konfirmasi, estimator memakai profil TKPI 2020 per 100 g untuk kecocokan
langsung atau analog yang ditandai eksplisit. Ia menambahkan modifier minyak,
santan, gula, dan susu kental manis, lalu menghasilkan point estimate dan interval
90% yang memasukkan ketidakpastian porsi/resep. Semua 34 label recognizer mempunyai
profil. Endpoint analyze selalu mengembalikan `nutrition=null`; endpoint confirm
menghasilkan `journal_meal` dengan `confirmed_by_user=true`.

Audit runtime memakai delapan foto alami CGMacros dan 24 inference: p95 793 ms pada
CPU, kandidat top-3 muncul di setiap run, nutrisi foto-only selalu ditekan, dan
bundle container 91,53 MiB. Ini bukti engineering/deployment, bukan bukti akurasi.

## Segmentasi

SegFormer-B0 dilatih pada UECFoodPixComplete: 9.000 training images dipisah dengan
pHash menjadi 7.647 development dan 1.353 calibration; official test 1.000 foto
tetap terkunci sampai kandidat frozen memenuhi calibration gate. Training memakai
103 logits, inverse-sqrt class weights, background cap 0,25, CE plus soft-Dice,
augmentasi non-generatif, dan native-logit loss. Full-resolution mask tetap dipakai
untuk evaluasi.

Gate: mIoU >=0,50 dan macro-Dice >=0,60 pada official test, full-dataset run, ONNX
parity <=1e-4, serta one-time test unlock. Angka frozen dan promotion decision berada
di `reports/food_segmentation_metrics.json`.

Hasil frozen calibration setelah 12 epoch dan deployment-only horizontal-flip TTA
adalah mIoU 0,485, macro-Dice 0,634, dan pixel accuracy 0,810. ONNX parity max abs
4,29e-6. Karena mIoU masih 0,015 di bawah gate, official test tetap terkunci dan
`promotion.segmenter=false`; macro-Dice yang lolos sendiri tidak cukup untuk promosi.

## Recognition

EfficientNetV2-S dilatih pada 1.643 foto profesional In-TFK/34 kelas dan diekspor ke
ONNX (80.747.456 byte; parity max abs 7,63e-6). pHash split berisi 1.147 development,
259 calibration, dan 237 test. Temperature 0,25 menghasilkan:

| Evidence | Macro-F1 | Top-3 / accuracy | ECE | Keputusan |
|---|---:|---:|---:|---|
| In-TFK pHash-held-out internal | 1,000 | top-3 1,000 | 0,023 | tidak valid untuk promosi |
| External natural coarse, 700 known | 0,213 | accuracy 0,204 | - | gagal generalisasi |

Internal 1,000 adalah red flag, bukan keberhasilan deployment. Audit menemukan 64
dari 66 proxy capture burst multi-angle melintasi reconstructed split dan mencakup
1.619/1.643 foto. Subset smartphone 1.020 foto dari publikasi tidak ada dalam archive
publik. Pada 300 foto kelas unknown, recall 0,960 tetapi known acceptance hanya 0,054.
`promotion.recognizer=false`.

## Estimasi nutrisi

CGMacros memakai split participant-safe 27/9/9. Baseline frozen yang pernah membuka
test menghasilkan calorie MAE 252,0 kcal, MAPE 97,7%, bias -105,3 kcal, dan coverage
0,928. Cabang mass tidak dapat dievaluasi karena CGMacros tidak memiliki measured
mass per foto.

Enam iterasi baru dibandingkan hanya pada sembilan calibration participants:
DINOv2 frozen, spatial pooling, token head, last-block fine-tuning, dan dua
NutriConsistNet last-stage run. Kandidat terbaik adalah DINOv2 last-block dengan MAE
204,5 kcal, MAPE 67,8%, dan bias -50,3 kcal. Gate 120 kcal/30%/30 kcal tetap gagal;
test baru tidak dibuka dan `promotion.nutrition=false`.

Foto RGB tunggal tidak mengidentifikasi kedalaman, hidden oil, saus, atau resep.
Plate diameter hanyalah weak bounded scale prior. Output nutrisi tidak boleh dipakai
untuk dosis insulin atau perhitungan diet klinis tanpa verifikasi ahli.

## Gate release

| Komponen | Gate utama | Status |
|---|---|---|
| Segmentasi | mIoU >=0,50; macro-Dice >=0,60; full official test | gagal calibration mIoU (0,485); test terkunci |
| Recognition | macro-F1 >=0,75; top-3 >=0,90; ECE <=0,08; independent domain test | gagal independence/domain |
| Nutrisi | MAE <=120 kcal; MAPE <=30%; bias abs <=30 kcal; coverage 80-95% | gagal error/bias |
| Deployment MVP assist | bundle <=512 MB; p95 CPU-4 <=3 s; konfirmasi wajib | lulus audit engineering: 91,53 MiB; p95 793 ms |

## Perilaku aman

- MIME palsu, decompression bomb, foto korup, >10 MB, >20 MP, blur/pencahayaan buruk,
  dan no-food evidence menghasilkan reject/flag/abstention.
- Komponen unpromoted dilaporkan sebagai `*_not_promoted`, bukan diisi dummy.
- `model_versions` hanya menyatakan komponen yang benar-benar aktif; yang lain
  bernilai `not_promoted`.
- Foto diproses in-memory dan tidak dicatat.
- Semua respons menetapkan `requires_user_confirmation=true` dan
  `clinical_use_allowed=false`.
- Estimasi TKPI/analog tidak boleh dilaporkan sebagai hasil computer vision murni.

## Bukti yang masih dibutuhkan

1. Smartphone dataset 34 kelas dengan split participant/capture-session independen.
2. Portion mass terukur atau multi-view/depth dan recipe metadata.
3. Evaluasi prospektif makanan Indonesia dari beragam perangkat dan pencahayaan.
