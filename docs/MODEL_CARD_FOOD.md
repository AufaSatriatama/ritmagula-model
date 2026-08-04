# Model Card — Food AI v2

## Tujuan dan keluaran

Food AI memeriksa keamanan/quality foto, menawarkan top-3 label makanan, menyediakan
mask RLE/bounding box bila segmenter memenuhi gate, dan mengestimasi massa, kalori,
karbohidrat, protein, serta lemak sebagai interval 90%. Semua hasil memerlukan
konfirmasi pengguna sebelum masuk risk model.

## Komponen

- Segmentasi: perbandingan SegFormer-B0 dan DeepLabV3+-MobileNet pada
  UECFoodPixComplete. Hanya kandidat mIoU >=0,50 dan macro-Dice >=0,60 yang boleh
  dipromosikan.
- Recognition: EfficientNetV2-S dengan pHash-grouped split, temperature scaling,
  top-3, serta unknown detection berbasis confidence/entropy.
- Nutrisi: ResNet-50 multi-target log-space dengan heteroscedastic loss,
  Atwater-consistency penalty, ensemble tiga seed, dan interval scale dari
  calibration participants CGMacros.

## Status realisasi

Recognition iteration 1 memakai 9.077 foto nyata, 4.919 klaster pHash, dan
mengecualikan 5 foto dari 2 klaster konflik label. Split berisi 6.359 development,
1.373 calibration, serta 1.340 test; hardware-limited training memakai maksimum 200
foto development per kelas dan satu seed. Hasil test: macro-F1 0,616, top-3 0,854,
top-1 0,627, ECE 0,044. Dua gate diskriminasi gagal sehingga
`promotion.recognizer=false`; ONNX tetap tersedia sebagai eksperimen dengan parity
drift 6,68e-6. Iterasi lanjutan pada test yang sama dihentikan untuk mencegah test
polishing.

Audit preprocessing deployment yang sudah diselaraskan menghasilkan macro-F1 0,621,
top-3 0,857, ECE 0,042, dan p95 recognizer-only 39,6 ms pada ONNX CPU empat thread.
Selisih kecil terhadap evaluator training berasal dari implementasi resize PIL versus
torchvision dan tidak mengubah gate. Latency full food pipeline tidak dinilai karena
kombinasi model tidak dipromosikan.

In-TFK tidak digunakan karena source link resmi telah dihapus. Segmentasi/nutrisi
yang belum memenuhi gate tidak disisipkan sebagai placeholder: API hanya memuat
komponen dengan `promotion=true` dan readiness gagal bila tidak ada komponen food
yang lolos.

UECFoodPixComplete tidak diunduh/dilatih pada run ini karena prioritas komputasi
diberikan pada recognition Indonesia dan evaluasi participant-level CGMacros.
`model_versions.segmenter=unavailable`; bagian segmentasi di bawah adalah pipeline
reproducible yang belum memiliki hasil release.

Nutrition memakai 1.594 foto berlabel CGMacros: 892 gambar/27 peserta development,
328/9 calibration, dan 374/9 test. QA mengeluarkan 1.553 foto tanpa target dan 50
baris di luar batas fisik, tanpa missing image file. Tiga head seed menghasilkan
calorie MAE 293,6 kcal, MAPE 74,7%, bias −230,9 kcal, dan interval coverage 92,2%.
Coverage serta bundle-size gate lulus, tetapi tiga gate error/bias gagal;
`promotion.nutrition=false`. Test peserta dibuka sekali dan tidak dipakai untuk
tuning lanjut. Mass branch tetap checkpoint Nutrition5k karena CGMacros tidak
memiliki massa gram dan karenanya tidak divalidasi lokal.

## Gate

| Komponen | Gate |
|---|---|
| Recognition | macro-F1 >=0,75; top-3 >=0,90; ECE <=0,08 |
| Segmentasi | mIoU >=0,50; macro-Dice >=0,60 |
| Nutrisi CGMacros test | calorie MAE <=120 kcal; MAPE <=30%; bias absolut <=30 kcal; interval coverage 80–95% |
| Deployment | ONNX parity; drift quantization <= batas script; seluruh artifact <=512 MB; p95 CPU-4 <=3 s |

## Batas keselamatan

Plate diameter adalah weak scale prior yang dibatasi, bukan pengukuran 3D. Hidden
ingredients, minyak, saus, dan occlusion dapat menghasilkan kesalahan besar. Unknown
food atau quality buruk harus menghasilkan abstention. Foto tidak disimpan atau
dicatat oleh API. Output tidak boleh dipakai untuk dosis insulin, diagnosis, atau
perhitungan diet klinis tanpa verifikasi ahli.
