# Dataset Card — RitmaGula AI v2

## Kebijakan data

Pipeline hanya menerima manifest schema v2 dengan `synthetic=false`. Raw data,
gambar, dan tabel peserta tidak masuk Git. Setiap file diverifikasi SHA-256 sebelum
dipakai. Augmentasi dibatasi pada crop, rotasi, flip, dan perubahan pencahayaan;
SMOTE, gambar generatif, peserta buatan, dan label buatan dilarang.

## Sumber

| Sumber | Peran | Versi / akses | Lisensi | Catatan |
|---|---|---|---|---|
| UECFoodPixComplete | Segmentasi makanan | 10.000 gambar, 103 kelas | riset nonkomersial | 9.000 train + 1.000 official test terverifikasi. Mirror commit-pinned hanya transport; tiga SHA dan 10.000 pasangan JPEG/PNG tersimpan di manifest. Calibration TTA mIoU 0,485/macro-Dice 0,634; official test belum dibuka dan tidak ada segmenter yang dipromosikan. |
| In-TFK | Recognition Indonesia | professional transport v3; 1.643 foto/34 kelas | CC BY-SA 4.0 pada transport Kaggle | Model dilatih pada subset profesional. Audit mendeteksi 64/66 capture-burst proxy melintasi reconstructed split; subset smartphone 1.020 foto dari paper tidak ada di archive publik. Skor internal tidak valid untuk promosi. |
| Indonesian Food Image, DOI 10.17632/vtjd68bmwt.1 | External domain audit recognition | v1; 9.077 foto pada disk | CC BY 4.0 | Sepuluh kelas; sumber awal gambar berupa web search yang ditinjau. Sebanyak 700 foto dari tujuh label overlap dipakai untuk coarse external audit dan 300 foto tiga kelas lain untuk unknown audit; tidak menjadi pengganti 34 kelas In-TFK. |
| CGMacros, DOI 10.13026/8teq-qw13 | Nutrisi dan evaluasi end-to-end | v1.0.0; 45 peserta | CC BY-NC-SA 4.0 | Kecil, nonkomersial, bukan validasi populasi Indonesia. |
| TKPI 2020 Kementerian Kesehatan RI | Profil nutrisi MVP setelah konfirmasi | edisi 2020; PDF resmi 6.270.131 byte | publikasi pemerintah; hak redistribusi tidak diasumsikan | Enam label memakai kecocokan langsung; label lain memakai analog yang ditandai dan interval resep lebih lebar. Bukan ground truth foto atau data training CV. |
| Nutrition5k | Inisialisasi nutrition regressor | checkpoint CC BY; archive 181 GB tidak diunduh | CC BY 4.0 | Hanya checkpoint dan metadata; benchmark/fine-tune wajib di CGMacros. |
| NHANES 2011–2012 | Development + calibration risk | cycle G | public domain AS | PAX tujuh hari, recall diet, antropometri, HbA1c/FPG. |
| NHANES 2013–2014 | Temporal external test risk | cycle H | public domain AS | Dibuka sekali setelah freeze konfigurasi. |

URL, DOI, lisensi, tanggal akses, resolved URL, byte count, sample count, dan checksum
lengkap tersimpan per sumber di `data/manifests/*.json`. Contoh fallback recognition:

```text
file    = indonesian_food_image_v1.zip
bytes   = 110332093
sha256  = cb53c7847773e61345d1a0142ec6e84575986fe4a331ae8f98d65cdac35f1722
samples = 9077
```

UECFoodPixComplete diambil melalui mirror transport pada commit
`184b0fcae54e865852d36da5a55e2c78c0c953f3`. Identitas, lisensi, dan citation tetap
mengikuti UEC. Manifest multi-file memverifikasi total 721.976.398 byte, 9.000 train,
1.000 official test, encoding JPEG/PNG, kesamaan dimensi/ID, serta mask label 0-102.
Raw data tidak boleh didistribusikan ulang atau dipakai komersial.

In-TFK professional transport memiliki SHA-256
`4bb3dd4c2625a415aef97c9faa008f15035f4975f4d53feef53b4bfd414f8d4a`
dan ukuran 3.333.362.020 byte. Sebanyak 1.643 gambar berlabel/34 kelas dapat dipakai;
dua gambar tidak direferensikan metadata. pHash mengurangi near-duplicate identik,
tetapi tidak memisahkan rangkaian multi-angle dari hidangan yang sama. Karena sebagian
besar kelas memiliki kurang dari tiga capture burst, professional subset tidak dapat
dibagi menjadi development/calibration/test yang independen pada tingkat sesi.

## Populasi risk model

NHANES difilter ke usia 20–60 tahun, tidak sedang hamil, serta belum memiliki
diagnosis atau pengobatan diabetes. Setelah merge dan quality rules terdapat 2.808
peserta development/calibration (2011–2012) dan 2.940 peserta temporal test
(2013–2014). Distribusi label test: normal 2.294, prediabetes 587, dan
diabetes-range 59.

Label primer menggunakan HbA1c: normal `<5,7%`, prediabetes `5,7–6,4%`, dan
diabetes-range `>=6,5%`. FPG hanya sensitivity analysis; tidak dicampur ke label
primer.

## Split dan leakage control

- NHANES: cycle waktu berbeda untuk development/calibration versus test.
- Foto: connected component perceptual-hash dengan jarak Hamming maksimum 4.
- CGMacros: peserta, bukan gambar atau meal, menjadi unit split 27/9/9.
- Klaster foto yang berisi lebih dari satu label dikeluarkan seluruhnya dan jumlahnya
  disimpan di manifest artifact.
- Test tidak dipakai untuk memilih seed, hyperparameter, threshold, atau interval.

## Risiko bias dan penggunaan yang dilarang

NHANES tidak merepresentasikan distribusi demografi, perangkat, pola makan, atau
akses kesehatan Indonesia. Dataset foto fallback hanya sepuluh kelas dan tidak
menyediakan evaluasi smartphone terkontrol. CGMacros hanya 45 peserta. Dataset ini
tidak mendukung diagnosis, klaim performa nasional, komersialisasi artifact
nonkomersial, pengambilan keputusan pengobatan, atau estimasi kausal efek perilaku.
