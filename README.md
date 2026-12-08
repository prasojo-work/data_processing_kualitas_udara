# Prakiraan PM2.5 Per Jam di Tujuh Kota Indonesia

Panel data kualitas udara dan cuaca per jam untuk tujuh kota besar di Indonesia,
disiapkan sebagai dasar studi prakiraan konsentrasi PM2.5.

## Pertanyaan penelitian

Apakah satu model global lintas kota mengalahkan tujuh model terpisah ketika
memperkirakan PM2.5 beberapa jam ke depan? Dan seberapa jauh horizon prakiraan
bisa diperpanjang sebelum model tidak lagi lebih baik daripada baseline naif?

## Sumber data

| Sumber | Endpoint | Isi |
| --- | --- | --- |
| Open-Meteo Air Quality | `air-quality-api.open-meteo.com` | PM2.5, PM10, NO2, CO, O3, SO2, US AQI |
| Open-Meteo Archive | `archive-api.open-meteo.com` | suhu, kelembapan, presipitasi, kecepatan & arah angin, boundary layer height, tekanan |

Keduanya gratis dan tidak memerlukan API key. Data diunduh ulang lewat skrip,
tidak disimpan di dalam repo.

## Peringatan penting: ini bukan pengukuran stasiun darat

Nilai PM2.5 berasal dari **reanalisis CAMS (Copernicus Atmosphere Monitoring
Service)**, yaitu keluaran model atmosfer global, bukan pembacaan sensor di
permukaan. Konsekuensinya, project ini pada dasarnya memprakirakan sebuah model
dengan model.

Keputusan ini diambil karena data ISPU resmi DKI Jakarta dan dataset Satu Data
Jakarta berstatus terbatas dan tidak dapat diakses publik saat project dimulai.
Batasan ini dicatat terbuka agar pembaca dapat menilai hasilnya dengan tepat,
bukan disembunyikan.

## Cakupan

- Tujuh kota: Jakarta, Bandung, Surabaya, Medan, Semarang, Makassar, Palangka Raya
- Granularitas per jam, mulai 1 Oktober 2022 sampai 1 Desember 2026
- 255.864 baris gabungan

## Temuan audit data

Hasil `uv run python -m airquality.audit` dan pemeriksaan lanjutan:

- Tidak ada duplikat `(city, time)` dan `pm2_5` terisi penuh di seluruh baris.
- `boundary_layer_height` kosong pada 4.368 jam per kota, persis pada
  2024-01-01 07:00 sampai 2024-07-01 06:00. Celah ini identik di ketujuh kota,
  sehingga berasal dari arsip ERA5, bukan dari proses pengunduhan. Kolom ini
  perlu diimputasi atau dibuang, dan keputusannya harus dicatat.
- Palangka Raya memiliki ekor distribusi ekstrem: median 9,4 tetapi maksimum
  3.255,9 µg/m³. Nilai ekstrem terkumpul pada musim kebakaran lahan gambut
  (September–Oktober 2023 dan Juli–November 2026), jadi ini sinyal nyata, bukan
  galat. Konsekuensinya target bersifat sangat berekor berat: metrik berbasis
  kuadrat akan dikuasai segelintir jam, sehingga transformasi log atau quantile
  loss perlu dipertimbangkan sejak awal.
- Median PM2.5 per kota: Jakarta 61,7 · Bandung 48,2 · Surabaya 31,7 ·
  Semarang 27,8 · Medan 27,2 · Makassar 15,0 · Palangka Raya 9,4.

## Cara menjalankan

```bash
uv sync
uv run python -m airquality.fetch   # unduh data ke data/raw/
uv run python -m airquality.audit   # ringkasan kualitas data
uv run pytest
```

## Fitur

`src/airquality/features.py` membentuk 31 fitur per baris, dihitung per kota
pada data yang terurut waktu:

- **Lag target** 1, 2, 3, 6, 12, 24, 48, dan 168 jam, plus nilai jam berjalan.
- **Rolling** rata-rata dan simpangan baku pada jendela 6, 24, dan 168 jam.
- **Kalender** linear dan siklikal (jam, hari, bulan, akhir pekan, sin/cos).
- **Cuaca** suhu, kelembapan, presipitasi, angin, dan tekanan permukaan.

Aturan yang dipegang: untuk baris dengan waktu asal `t`, semua fitur hanya
memakai informasi sampai `t` inklusif, sedangkan target berada di `t + horizon`.
Aturan ini diuji dengan cara mengubah nilai setelah `t` dan memastikan fitur
tidak berubah sedikit pun (`tests/test_features.py`).

`boundary_layer_height` dikeluarkan secara bawaan karena celah enam bulannya
akan membuang 12,4% baris; tanpa kolom itu sisa baris tak terpakai hanya 0,46%.
Memasukkannya kembali harus melalui imputasi yang dampaknya diukur.

## Hasil backtest awal

`uv run python -m airquality.backtest` menjalankan tiga fold expanding window
pada tiga horizon, membandingkan persistence, naif musiman, satu model global,
dan tujuh model lokal. MAE pada horizon 1 jam:

| Model | Semua kota | Tanpa Palangka Raya |
| --- | --- | --- |
| persistence | **7,375** | 5,786 |
| hgb_local | 8,747 | **4,112** |
| hgb_global | 9,187 | 4,150 |
| seasonal_naive | 17,280 | 13,994 |

Kesimpulannya berubah total hanya karena satu kota. Secara agregat persistence
menang, tetapi per kota model ML menang di enam dari tujuh kota. Palangka Raya
sendirian membalik urutan: 1,76% jamnya di atas 500 ug/m3 dan 0,71% di atas
1.000 ug/m3, sementara mediannya 9,4. Galat kuadrat di kota itu cukup besar
untuk menenggelamkan keunggulan di enam kota lain.

Catatan lain: naif musiman dengan jarak mundur `(24 - h mod 24) mod 24` otomatis
identik dengan persistence pada horizon kelipatan 24, jadi pada h = 24 dan 72
keduanya memang bukan pembanding yang berbeda. Selisih global versus lokal juga
tipis (4,150 versus 4,112), jauh lebih kecil daripada dampak penanganan ekor
distribusi.

### Transformasi log tidak menyelesaikan masalah

Dugaan awal bahwa `log1p` pada target akan memperbaiki keadaan ternyata salah.
Pada horizon 1 jam, MAE agregat justru naik dari 8,747 menjadi 9,018. Di enam
kota normal perubahannya nyaris tidak terasa (dalam rentang 0,1), sedangkan di
Palangka Raya hasilnya memburuk dari 36,56 menjadi 38,28.

Sebabnya bukan penalaan, melainkan batas struktural model pohon. Pada fold
ketiga, nilai maksimum data latih Palangka Raya hanya 568 sementara data uji
mencapai 3.256, dan ada 551 jam uji yang melampaui maksimum latih. Model pohon
tidak dapat menghasilkan nilai di luar rentang yang pernah dilihatnya, sehingga
ia berhenti di sekitar 568 sementara persistence dengan mudah ikut naik karena
membawa nilai terakhir. Transformasi log tidak mengubah batas itu.

Kesimpulannya: pada kota dengan lonjakan di luar riwayat latihan, persistence
bukan baseline yang lemah melainkan pembanding yang secara struktural sulit
dikalahkan oleh model pohon. Perbaikan yang masuk akal adalah memodelkan selisih
terhadap nilai terakhir, bukan levelnya.

### Memodelkan selisih memperbaiki semuanya

Model dilatih pada `y[t+h] - y[t]`, lalu hasilnya ditambahkan kembali ke nilai
terakhir. Dengan begitu persistence menjadi dasar prediksi, sehingga lonjakan
tetap terbawa dan model hanya perlu belajar besarnya koreksi.

MAE rata-rata seluruh kota:

| Horizon | persistence | delta terbaik | Perbaikan |
| --- | --- | --- | --- |
| 1 jam | 7,375 | **5,646** | 23,4% |
| 24 jam | 17,280 | **15,986** | 7,5% |
| 72 jam | 20,327 | **17,960** | 11,6% |

Pada horizon 1 jam, model delta mengalahkan persistence di **ketujuh kota**,
termasuk Palangka Raya: 15,45 berbanding 16,91, setelah sebelumnya model level
gagal telak di sana dengan 36,56. RMSE Palangka Raya turun dari 112,04 menjadi
44,37, yang menunjukkan kegagalan ekstrapolasi memang sumber masalahnya.

Pertanyaan penelitian juga akhirnya terjawab: `hgb_global_delta` menang atas
`hgb_local_delta` pada ketiga horizon (5,646 vs 5,738 · 15,986 vs 16,557 ·
17,960 vs 18,553). Jadi satu model global memang mengalahkan tujuh model
terpisah, tetapi baru terlihat setelah target dimodelkan sebagai selisih. Pada
model level, keduanya hampir seri dan sama-sama kalah dari persistence.

## Interval prediksi dan klasifikasi

`uv run python -m airquality.uncertainty` membentuk interval dari regresi
kuantil 10% dan 90% pada target selisih, lalu membandingkannya dengan interval
naif (persistence ditambah kuantil selisih data latih). Cakupan nominalnya 80%.

| Horizon | Cakupan model | Cakupan naif | Lebar model | Lebar naif |
| --- | --- | --- | --- | --- |
| 1 jam | 0,751 | 0,702 | 11,19 | 10,70 |
| 24 jam | 0,755 | 0,733 | 35,61 | 32,83 |

Cakupan model belum mencapai nominal 80%, tetapi jauh lebih stabil antar kota:
0,709 sampai 0,794, sedangkan interval naif berkisar 0,475 (Jakarta) sampai
0,890 (Semarang). Artinya interval naif sangat bagus di kota bersih dan gagal di
kota tercemar, sementara model tidak terlalu bagus di mana pun. Perbaikan yang
tepat adalah kalibrasi conformal pada data validasi, bukan menambah lebar
interval secara sembarang.

Untuk klasifikasi jam berbahaya dengan ambang 35 ug/m3, PR-AUC mencapai 0,981
pada horizon 1 jam dan 0,810 pada 24 jam. Angka agregat perlu dibaca hati-hati:
base rate-nya berkisar 0,090 (Makassar) sampai 0,859 (Jakarta), sehingga ambang
35 praktis selalu terlampaui di Jakarta tetapi jarang di Makassar. Satu angka
rata-rata tidak mewakili keduanya.

Satu jebakan metodologis yang sempat masuk ke kode: pada fold uji tanpa satu pun
kejadian berbahaya, presisi dan recall sebenarnya tidak terdefinisi, tetapi
implementasi awal mengembalikan 0,0 sehingga ikut merata-ratakan Palangka Raya
menjadi recall 0,326. Setelah diperbaiki menjadi NaN, recall kota itu menjadi
0,977 — dan pada musim kebakaran memang presisinya 0,983.

## Kalibrasi conformal

`uv run python -m airquality.conformal` menerapkan Conformalized Quantile
Regression. Dalam setiap fold, data latih dibelah menurut waktu: 80% awal untuk
melatih model kuantil, 20% akhir untuk menghitung margin, sehingga data
kalibrasi tidak pernah dilihat model.

| Horizon | Mentah | Global | Per kota | Naif | Nominal |
| --- | --- | --- | --- | --- | --- |
| 1 jam | 0,729 | 0,777 | 0,780 | 0,684 | 0,80 |
| 24 jam | 0,745 | 0,797 | 0,796 | 0,722 | 0,80 |

Biaya pelebarannya sederhana: lebar interval naik dari 10,86 ke 11,51 pada
horizon 1 jam, dan dari 35,09 ke 37,47 pada 24 jam, yaitu sekitar 6 sampai 7%.
Pada horizon 24 jam cakupan praktis mencapai nominal.

Namun kalibrasi per kota punya satu kegagalan yang perlu dicatat. Untuk
Palangka Raya hasilnya 0,729, lebih buruk daripada kalibrasi global yang
mencapai 0,809. Sebabnya, jendela kalibrasi kota itu jatuh pada periode tenang
sementara jendela ujinya memuat musim kebakaran, sehingga margin yang dihitung
terlalu kecil. Asumsi pertukaran yang mendasari conformal memang tidak terpenuhi
di sana. Karena keunggulan rata-ratanya tipis tetapi mode kegagalannya parah,
kalibrasi global adalah pilihan yang lebih aman.

## Struktur

```
src/airquality/config.py    daftar kota, rentang tanggal, variabel
src/airquality/fetch.py     pengunduh Open-Meteo
src/airquality/audit.py     ringkasan kelengkapan dan duplikat
src/airquality/panel.py     pemuat panel dan kolom kalender
src/airquality/features.py  fitur lag, rolling, kalender, cuaca
src/airquality/backtest.py  walk-forward, baseline, dan metrik galat
src/airquality/uncertainty.py  interval kuantil dan klasifikasi ambang bahaya
src/airquality/conformal.py    kalibrasi cakupan interval (CQR)
tests/                      uji unit, termasuk uji anti-kebocoran data
notebooks/                  01_audit_eda.ipynb, 02_hasil_model.ipynb
tools/                      pembangun notebook
docs/                       01_audit_eda.html, 02_hasil_model.html
data/raw/                   hasil unduhan, tidak di-commit
data/processed/             hasil backtest, di-commit agar notebook dapat dijalankan ulang
```
