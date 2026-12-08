"""Bangun notebook hasil pemodelan dari hasil backtest yang tersimpan."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NOTEBOOK = Path("notebooks/02_hasil_model.ipynb")


def markdown(text: str):
    return new_markdown_cell(text.strip())


def code(text: str):
    return new_code_cell(text.strip())


CELLS = [
    markdown(
        """
# Hasil pemodelan: dari baseline naif ke prakiraan terkalibrasi

Notebook ini merangkum tiga pertanyaan yang diajukan di awal, dan menjawabnya
dengan angka yang dihasilkan ulang oleh `airquality.backtest`,
`airquality.uncertainty`, dan `airquality.conformal`.

1. Apakah model machine learning mengalahkan baseline naif?
2. Satu model global atau tujuh model per kota?
3. Seberapa tepercaya prakiraan itu, dan bisakah dipakai menandai jam berbahaya?

Satu hal perlu diingat saat membaca: seluruh angka berasal dari tiga fold
expanding window yang tidak diacak. Tidak ada data uji yang pernah dilihat model
saat berlatih.
"""
    ),
    markdown(
        """
## Memuat hasil

Seluruh grafik dan tabel di bawah membaca berkas hasil yang disimpan pipeline.
Untuk membangun ulang hasilnya, jalankan lebih dulu:

```
uv run python -m airquality.backtest
uv run python -m airquality.uncertainty
uv run python -m airquality.conformal
```
"""
    ),
    code(
        """
import warnings
from pathlib import Path

import pandas as pd
import plotly.express as px
from IPython.display import HTML, display

warnings.filterwarnings("ignore")


def tampilkan(fig):
    \"\"\"Render gambar dengan plotly.js dari CDN, bukan ditanam di berkas.

    Plotly 7 tidak lagi menyediakan renderer "cdn", sedangkan renderer
    "notebook" menanam sekitar 5 MB plotly.js pada setiap gambar sehingga
    HTML hasil ekspor membengkak tanpa manfaat.
    \"\"\"
    display(HTML(fig.to_html(include_plotlyjs="cdn", full_html=False)))

akar = Path.cwd().parent if (Path.cwd().parent / "data").exists() else Path.cwd()
terolah = akar / "data" / "processed"

backtest = pd.read_csv(terolah / "backtest_results.csv")
uncertainty = pd.read_csv(terolah / "uncertainty_results.csv")
conformal = pd.read_csv(terolah / "conformal_results.csv")

print(f"backtest   : {len(backtest):>4} baris")
print(f"uncertainty: {len(uncertainty):>4} baris")
print(f"conformal  : {len(conformal):>4} baris")
"""
    ),
    markdown(
        """
## 1. Baseline naif sulit dikalahkan, sampai dilihat per kota

Pada model yang memprediksi level, persistence menang secara agregat. Model
machine learning justru lebih buruk, padahal ia punya 31 fitur termasuk lag dan
cuaca. Membaca sampai di sini akan menghasilkan kesimpulan yang salah.
"""
    ),
    code(
        """
h1 = backtest[backtest["horizon"] == 1]
h1.groupby("model")["mae"].mean().round(3).sort_values()
"""
    ),
    code(
        """
pilihan = ["persistence", "hgb_local", "hgb_local_delta"]
data = h1[h1["model"].isin(pilihan)]

fig = px.bar(
    data,
    x="city",
    y="mae",
    color="model",
    barmode="group",
    labels={"mae": "MAE (ug/m3)", "city": "kota", "model": "model"},
    title="Horizon 1 jam: MAE per kota",
)
fig.update_layout(height=420, margin=dict(t=60, b=140))
tampilkan(fig)
"""
    ),
    markdown(
        """
Grafik di atas memperlihatkan pola yang berulang sepanjang project ini: rata-rata
agregat menyembunyikan kota yang menentukan. Model level mengalahkan persistence
di enam dari tujuh kota, lalu kalah telak hanya di Palangka Raya, dan kekalahan
satu kota itu cukup untuk membalik urutan keseluruhan.
"""
    ),
    code(
        """
semua = h1.groupby("model")["mae"].mean()
tanpa = h1[h1["city"] != "palangka_raya"].groupby("model")["mae"].mean()

banding = pd.DataFrame({"semua kota": semua, "tanpa Palangka Raya": tanpa})
banding["selisih"] = (banding["tanpa Palangka Raya"] - banding["semua kota"]).round(3)
banding.round(3).sort_values("tanpa Palangka Raya")
"""
    ),
    markdown(
        """
## 2. Transformasi log gagal, dan sebabnya struktural

Dugaan pertama adalah ekor distribusi: Palangka Raya punya jam dengan PM2.5
ribuan, sehingga galat kuadratnya mendominasi. Perbaikannya tampak jelas, yaitu
melatih model pada `log1p` target. Ternyata hasilnya lebih buruk, bukan lebih
baik.
"""
    ),
    code(
        """
kolom = ["persistence", "hgb_local", "hgb_local_log", "hgb_global", "hgb_global_log"]
h1.pivot_table(index="city", columns="model", values="mae").round(2)[kolom]
"""
    ),
    markdown(
        """
Sebabnya bukan penalaan, melainkan batas yang melekat pada model pohon: ia tidak
dapat menghasilkan nilai di luar rentang yang pernah dilihatnya. Tabel berikut
menunjukkan bahwa paling sedikit satu fold uji berisi ratusan jam yang nilainya
melampaui maksimum data latih. Untuk jam-jam itu, model pohon secara struktural
tidak punya cara untuk benar, sedangkan persistence cukup membawa nilai terakhir.
"""
    ),
    code(
        """
from airquality.backtest import walk_forward_folds
from airquality.features import add_calendar, add_lags, build_supervised, feature_columns
from airquality.panel import load_panel

fitur = add_lags(add_calendar(load_panel()))
kolom_fitur = feature_columns(fitur)
supervised = (
    build_supervised(fitur, 1).dropna(subset=kolom_fitur).reset_index(drop=True)
)

kota = supervised[supervised["city"] == "palangka_raya"]
baris = []
for urutan, (awal, akhir) in enumerate(
    walk_forward_folds(supervised["origin_time"]), start=1
):
    latih = kota[kota["origin_time"] < awal]["y"]
    uji = kota[(kota["origin_time"] >= awal) & (kota["origin_time"] < akhir)]["y"]
    baris.append(
        {
            "fold": urutan,
            "maks latih": latih.max(),
            "maks uji": uji.max(),
            "jam uji di atas maks latih": int((uji > latih.max()).sum()),
        }
    )

pd.DataFrame(baris).round(1)
"""
    ),
    markdown(
        """
## 3. Memodelkan selisih memperbaiki semuanya

Kalau masalahnya adalah ketidakmampuan menghasilkan nilai di luar rentang, maka
solusinya bukan mengubah skala target, melainkan mengubah apa yang diprediksi.
Model dilatih pada `y[t+h] - y[t]`, lalu hasilnya ditambahkan kembali ke nilai
terakhir. Persistence menjadi dasar prediksi, dan model hanya belajar besarnya
koreksi.
"""
    ),
    code(
        """
ringkas = backtest.groupby(["horizon", "model"])["mae"].mean().reset_index()
pilihan = ["persistence", "hgb_local", "hgb_global_delta"]
data = ringkas[ringkas["model"].isin(pilihan)]

fig = px.line(
    data,
    x="horizon",
    y="mae",
    color="model",
    markers=True,
    labels={"mae": "MAE (ug/m3)", "horizon": "horizon (jam)", "model": "model"},
    title="MAE menurut horizon",
)
fig.update_xaxes(type="category")
fig.update_layout(height=400)
tampilkan(fig)
"""
    ),
    code(
        """
kolom = ["persistence", "hgb_local", "hgb_local_delta", "hgb_global_delta"]
tabel = h1.pivot_table(index="city", columns="model", values="mae").round(2)[kolom]
tabel["delta vs persistence"] = (tabel["hgb_global_delta"] - tabel["persistence"]).round(2)
tabel
"""
    ),
    markdown(
        """
Model delta mengalahkan persistence di ketujuh kota, termasuk Palangka Raya yang
sebelumnya gagal telak. Pada horizon 1 jam, MAE Palangka Raya turun dari 36,56
menjadi 15,45. Ini sekaligus mengonfirmasi bahwa kegagalan ekstrapolasi memang
akar masalahnya, bukan sekadar dugaan.

Pertanyaan penelitian juga terjawab di sini: satu model global mengalahkan tujuh
model per kota pada ketiga horizon, tetapi keunggulan itu baru muncul setelah
target dimodelkan sebagai selisih.
"""
    ),
    code(
        """
ringkas = backtest.groupby(["horizon", "model"])["mae"].mean().unstack()
ringkas[["persistence", "hgb_local", "hgb_global", "hgb_local_delta", "hgb_global_delta"]].round(3)
"""
    ),
    markdown(
        """
## 4. Interval prediksi dan kalibrasi conformal

Prakiraan titik saja tidak cukup untuk keputusan kesehatan. Interval dibentuk
dengan regresi kuantil 10% dan 90% pada target selisih, lalu dikalibrasi dengan
Conformalized Quantile Regression: margin dihitung dari jendela kalibrasi yang
tidak pernah dilihat model.

Cakupan yang perlu diperhatikan bukan hanya apakah mendekati 80%, melainkan juga
lebar intervalnya. Interval selebar nol sampai tak hingga akan selalu mencapai
100% sekaligus tidak berguna.
"""
    ),
    code(
        """
kolom = ["coverage_raw", "coverage_global", "coverage_city", "coverage_persistence"]
cakupan = conformal.groupby("horizon")[kolom].mean().round(3)
lebar = conformal.groupby("horizon")[["width_raw", "width_global", "width_persistence"]].mean().round(2)
cakupan.join(lebar)
"""
    ),
    code(
        """
leleh = conformal[conformal["horizon"] == 1].melt(
    id_vars=["city"],
    value_vars=["coverage_raw", "coverage_global", "coverage_persistence"],
    var_name="interval",
    value_name="cakupan",
)

fig = px.bar(
    leleh,
    x="city",
    y="cakupan",
    color="interval",
    barmode="group",
    labels={"cakupan": "cakupan sebenarnya", "city": "kota", "interval": "interval"},
    title="Horizon 1 jam: cakupan interval per kota (nominal 80%)",
)
fig.add_hline(y=0.8, line_dash="dash", annotation_text="nominal 80%")
fig.update_layout(height=420, margin=dict(t=60, b=140))
tampilkan(fig)
"""
    ),
    markdown(
        """
Kalibrasi menaikkan cakupan dari 0,729 ke 0,777 pada horizon 1 jam, dan dari
0,745 ke 0,797 pada 24 jam, dengan lebar interval bertambah sekitar 6 sampai 7%.

Kalibrasi per kota diuji juga, dan ternyata tidak lebih baik. Rata-ratanya hampir
sama, tetapi untuk Palangka Raya hasilnya 0,729, lebih buruk daripada kalibrasi
global yang mencapai 0,809. Jendela kalibrasi kota itu jatuh pada periode tenang
sementara jendela ujinya memuat musim kebakaran, sehingga marginnya terlalu
kecil. Asumsi pertukaran yang mendasari conformal memang tidak terpenuhi di sana.
Karena itu pilihan yang dipakai adalah kalibrasi global.
"""
    ),
    markdown(
        """
## 5. Klasifikasi jam berbahaya

Untuk keperluan peringatan, pertanyaannya berbeda: bukan berapa nilainya,
melainkan apakah ambang berbahaya akan terlampaui. Ambang yang dipakai 35 ug/m3,
mengikuti batas "tidak sehat bagi kelompok sensitif" pada indeks kualitas udara
Amerika.

PR-AUC dipakai sebagai ukuran utama, bukan akurasi, karena pada kejadian langka
model yang selalu menebak "aman" tetap akan tampak akurat.
"""
    ),
    code(
        """
kolom = ["clf_pr_auc", "clf_precision", "clf_recall", "clf_brier", "clf_base_rate"]
uncertainty.groupby("horizon")[kolom].mean().round(3)
"""
    ),
    code(
        """
data = uncertainty[uncertainty["horizon"] == 1]
leleh = data.melt(
    id_vars=["city"],
    value_vars=["clf_pr_auc", "clf_recall", "clf_base_rate"],
    var_name="metrik",
    value_name="nilai",
)

fig = px.bar(
    leleh,
    x="city",
    y="nilai",
    color="metrik",
    barmode="group",
    labels={"nilai": "nilai", "city": "kota", "metrik": "metrik"},
    title="Horizon 1 jam: PR-AUC, recall, dan base rate per kota",
)
fig.update_layout(height=420, margin=dict(t=60, b=140))
tampilkan(fig)
"""
    ),
    markdown(
        """
Base rate per kota berkisar dari 0,090 di Makassar sampai 0,859 di Jakarta.
Artinya ambang 35 ug/m3 hampir selalu terlampaui di Jakarta tetapi jarang di
Makassar, sehingga satu angka rata-rata tidak mewakili keduanya. Angka agregat
pada tabel sebelumnya harus dibaca dengan kesadaran itu.

Satu jebakan metodologis sempat masuk ke kode: pada fold uji tanpa satu pun
kejadian berbahaya, presisi dan recall sebenarnya tidak terdefinisi, tetapi
implementasi awal mengembalikan 0,0. Akibatnya recall Palangka Raya terukur 0,326
dan tampak seperti kegagalan serius, padahal pada musim kebakaran presisinya 0,983
dan recall-nya 0,977. Setelah diperbaiki menjadi NaN, angkanya sesuai kenyataan.
"""
    ),
    markdown(
        """
## Kesimpulan dan keterbatasan

**Yang terbukti.** Satu model global dengan target selisih mengalahkan persistence
di ketujuh kota dan pada ketiga horizon, dengan MAE turun 23,4% pada horizon 1 jam.
Interval kuantil yang dikalibrasi conformal mencapai cakupan 0,777 sampai 0,797
terhadap nominal 0,80. Klasifikasi jam berbahaya mencapai PR-AUC 0,981 pada
horizon 1 jam.

**Yang tidak terbukti.** Transformasi log tidak memperbaiki apa pun. Model level
tidak mengalahkan persistence. Kalibrasi per kota tidak lebih baik daripada
kalibrasi global.

**Keterbatasan yang perlu disebut.**

- Hanya tiga fold dan satu rentang waktu. Musim kebakaran 2026 hanya muncul di
  satu fold, sehingga angka untuk kondisi ekstrem bertumpu pada satu kejadian.
- Jaminan cakupan conformal bersandar pada asumsi pertukaran, dan data musiman
  yang bergeser tidak sepenuhnya memenuhinya. Karena itu cakupan 0,777 bukan
  jaminan, melainkan hasil pengukuran pada periode ini.
- Fitur cuaca memakai nilai pada waktu asal, bukan prakiraan. Prakiraan cuaca
  nyata dapat memperbaiki horizon panjang, tetapi juga menambah sumber galat.
- Ambang 35 ug/m3 adalah pilihan kebijakan, bukan kesimpulan statistik. Ambang
  lain akan mengubah trade-off presisi dan recall.
"""
    ),
]


def main() -> None:
    notebook = new_notebook(cells=CELLS)
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, NOTEBOOK)
    print(f"menulis {NOTEBOOK} dengan {len(CELLS)} sel")


if __name__ == "__main__":
    main()
