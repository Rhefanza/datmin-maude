"""Generator notebook proyek MAUDE MRI. Jalankan: python scripts/build_nb.py [01 02 ...]
Setelah build, eksekusi notebook dengan nbconvert agar keluarannya tersimpan.
PERINGATAN: build menimpa notebook (keluarannya hilang). Cadangkan dulu bila perlu.
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NBDIR = ROOT / "notebooks"

SETUP = """import sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from util import *
pd.set_option("display.max_colwidth", 200); pd.set_option("display.width", 200)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})"""


def nb(nama, sel):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for jenis, isi in sel:
        isi = isi.strip("\n")
        n.cells.append(nbf.v4.new_markdown_cell(isi) if jenis == "md" else nbf.v4.new_code_cell(isi))
    nbf.write(n, NBDIR / f"{nama}.ipynb")
    print("tulis", nama)


M, C = "md", "code"
NB = {}

# ---------------------------------------------------------------------------------------------
NB["01_data"] = [
(M, """# 01 · Data: laporan insiden MRI dari FDA MAUDE

**Sumber:** openFDA Device Adverse Event API (data MAUDE), kode produk `LNH` (Nuclear Magnetic Resonance Imaging System).
**Tujuan notebook:** mengunduh data (sekali, lalu disimpan), mengenali kolom X dan Y, dan melihat sebaran 4 kelas target.

| Kolom | Peran |
|---|---|
| `event_text` (*Description of Event or Problem*) | **X**: narasi kejadian |
| `event_type` | **Y**: Injury / Malfunction / Death / Other |
| `mfr_narrative`, `patient_outcome` | **tidak dipakai**: narasi tambahan pabrikan ditulis setelah investigasi dan `patient_outcome` hampir sama dengan label, jadi keduanya membocorkan jawaban |"""),
(C, SETUP),
(C, """# Unduh hanya bila file mentah belum ada (API publik tanpa key; 500 laporan per permintaan)
if not (RAW / "maude_mri_LNH.csv").exists():
    import subprocess; subprocess.run([sys.executable, str(ROOT / "src" / "unduh.py")], check=True)
df = pd.read_csv(RAW / "maude_mri_LNH.csv", keep_default_na=False, dtype={"mdr_report_key": str})
df["tahun"] = df.date_received.astype(str).str[:4].astype(int)
df["n_kata"] = df.event_text.str.split().str.len()
print(df.shape, "| tahun", df.tahun.min(), "-", df.tahun.max())
df[["mdr_report_key", "date_received", "event_type", "manufacturer", "event_text"]].head(3)"""),
(M, "## 1. Sebaran kelas target"),
(C, """dist = df.event_type.replace("", "(kosong)").value_counts()
display(dist.to_frame("jumlah").assign(persen=lambda d: (100 * d.jumlah / d.jumlah.sum()).round(1)))
ax = dist.plot.bar(color=["#4C72B0", "#DD8452", "#937860", "#C44E52", "#8C8C8C"], figsize=(7, 3.5), rot=0)
bar_labels(ax); ax.set_title("Sebaran event_type (n = %d)" % len(df)); ax.set_ylabel("jumlah laporan")
plt.tight_layout(); plt.savefig(FIG / "01_sebaran_kelas.png"); plt.show()"""),
(M, """Kelas sangat tidak seimbang: Death hanya 37 laporan (0,8%). Laporan berlabel kosong (89) dibuang karena tidak punya target."""),
(M, "## 2. Panjang narasi per kelas"),
(C, """display(df[df.event_type != ""].groupby("event_type").n_kata.describe().round(0))"""),
(M, """Median Malfunction 48 kata dengan kuartil 25%–75% = 48–53: sangat seragam. Ini tanda awal banyak laporan **template** (teks sama berulang)."""),
(M, "## 3. Kelas per periode: kelas *Other* adalah sisa pengodean lama"),
(C, """df["periode"] = pd.cut(df.tahun, [1991, 1999, 2005, 2010, 2015, 2020, 2026],
                       labels=["1992-99", "2000-05", "2006-10", "2011-15", "2016-20", "2021-26"])
ct = pd.crosstab(df.periode, df.event_type.replace("", "(kosong)"))[["Injury", "Malfunction", "Death", "Other", "(kosong)"]]
display(ct)
ax = ct[KELAS].plot.bar(figsize=(10, 4), rot=0, width=0.85)
bar_labels(ax, fontsize=7); ax.set_title("Jumlah laporan per periode dan kelas"); ax.set_ylabel("jumlah")
plt.tight_layout(); plt.savefig(FIG / "01_kelas_per_periode.png"); plt.show()"""),
(C, """sebelum = (df.event_type == "Other") & (df.tahun <= 2010)
print(f"Other s.d. 2010: {sebelum.sum()} dari {(df.event_type=='Other').sum()} ({100*sebelum.sum()/(df.event_type=='Other').sum():.0f}%)")
print("Lonjakan 2025:", (df.tahun == 2025).sum(), "laporan; Malfunction", ((df.tahun == 2025) & (df.event_type == "Malfunction")).sum())"""),
(M, """**Temuan:** label *Other* hampir hanya dipakai sampai 2010. Setelah itu praktis hilang. Jadi Other kemungkinan besar mencerminkan **cara pengodean pada masa itu**, bukan jenis kejadian yang jelas. Model bisa saja belajar ciri bahasa laporan lama (singkatan `PT`, `MFR`), bukan isi kejadian. Ini perlu diingat saat membaca skor kelas Other.

Lonjakan pada 2025 hampir seluruhnya Malfunction (template Philips, lihat notebook 02)."""),
(M, "## 4. Contoh narasi per kelas"),
(C, """for k in KELAS:
    print(f"===== {k}")
    for t in df[(df.event_type == k) & (df.n_kata >= 10)].event_text.sample(2, random_state=SEED):
        print("-", t[:350], "...\\n")"""),
]

# ---------------------------------------------------------------------------------------------
NB["02_pembersihan"] = [
(M, """# 02 · Pembersihan data dan pembagian fold

Langkah:
1. Ambil 4 kelas (Injury, Malfunction, Death, Other), buang narasi < 10 kata.
2. Buang **duplikat persis** (teks sama setelah huruf kecil dan hanya huruf).
3. Buang **duplikat mirip** dalam kelas yang sama (cosine TF-IDF ≥ 0,9; yang dipertahankan laporan paling awal).
4. Hapus **kata pembocor label** (nama label dan kalimat template pabrikan).
5. Bagi **5 fold StratifiedGroupKFold**: grup = kumpulan laporan yang saling mirip (≥ 0,9) **lintas kelas**, sehingga laporan kembar tidak pernah terpisah ke data latih dan data uji."""),
(C, SETUP + """
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from scipy.sparse.csgraph import connected_components"""),
(C, """df = pd.read_csv(RAW / "maude_mri_LNH.csv", keep_default_na=False, dtype={"mdr_report_key": str})
tahap = {}
d = df[df.event_type.isin(KELAS)].copy()
tahap["0. 4 kelas (label tidak kosong)"] = d.event_type.value_counts()
d["n_kata"] = d.event_text.str.split().str.len()
d = d[d.n_kata >= 10]
tahap["1. narasi >= 10 kata"] = d.event_type.value_counts()
d["norm"] = d.event_text.map(lambda t: bersihkan(t, hapus_bocor=False))
d = d.sort_values(["date_received", "mdr_report_key"]).drop_duplicates("norm").reset_index(drop=True)
tahap["2. buang duplikat persis"] = d.event_type.value_counts()
d.rename(columns={"event_type": "label"}).to_csv(PROC / "set_A_dedup_persis.csv", index=False)
print(len(d))"""),
(M, "### Duplikat mirip (cosine TF-IDF ≥ 0,9)"),
(C, """vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
X = vec.fit_transform(d.norm)
S = (X @ X.T).tocsr()
S.data[S.data < 0.9] = 0; S.eliminate_zeros()
# grup lintas kelas = komponen terhubung dari graf kemiripan >= 0,9
n_grup, grup = connected_components(S, directed=False)
d["grup"] = grup
# dedup dalam kelas: urut waktu, buang bila mirip >= 0,9 dengan laporan sekelas yang sudah disimpan
lab = d.event_type.values; simpan = np.ones(len(d), bool)
for i in range(len(d)):
    if not simpan[i]:
        continue
    row = S.getrow(i)
    for j in row.indices:
        if j > i and lab[j] == lab[i]:
            simpan[j] = False
ukuran = d.groupby("grup").size().sort_values(ascending=False)
print("grup terbesar:", ukuran.head(5).to_dict())
g0 = ukuran.index[0]
print("\\nContoh template grup terbesar (", d[d.grup == g0].event_type.value_counts().to_dict(), "):\\n", d[d.grup == g0].event_text.iloc[0][:500])"""),
(C, """d = d[simpan].reset_index(drop=True)
tahap["3. buang duplikat mirip"] = d.event_type.value_counts()
tab = pd.DataFrame(tahap).T[KELAS].fillna(0).astype(int); tab["Total"] = tab.sum(1)
display(tab); tab.to_csv(TAB / "02_tahap_pembersihan.csv")
ax = tab[KELAS].plot.bar(figsize=(10, 4), rot=0, width=0.85)
bar_labels(ax, fontsize=7); ax.set_title("Jumlah laporan per tahap pembersihan"); ax.set_xticklabels([s[:2] + s[3:28] for s in tab.index], fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "02_tahap_pembersihan.png"); plt.show()"""),
(C, """# grup yang berisi lebih dari satu kelas = teks hampir sama tetapi labelnya berbeda
campur = d.groupby("grup").event_type.nunique()
print("grup multi-kelas:", (campur > 1).sum(), "| laporan di dalamnya:", d.grup.isin(campur[campur > 1].index).sum())"""),
(M, "### Kata pembocor label"),
(C, """frasa = ["serious injury", "no injury", "no patient", "malfunction", "death", "died", "expired", "passed away", "burn"]
bocor = pd.DataFrame({k: [d[d.event_type == k].norm.str.contains(r"\\b" + f).mean() * 100 for f in frasa] for k in KELAS}, index=frasa).round(1)
display(bocor.rename_axis("% laporan berisi frasa"))"""),
(M, """`serious injury` muncul di sebagian besar laporan Malfunction karena kalimat template pabrikan (*"...could result in serious injury"*). Jadi kata ini menandai **gaya pelapor**, bukan kejadiannya. Yang dihapus: `injur*`, `serious*`, `harm*`, `malfunction*`, `death(s)` (nama label dan template).
Kata yang **menceritakan** kejadian (`died`, `expired`, `passed away`, `burn`) dipertahankan, karena itulah sinyal yang harus dipelajari model, termasuk untuk kelas Death."""),
(C, """d["text_clean"] = d.event_text.map(bersihkan)
d["text_tf"] = d.event_text.str.lower().map(lambda t: re.sub(r"\\s+", " ", POLA_BOCOR.sub(" ", t)).strip())
d = d.rename(columns={"event_type": "label"})
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
d["fold"] = -1
for f, (_, te) in enumerate(sgkf.split(d, d.label, d.grup)):
    d.loc[te, "fold"] = f
display(pd.crosstab(d.fold, d.label)[KELAS])"""),
(C, """kolom = ["mdr_report_key", "date_received", "manufacturer", "label", "grup", "fold", "event_text", "norm", "text_clean", "text_tf"]
d[kolom].to_csv(PROC / "data_eksperimen.csv", index=False)
d[["label", "event_text"]].rename(columns={"event_text": "text"}).to_csv(PROC / "set_4kelas_bersih.csv", index=False)
print("tersimpan:", len(d), "laporan")"""),
]

# ---------------------------------------------------------------------------------------------
NB["03_klasik"] = [
(M, """# 03 · Metode klasik: TF-IDF + machine learning

Skema evaluasi: **5-fold StratifiedGroupKFold** (fold dari notebook 02). Setiap laporan diprediksi tepat satu kali oleh model yang tidak melihatnya saat latih (*out-of-fold*). Metrik utama **macro-F1** (rata-rata F1 keempat kelas, sehingga Death yang kecil berbobot sama), disajikan sebagai rata-rata ± simpangan baku antarfold.
Semua model yang mendukungnya memakai `class_weight="balanced"`."""),
(C, SETUP + """
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
d = pd.read_csv(PROC / "data_eksperimen.csv", dtype={"mdr_report_key": str})
print(len(d)); d.label.value_counts()"""),
(C, """def kata(): return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, stop_words="english")
def karakter(): return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=200000)
MODEL = {
    "TF-IDF kata + Naive Bayes": lambda: make_pipeline(kata(), ComplementNB(alpha=0.3)),
    "TF-IDF kata + SVM linear": lambda: make_pipeline(kata(), LinearSVC(C=0.5, class_weight="balanced", random_state=SEED)),
    "TF-IDF kata + Logistic Regression": lambda: make_pipeline(kata(), LogisticRegression(C=10, class_weight="balanced", max_iter=3000)),
    "TF-IDF kata + Random Forest": lambda: make_pipeline(kata(), RandomForestClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=-1, random_state=SEED)),
    "TF-IDF karakter + SVM linear": lambda: make_pipeline(karakter(), LinearSVC(C=0.5, class_weight="balanced", random_state=SEED)),
}
def oof(buat, teks, y, folds):
    pred = np.empty(len(y), dtype=object)
    for f in sorted(np.unique(folds)):
        tr, te = folds != f, folds == f
        m = buat().fit(teks[tr], y[tr]); pred[te] = m.predict(teks[te])
    return pred"""),
(M, "## 1. Perbandingan 5 metode klasik (data bersih, skenario C)"),
(C, """hasil = []
for nama, buat in MODEL.items():
    t0 = time.time(); p = oof(buat, d.text_clean.values, d.label.values, d.fold.values); dt = time.time() - t0
    pr = simpan_pred(nama, d, p); hasil.append(ringkas(nama, "Klasik", pr, dt))
    print(f"{nama:38s} macro-F1 {hasil[-1]['macro_f1_mean']:.3f} ± {hasil[-1]['macro_f1_std']:.3f}  ({dt:.1f} dtk)")
res = pd.DataFrame(hasil); res.to_csv(TAB / "03_klasik.csv", index=False)
display(res.round(3))"""),
(M, """## 2. Pengaruh pembersihan data (Naive Bayes, SVM, LR)

| Skenario | Data | Pembagian fold |
|---|---|---|
| A | hanya duplikat persis dibuang | StratifiedKFold biasa (laporan template bisa ada di data latih dan data uji) |
| B | + duplikat mirip dibuang | StratifiedGroupKFold per grup kemiripan |
| C | B + kata pembocor dihapus | StratifiedGroupKFold per grup kemiripan |"""),
(C, """A = pd.read_csv(PROC / "set_A_dedup_persis.csv")
fA = np.empty(len(A), int)
for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(A, A.label)): fA[te] = f
skenario = {"A: buang duplikat persis": (A.norm.values, A.label.values, fA),
            "B: + buang duplikat mirip": (d.norm.values, d.label.values, d.fold.values),
            "C: B + kata pembocor dihapus": (d.text_clean.values, d.label.values, d.fold.values)}
baris = []
for nm in ["TF-IDF kata + Naive Bayes", "TF-IDF kata + SVM linear", "TF-IDF kata + Logistic Regression"]:
    for sk, (X, y, fo) in skenario.items():
        p = oof(MODEL[nm], X, y, fo)
        pf = skor_per_fold(pd.DataFrame({"y_true": y, "y_pred": p, "fold": fo}))
        baris.append({"model": nm.replace("TF-IDF kata + ", ""), "skenario": sk, "macro_f1": pf.macro_f1.mean(), "f1_Death": pf.f1_Death.mean(), "f1_Other": pf.f1_Other.mean()})
sk = pd.DataFrame(baris); sk.to_csv(TAB / "03_skenario_pembersihan.csv", index=False)
piv = sk.pivot(index="model", columns="skenario", values="macro_f1"); display(piv.round(3))
ax = piv.plot.bar(figsize=(9, 4), rot=0, width=0.8); bar_labels(ax, "{:.3f}", fontsize=7)
ax.set_ylabel("macro-F1 (5-fold)"); ax.set_ylim(0, 1); ax.set_title("Pengaruh pembersihan data"); ax.legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig(FIG / "03_skenario_pembersihan.png"); plt.show()"""),
(M, """Bila skor A > B, artinya skor sebelum duplikat mirip dibuang **terlalu optimistis**: model sekadar mengenali template yang sudah dilihatnya saat latih. Angka yang dilaporkan di notebook 05 adalah **skenario C**."""),
(M, "## 3. Kata paling membedakan tiap kelas (Logistic Regression, dilatih pada seluruh data)"),
(C, """lr = MODEL["TF-IDF kata + Logistic Regression"]().fit(d.text_clean, d.label)
vec, clf = lr.steps[0][1], lr.steps[-1][1]; fitur = np.array(vec.get_feature_names_out())
top = {k: fitur[np.argsort(clf.coef_[list(clf.classes_).index(k)])[::-1][:15]] for k in KELAS}
topdf = pd.DataFrame(top); topdf.to_csv(TAB / "03_kata_pembeda.csv", index=False); display(topdf)
fig, axs = plt.subplots(1, 4, figsize=(15, 4.5))
for ax, k in zip(axs, KELAS):
    i = list(clf.classes_).index(k); idx = np.argsort(clf.coef_[i])[::-1][:10][::-1]
    bars = ax.barh(fitur[idx], clf.coef_[i][idx], color="#4C72B0"); ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
    ax.set_title(k); ax.tick_params(labelsize=8)
plt.suptitle("10 kata/bigram dengan koefisien LR tertinggi per kelas"); plt.tight_layout(); plt.savefig(FIG / "03_kata_pembeda.png"); plt.show()"""),
]

# ---------------------------------------------------------------------------------------------
NB["04_pretrained"] = [
(M, """# 04 · Model pretrained: embedding beku, zero-shot, dan fine-tuning (dijalankan di Kaggle GPU)

Bagian berat (menjalankan model transformer) dikerjakan di **kernel Kaggle GPU privat** `kaggle/maude_gpu.py`, dengan fold yang sama seperti notebook 03. Model tidak diunduh ke laptop.
Cara menjalankan: `python kaggle/run_kaggle.py --username mdevian`. Keluarannya diunduh ke `outputs/cache/`, lalu dibaca notebook ini.

| Kategori | Model | Yang dikerjakan di Kaggle | Yang dikerjakan di notebook ini |
|---|---|---|---|
| Embedding beku + LR | MiniLM (umum), PubMedBERT (biomedis), BioClinicalBERT (klinis) | vektor mean pooling, maks 256 token | Logistic Regression `class_weight="balanced"`, 5 fold |
| Zero-shot | BART-MNLI | skor 4 kelas, tanpa data latih | ambil skor tertinggi |
| Fine-tuning | DistilBERT, 3 epoch, lr 3e-5, batch 16, cross-entropy berbobot | probabilitas out-of-fold tiap fold | gabung & nilai |

Teks masukan `text_tf`: huruf kecil, kata pembocor dihapus (sama dengan notebook 03)."""),
(C, SETUP + """
import json
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
d = pd.read_csv(PROC / "data_eksperimen.csv", dtype={"mdr_report_key": str})
info = json.load(open(CACHE / "run_info.json"))
print("Kaggle:", info["device"], info["gpu"])
print(f"median {info['token_median']:.0f} token; laporan <= 256 token: {info['token_le_256_persen']:.1f}%")
pd.Series(info["detik"]).round(0).rename("detik (GPU)").to_frame()"""),
(M, "## Kode kernel Kaggle (`kaggle/maude_gpu.py`)"),
(C, """print(open(ROOT / "kaggle" / "maude_gpu.py", encoding="utf-8").read())"""),
(M, "## 1. Embedding beku + Logistic Regression"),
(C, """EMB = {"MiniLM + LR": "sentence-transformers/all-MiniLM-L6-v2",
       "PubMedBERT + LR": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
       "BioClinicalBERT + LR": "emilyalsentzer/Bio_ClinicalBERT"}
hasil = []
for nama, hf in EMB.items():
    X = np.load(CACHE / f"emb_{hf.split('/')[-1]}.npy"); y = d.label.values
    pred = np.empty(len(y), dtype=object); proba = np.zeros((len(y), 4)); t0 = time.time()
    for f in range(5):
        tr, te = d.fold.values != f, d.fold.values == f
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000)).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te]); proba[te] = m.predict_proba(X[te])[:, [list(m.classes_).index(k) for k in KELAS]]
    pr = simpan_pred(nama, d, pred, proba); hasil.append(ringkas(nama, "Embedding", pr, info["detik"][hf] + time.time() - t0))
    print(f"{nama:22s} dim {X.shape[1]}  macro-F1 {hasil[-1]['macro_f1_mean']:.3f} ± {hasil[-1]['macro_f1_std']:.3f}")"""),
(M, """## 2. Zero-shot BART-MNLI

Setiap narasi dipasangkan dengan hipotesis *"This report describes {deskripsi}."* Deskripsi: Injury = *a patient or person who was hurt, burned or injured*; Malfunction = *a device problem or failure where nobody was hurt*; Death = *a patient who died*; Other = *some other unclear event*. Kelas Other memang tidak punya arti yang jelas, jadi deskripsinya pun kabur."""),
(C, """zsc = pd.read_csv(CACHE / "zeroshot_bart_mnli.csv")[KELAS]
pr = simpan_pred("BART-MNLI zero-shot", d, zsc.idxmax(1).values, zsc.values)
hasil.append(ringkas("BART-MNLI zero-shot", "Zero-shot", pr, info["detik"]["facebook/bart-large-mnli"] if "facebook/bart-large-mnli" in info["detik"] else info["detik"]["bart-large-mnli"]))
print(f"macro-F1 {hasil[-1]['macro_f1_mean']:.3f}")"""),
(M, "## 3. Fine-tuning DistilBERT"),
(C, """proba = np.zeros((len(d), 4)); detik = 0
for f in range(5):
    c = pd.read_csv(CACHE / f"ft_distilbert_fold{f}.csv"); proba[c.i.values] = c[KELAS].values; detik += c.detik.iloc[0]
assert (proba.sum(1) > 0).all(), "ada laporan tanpa prediksi"
pr = simpan_pred("DistilBERT fine-tuning", d, np.array(KELAS)[proba.argmax(1)], proba)
hasil.append(ringkas("DistilBERT fine-tuning", "Fine-tuning", pr, detik))
res = pd.DataFrame(hasil); res.to_csv(TAB / "04_pretrained.csv", index=False)
display(res.round(3))"""),
]

NB["05_analisis"] = [
(M, """# 05 · Analisis: perbandingan metode, uji McNemar, kesalahan, dan kandidat salah label

Semua angka dihitung dari prediksi *out-of-fold* (`outputs/predictions/`): setiap laporan diprediksi oleh model yang tidak melihatnya saat latih."""),
(C, SETUP + """
from sklearn.metrics import confusion_matrix
import json
from statsmodels.stats.contingency_tables import mcnemar
d = pd.read_csv(PROC / "data_eksperimen.csv", dtype={"mdr_report_key": str})
res = pd.concat([pd.read_csv(TAB / f) for f in ["03_klasik.csv", "04_pretrained.csv"] if (TAB / f).exists()])
res = res.sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)
res.to_csv(TAB / "perbandingan_metode.csv", index=False)
kol = ["metode", "jenis", "macro_f1_mean", "macro_f1_std", "akurasi", "f1_Injury", "f1_Malfunction", "f1_Death", "f1_Other", "recall_Death", "detik"]
display(res[kol].round(3))"""),
(M, "## 1. Perbandingan metode"),
(C, """r = res.iloc[::-1]
warna = r.jenis.map({"Klasik": "#4C72B0", "Embedding": "#55A868", "Fine-tuning": "#C44E52", "Zero-shot": "#8172B2"})
fig, ax = plt.subplots(figsize=(9, 5))
b = ax.barh(r.metode, r.macro_f1_mean, xerr=r.macro_f1_std, color=warna, capsize=3)
ax.bar_label(b, labels=[f"{v:.3f}" for v in r.macro_f1_mean], padding=14, fontsize=8)
ax.set_xlim(0, 1); ax.set_xlabel("macro-F1 (rata-rata 5 fold ± simpangan baku)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=j) for j, c in [("Klasik", "#4C72B0"), ("Embedding", "#55A868"), ("Fine-tuning", "#C44E52"), ("Zero-shot", "#8172B2")]], fontsize=8, loc="lower right")
ax.set_title("Perbandingan metode, 4 kelas (n = %d)" % len(d)); plt.tight_layout(); plt.savefig(FIG / "05_perbandingan_metode.png"); plt.show()"""),
(C, """f1k = res.set_index("metode")[[f"f1_{k}" for k in KELAS]]; f1k.columns = KELAS
ax = f1k.plot.bar(figsize=(12, 4.5), rot=20, width=0.85); bar_labels(ax, "{:.2f}", fontsize=6)
ax.set_ylim(0, 1.05); ax.set_ylabel("F1 per kelas"); ax.set_title("F1 per kelas untuk setiap metode", pad=28); plt.xticks(ha="right", fontsize=8)
ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "05_f1_per_kelas.png"); plt.show()"""),
(M, """## 2. Uji McNemar: apakah selisih metode terbaik dengan metode lain bermakna?

Untuk setiap pasangan metode dihitung berapa laporan yang benar di satu metode tetapi salah di metode lain. Uji McNemar (dengan koreksi kontinuitas) menguji apakah dua jumlah itu berbeda secara bermakna. Batas α = 0,05, disesuaikan Holm karena ada banyak pasangan."""),
(C, """from statsmodels.stats.multitest import multipletests
P = {m: pd.read_csv(PRED / f"{m}.csv", dtype={"mdr_report_key": str}).set_index("mdr_report_key").loc[d.mdr_report_key] for m in res.metode}
best = res.metode.iloc[0]; benar_b = (P[best].y_true == P[best].y_pred).values
rows = []
for m in res.metode[1:]:
    benar_m = (P[m].y_true == P[m].y_pred).values
    t = [[np.sum(benar_b & benar_m), np.sum(benar_b & ~benar_m)], [np.sum(~benar_b & benar_m), np.sum(~benar_b & ~benar_m)]]
    rows.append({"pembanding": m, "terbaik benar, lain salah": t[0][1], "terbaik salah, lain benar": t[1][0], "p": mcnemar(t, exact=False, correction=True).pvalue})
mc = pd.DataFrame(rows); mc["p_holm"] = multipletests(mc.p, method="holm")[1]; mc["bermakna"] = mc.p_holm < 0.05
print("Metode terbaik:", best); display(mc.round(4)); mc.to_csv(TAB / "05_mcnemar.csv", index=False)"""),
(M, "## 3. Confusion matrix metode terbaik"),
(C, """def gambar_cm(m, ax):
    cm = confusion_matrix(P[m].y_true, P[m].y_pred, labels=KELAS)
    ax.imshow(cm, cmap="Blues")
    for i in range(4):
        for j in range(4): ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(4), KELAS); ax.set_yticks(range(4), KELAS); ax.set_xlabel("prediksi"); ax.set_ylabel("label pelapor"); ax.set_title(m, fontsize=9)
    return pd.DataFrame(cm, index=KELAS, columns=KELAS)
lr_nama = "TF-IDF kata + Logistic Regression"
fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
cm_best = gambar_cm(best, axs[0]); cm_lr = gambar_cm(lr_nama, axs[1])
plt.tight_layout(); plt.savefig(FIG / "05_confusion_matrix.png"); plt.show()
cm_best.to_csv(TAB / "05_confusion_terbaik.csv")"""),
(M, "## 4. Kelas Death: laporan kematian mana yang tertangkap?"),
(C, """mati = d[d.label == "Death"][["mdr_report_key", "date_received", "event_text"]].copy()
for m in res.metode: mati[m] = P[m].loc[mati.mdr_report_key].y_pred.values
mati["tertangkap (dari %d metode)" % len(res)] = (mati[list(res.metode)] == "Death").sum(1)
kata_mati = r"\\b(died|expired|passed away|deceased|fatal|cardiac arrest|resuscitat\\w*)\\b"
mati["menyebut kematian"] = mati.event_text.str.lower().str.contains(kata_mati)
print(pd.crosstab(mati["menyebut kematian"], mati["tertangkap (dari %d metode)" % len(res)] > 0, colnames=["tertangkap >= 1 metode"]))
display(mati.sort_values("tertangkap (dari %d metode)" % len(res))[["date_received", "menyebut kematian", "tertangkap (dari %d metode)" % len(res), "event_text"]].head(10))"""),
(M, """Sebagian laporan Death **tidak menyebut kematian sama sekali** di narasinya (misalnya hanya menceritakan investigasi pabrikan). Laporan seperti ini memang tidak bisa ditangkap dari teks, sehingga recall Death punya batas atas alami."""),
(M, "## 5. Kelas Other tertukar ke mana?"),
(C, """oth = P[best][P[best].y_true == "Other"].y_pred.value_counts()
ax = oth.plot.bar(rot=0, figsize=(6, 3.5), color="#8C8C8C"); bar_labels(ax); ax.set_title(f"Prediksi untuk laporan berlabel Other ({best})", fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "05_other_tertukar.png"); plt.show()"""),
(M, """## 6. Kandidat salah label: narasi bercerita cedera atau kematian, tetapi label pelapor Malfunction/Other

Kriteria (sengaja ketat, agar daftar ini layak diaudit manual):
1. label pelapor **Malfunction** atau **Other**;
2. **dua model berbeda sepakat** (Logistic Regression TF-IDF dan model probabilistik terbaik) bahwa peluang Injury + Death ≥ 0,8, dihitung *out-of-fold*;
3. narasi memuat kata kejadian fisik pada orang (burn, blister, hospital, emergency, died, ...).

Daftar ini **kandidat** untuk ditelaah manusia, bukan putusan bahwa label pasti salah."""),
(C, """from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
plr = np.zeros((len(d), 4))
for f in range(5):
    tr, te = d.fold.values != f, d.fold.values == f
    m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, stop_words="english"),
                      LogisticRegression(C=10, class_weight="balanced", max_iter=3000)).fit(d.text_clean[tr], d.label[tr])
    plr[te] = m.predict_proba(d.text_clean[te])[:, [list(m.classes_).index(k) for k in KELAS]]
prob_m = [m for m in res.metode if "p_Injury" in P[m].columns and m != lr_nama]
m2 = prob_m[0] if prob_m else None   # metode berprobabilitas dengan skor tertinggi
p2 = P[m2][[f"p_{k}" for k in KELAS]].values
bahaya_lr = plr[:, 0] + plr[:, 2]; bahaya_2 = p2[:, 0] + p2[:, 2]
kata_fisik = r"\\b(burn\\w*|blister\\w*|hospital\\w*|emergency|er|ed|pain\\w*|red\\w*|wound|died|expired|passed away|hurt|struck|fractur\\w*|bleed\\w*|lacerat\\w*)\\b"
kand = d.assign(p_bahaya_lr=bahaya_lr, p_bahaya_2=bahaya_2)
kand = kand[kand.label.isin(["Malfunction", "Other"]) & (kand.p_bahaya_lr >= 0.8) & (kand.p_bahaya_2 >= 0.8) & kand.event_text.str.lower().str.contains(kata_fisik)]
kand = kand.sort_values("p_bahaya_lr", ascending=False)
print(f"Model kedua: {m2}"); print("Kandidat:", len(kand), kand.label.value_counts().to_dict())
kand[["mdr_report_key", "date_received", "manufacturer", "label", "p_bahaya_lr", "p_bahaya_2", "event_text"]].to_csv(TAB / "kandidat_salah_label.csv", index=False)
display(kand[["date_received", "label", "p_bahaya_lr", "p_bahaya_2", "event_text"]].head(12).round(2))"""),
(C, """# semua kesalahan metode terbaik, untuk ditelaah
salah = P[best][P[best].y_true != P[best].y_pred].join(d.set_index("mdr_report_key")[["date_received", "event_text"]])
salah.reset_index().to_csv(TAB / "salah_prediksi.csv", index=False)
print("salah prediksi:", len(salah)); display(pd.crosstab(salah.y_true, salah.y_pred))"""),
(M, """## 7. Ringkasan temuan

1. **Tiga metode klasik teratas setara**: TF-IDF karakter + SVM (0,669), TF-IDF kata + LR (0,667), dan TF-IDF kata + SVM (0,655). Uji McNemar tidak menemukan perbedaan bermakna di antara ketiganya. Model sederhana dan cepat (< 10 detik) sudah sebaik model terbaik.
2. **Fine-tuning DistilBERT tidak lebih unggul** pada 4 kelas (0,609 ± 0,093). Simpangan bakunya paling besar karena kelas Death (±7 laporan per fold) terlalu sedikit untuk dipelajari model besar (recall Death 0,14).
3. **Embedding domain medis lebih baik daripada model umum** (PubMedBERT 0,652 vs MiniLM 0,633; BioClinicalBERT 0,632). Semuanya masih di bawah TF-IDF, dan selisihnya bermakna menurut McNemar.
4. **Zero-shot paling buruk secara keseluruhan (0,478), tetapi paling jeli menangkap kematian** (recall Death 0,75; F1 Death 0,83). Penyebabnya, kata seperti *died/expired* sangat jelas cocok dengan deskripsi "a patient who died", sedangkan kelas Malfunction dan Other tidak punya deskripsi yang tegas.
5. **Kelas Other paling sulit** (F1 ≈ 0,4–0,5). Sebagian besar kesalahannya tertebak Injury. Ini sejalan dengan temuan notebook 01: label Other hampir hanya dipakai sampai 2010 dan isinya mirip laporan cedera.
6. **Batas atas Death**: 6 dari 36 laporan Death tidak pernah tertangkap metode mana pun, dan 4 di antaranya tidak menyebut kematian sama sekali di narasinya.
7. **Ada 25 kandidat salah label** (16 Other, 9 Malfunction) yang narasinya jelas menceritakan luka bakar, lepuh, nyeri, atau cedera pada orang, dan disepakati dua model berbeda. Daftarnya ada di `outputs/tables/kandidat_salah_label.csv` untuk ditelaah manual.

**Catatan uji McNemar.** Uji ini membandingkan **jumlah prediksi benar** (akurasi), yang didominasi kelas Injury. Karena itu, metode dengan macro-F1 jauh lebih rendah (Naive Bayes, Random Forest) bisa tampak "tidak berbeda bermakna": keduanya sama baiknya di Injury, tetapi gagal di Death dan Other. Macro-F1 per fold (rata-rata ± simpangan baku) tetap menjadi dasar peringkat."""),
]

# ---------------------------------------------------------------------------------------------
NB["06_split_augmentasi"] = [
(M, """# 06 · Pembagian train/val/test dan augmentasi data train

Skema kedua (pelengkap 5-fold di notebook 03–05): satu pembagian **train 70% / val 15% / test 15%**.
- Pembagian **per grup kemiripan** (StratifiedGroupKFold 20 lipatan: 14 train, 3 val, 3 test), jadi laporan kembar tidak menyeberang split.
- **Augmentasi hanya pada data train**, setelah split, supaya tidak ada salinan augmentasi yang bocor ke val/test.
- Yang diaugmentasi hanya kelas kecil: **Death** dan **Other**.
- Cara: **back-translation** (Inggris → Jerman → Inggris, dan Inggris → Prancis → Inggris) dengan model MarianMT `Helsinki-NLP/opus-mt-*`, dijalankan di Kaggle GPU (`kaggle/maude_aug_gpu.py`). Kalimat diterjemahkan satu per satu lalu disambung lagi.
- Kata pembocor label dihapus **setelah** augmentasi, karena terjemahan bisa memunculkan lagi kata seperti *injury*."""),
(C, SETUP + """
sys.path.insert(0, str(ROOT / "src"))
import json
from tvt import buat_split, KELAS_AUG
from sklearn.feature_extraction.text import TfidfVectorizer
d = pd.read_csv(PROC / "data_eksperimen.csv", dtype={"mdr_report_key": str})
d["split"] = buat_split(d)
tersimpan = pd.read_csv(PROC / "split_tvt.csv", dtype={"mdr_report_key": str}).set_index("mdr_report_key").split
assert (d.set_index("mdr_report_key").split == tersimpan.loc[d.mdr_report_key]).all(), "split berbeda dengan file"
print("grup yang menyeberang split:", (d.groupby("grup").split.nunique() > 1).sum())
ct = pd.crosstab(d.split, d.label).loc[["train", "val", "test"], KELAS]; ct["Total"] = ct.sum(1); display(ct)
ax = ct[KELAS].plot.bar(figsize=(8, 3.8), rot=0, width=0.85); bar_labels(ax, fontsize=8)
ax.set_title("Jumlah laporan per split dan kelas"); ax.set_ylabel("jumlah")
plt.tight_layout(); plt.savefig(FIG / "06_split.png"); plt.show()"""),
(M, """Val dan test masing-masing hanya berisi **6 laporan Death**. Satu tebakan benar/salah menggeser F1 Death sekitar 15 poin, jadi angka Death di skema ini harus dibaca dengan hati-hati (keterbatasan, bukan kesalahan)."""),
(M, "## Hasil back-translation"),
(C, """aug = pd.read_csv(ROOT / "outputs" / "cache_aug" / "aug_backtranslation.csv", dtype={"mdr_report_key": str})
info = json.load(open(ROOT / "outputs" / "cache_aug" / "run_info_aug.json")) if (ROOT / "outputs" / "cache_aug" / "run_info_aug.json").exists() else {}
print("GPU:", info.get("gpu"), "| waktu back-translation (detik):", {k: round(v) for k, v in info.get("detik", {}).items() if k.startswith("back")})
display(pd.crosstab(aug.label, aug.bahasa))"""),
(C, """# komposisi data train per skenario
tr = d[d.split == "train"].label.value_counts()
komp = pd.DataFrame({"tanpa_aug": tr,
                     "aug_de": tr.add(aug[aug.bahasa == "de"].label.value_counts(), fill_value=0),
                     "aug_de_fr": tr.add(aug.label.value_counts(), fill_value=0)}).loc[KELAS].astype(int)
display(komp)
ax = komp.T.plot.bar(figsize=(8, 3.8), rot=0, width=0.85); bar_labels(ax, fontsize=8)
ax.set_title("Komposisi data train per skenario augmentasi"); ax.set_ylabel("jumlah")
plt.tight_layout(); plt.savefig(FIG / "06_komposisi_train.png"); plt.show()"""),
(M, "### Contoh: teks asli vs hasil back-translation"),
(C, """asli = d.set_index("mdr_report_key").event_text
for k in aug[aug.label == "Death"].mdr_report_key.unique()[:2].tolist() + aug[aug.label == "Other"].mdr_report_key.unique()[:1].tolist():
    print("=" * 100); print("ASLI :", asli[k][:400])
    for b in ["de", "fr"]:
        print(f"[{b}] :", aug[(aug.mdr_report_key == k) & (aug.bahasa == b)].text_aug.iloc[0][:400])"""),
(M, "### Seberapa berbeda hasil augmentasi dari teks aslinya?"),
(C, """vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit(pd.concat([asli.loc[aug.mdr_report_key].str.lower(), aug.text_aug.str.lower()]))
A = vec.transform(asli.loc[aug.mdr_report_key].str.lower()); B = vec.transform(aug.text_aug.str.lower())
aug["cos_asli"] = np.asarray(A.multiply(B).sum(1)).ravel()
display(aug.groupby("bahasa").cos_asli.describe().round(3))
bocor_lagi = aug.text_aug.str.lower().str.contains(POLA_BOCOR)
print(f"teks augmentasi yang memuat lagi kata pembocor (sebelum dihapus): {bocor_lagi.sum()} dari {len(aug)}")"""),
(M, """Cosine yang tinggi tetapi < 1 berarti isi kejadiannya tetap sama, hanya susunan kata yang berubah. Itulah tujuan back-translation: menambah variasi kalimat tanpa mengubah label."""),
]

NB["07_eksperimen_tvt"] = [
(M, """# 07 · Eksperimen train/val/test: tanpa vs dengan augmentasi

| Skenario | Data train |
|---|---|
| `tanpa_aug` | train asli |
| `aug_de` | train + back-translation Jerman (Death & Other) |
| `aug_de_fr` | train + back-translation Jerman dan Prancis |

Aturan main:
- **Val** dipakai untuk memilih hiperparameter tiap model (dan epoch terbaik DistilBERT). Val juga dipakai memilih skenario terbaik tiap metode.
- **Test** hanya dipakai sekali di akhir untuk melaporkan skor.
- Metode sama dengan notebook 03–04. Zero-shot tidak dilatih, jadi skornya sama di semua skenario (hanya pembanding)."""),
(C, SETUP + """
sys.path.insert(0, str(ROOT / "src"))
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import json
from statsmodels.stats.contingency_tables import mcnemar
CA = ROOT / "outputs" / "cache_aug"; PT = ROOT / "outputs" / "predictions_tvt"; PT.mkdir(exist_ok=True)
d = pd.read_csv(PROC / "data_eksperimen.csv", dtype={"mdr_report_key": str})
d = d.merge(pd.read_csv(PROC / "split_tvt.csv", dtype={"mdr_report_key": str}), on="mdr_report_key", validate="1:1")
aug = pd.read_csv(CA / "aug_backtranslation.csv", dtype={"mdr_report_key": str})
aug["text_clean"] = aug.text_aug.map(bersihkan)
SKEN = {"tanpa_aug": [], "aug_de": ["de"], "aug_de_fr": ["de", "fr"]}
tr, va, te = (d[d.split == s] for s in ["train", "val", "test"])
print(len(tr), len(va), len(te), "| augmentasi:", len(aug))"""),
(C, """def data_train(sken, kolom_asli="text_clean", kolom_aug="text_clean"):
    a = aug[aug.bahasa.isin(SKEN[sken])]
    return pd.concat([tr[kolom_asli], a[kolom_aug]]).values, np.concatenate([tr.label.values, a.label.values])

def simpan(metode, sken, pv, pt):
    out = pd.concat([pd.DataFrame({"mdr_report_key": va.mdr_report_key, "split": "val", "y_true": va.label, "y_pred": pv}),
                     pd.DataFrame({"mdr_report_key": te.mdr_report_key, "split": "test", "y_true": te.label, "y_pred": pt})])
    out.to_csv(PT / f"{metode}__{sken}.csv", index=False)

hasil = []
def catat(metode, jenis, sken, param, pv, pt):
    sv, st = skor(va.label, pv), skor(te.label, pt)
    hasil.append({"metode": metode, "jenis": jenis, "skenario": sken, "param": param, "val_macro_f1": sv["macro_f1"],
                  **{f"test_{k}": v for k, v in st.items()}})
    simpan(metode, sken, pv, pt)"""),
(M, "## 1. Metode klasik (hiperparameter dipilih dengan val)"),
(C, """def kata(): return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, stop_words="english")
def karakter(): return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=200000)
GRID = {
    "TF-IDF kata + Naive Bayes": [(a, lambda a=a: make_pipeline(kata(), ComplementNB(alpha=a))) for a in [0.1, 0.3, 1.0]],
    "TF-IDF kata + SVM linear": [(c, lambda c=c: make_pipeline(kata(), LinearSVC(C=c, class_weight="balanced", random_state=SEED))) for c in [0.1, 0.5, 2]],
    "TF-IDF kata + Logistic Regression": [(c, lambda c=c: make_pipeline(kata(), LogisticRegression(C=c, class_weight="balanced", max_iter=3000))) for c in [1, 10, 50]],
    "TF-IDF kata + Random Forest": [(l, lambda l=l: make_pipeline(kata(), RandomForestClassifier(500, class_weight="balanced_subsample", min_samples_leaf=l, n_jobs=-1, random_state=SEED))) for l in [1, 2]],
    "TF-IDF karakter + SVM linear": [(c, lambda c=c: make_pipeline(karakter(), LinearSVC(C=c, class_weight="balanced", random_state=SEED))) for c in [0.1, 0.5, 2]],
}
for metode, grid in GRID.items():
    for sken in SKEN:
        X, y = data_train(sken)
        terbaik = None
        for p, buat in grid:
            m = buat().fit(X, y); pv = m.predict(va.text_clean)
            f = skor(va.label, pv)["macro_f1"]
            if terbaik is None or f > terbaik[0]: terbaik = (f, p, m, pv)
        f, p, m, pv = terbaik
        catat(metode, "Klasik", sken, p, pv, m.predict(te.text_clean))
    print(metode, "selesai")"""),
(M, "## 2. Embedding beku + Logistic Regression"),
(C, """EMB = {"MiniLM + LR": "all-MiniLM-L6-v2", "PubMedBERT + LR": "BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
       "BioClinicalBERT + LR": "Bio_ClinicalBERT"}
pos = {k: i for i, k in enumerate(pd.read_csv(PROC / "data_eksperimen.csv", dtype={"mdr_report_key": str}).mdr_report_key)}
for metode, nm in EMB.items():
    E = np.load(ROOT / "outputs" / "cache" / f"emb_{nm}.npy"); Ea = np.load(CA / f"emb_aug_{nm}.npy")
    Xv, Xt = E[[pos[k] for k in va.mdr_report_key]], E[[pos[k] for k in te.mdr_report_key]]
    for sken in SKEN:
        ma = aug.bahasa.isin(SKEN[sken]).values
        X = np.vstack([E[[pos[k] for k in tr.mdr_report_key]], Ea[ma]]); y = np.concatenate([tr.label.values, aug.label.values[ma]])
        terbaik = None
        for c in [0.01, 0.05, 0.2]:
            m = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=5000)).fit(X, y)
            pv = m.predict(Xv); f = skor(va.label, pv)["macro_f1"]
            if terbaik is None or f > terbaik[0]: terbaik = (f, c, m, pv)
        f, c, m, pv = terbaik
        catat(metode, "Embedding", sken, c, pv, m.predict(Xt))
    print(metode, "selesai")"""),
(M, "## 3. Fine-tuning DistilBERT (Kaggle; epoch dipilih dengan val) dan zero-shot"),
(C, """info = json.load(open(CA / "run_info_aug.json"))
for sken in SKEN:
    p = pd.read_csv(CA / f"ft_tvt_{sken}.csv", dtype={"mdr_report_key": str})
    pr = lambda s: p[p.split == s].set_index("mdr_report_key").loc[(va if s == "val" else te).mdr_report_key, KELAS].values.argmax(1)
    catat("DistilBERT fine-tuning", "Fine-tuning", sken, f"epoch {info['epoch_terbaik'][sken]}", np.array(KELAS)[pr("val")], np.array(KELAS)[pr("test")])
zs = pd.read_csv(ROOT / "outputs" / "cache" / "zeroshot_bart_mnli.csv")[KELAS]
zs.index = list(pos)
for sken in SKEN:
    catat("BART-MNLI zero-shot", "Zero-shot", sken, "-", zs.loc[va.mdr_report_key].idxmax(1).values, zs.loc[te.mdr_report_key].idxmax(1).values)
res = pd.DataFrame(hasil); res.to_csv(TAB / "07_tvt_semua.csv", index=False)
print({k: round(v) for k, v in info["detik"].items()})"""),
(M, "## 4. Hasil test: tanpa vs dengan augmentasi"),
(C, """piv = res.pivot(index="metode", columns="skenario", values="test_macro_f1")[list(SKEN)]
piv = piv.loc[piv.tanpa_aug.sort_values(ascending=False).index]
piv["selisih terbaik-aug vs tanpa"] = piv[["aug_de", "aug_de_fr"]].max(1) - piv.tanpa_aug
display(piv.round(3))
ax = piv[list(SKEN)].plot.barh(figsize=(10, 6.5), width=0.85)
for cont in ax.containers: ax.bar_label(cont, fmt="%.3f", fontsize=7, padding=2)
ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("macro-F1 test (n = %d)" % len(te)); ax.set_title("Tanpa vs dengan augmentasi (test)")
ax.legend(fontsize=8, loc="lower right"); plt.tight_layout(); plt.savefig(FIG / "07_aug_macro_f1.png"); plt.show()"""),
(C, """# yang paling diharapkan berubah: F1 kelas kecil
kecil = res[res.jenis != "Zero-shot"].pivot_table(index="skenario", values=["test_f1_Death", "test_f1_Other", "test_recall_Death"], aggfunc="mean").loc[list(SKEN)]
display(kecil.round(3).rename_axis("rata-rata semua metode terlatih"))
ax = kecil[["test_f1_Death", "test_f1_Other"]].plot.bar(rot=0, figsize=(7, 3.8), width=0.8); bar_labels(ax, "{:.3f}", fontsize=8)
ax.set_ylim(0, 1); ax.set_title("F1 kelas kecil (rata-rata metode terlatih, test)"); plt.tight_layout(); plt.savefig(FIG / "07_aug_kelas_kecil.png"); plt.show()"""),
(M, """## 5. Skenario yang dipilih dengan val, lalu dinilai di test

Cara yang jujur: untuk tiap metode, pilih skenario dengan **macro-F1 val** tertinggi, baru lihat skornya di test. Uji McNemar membandingkan prediksi test skenario terpilih dengan `tanpa_aug` pada laporan yang sama."""),
(C, """def benar(metode, sken):
    p = pd.read_csv(PT / f"{metode}__{sken}.csv", dtype={"mdr_report_key": str}); p = p[p.split == "test"]
    return (p.y_true == p.y_pred).values
rows = []
for metode, g in res[res.jenis != "Zero-shot"].groupby("metode"):
    pilih = g.loc[g.val_macro_f1.idxmax()]; dasar = g[g.skenario == "tanpa_aug"].iloc[0]
    a, b = benar(metode, "tanpa_aug"), benar(metode, pilih.skenario)
    t = [[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]]
    p = mcnemar(t, exact=True).pvalue if pilih.skenario != "tanpa_aug" else np.nan
    rows.append({"metode": metode, "skenario_dipilih_val": pilih.skenario, "test_macro_f1_tanpa_aug": dasar.test_macro_f1,
                 "test_macro_f1_dipilih": pilih.test_macro_f1, "test_f1_Death_tanpa": dasar.test_f1_Death, "test_f1_Death_dipilih": pilih.test_f1_Death,
                 "mcnemar_p": p})
pilihan = pd.DataFrame(rows).sort_values("test_macro_f1_dipilih", ascending=False)
pilihan.to_csv(TAB / "07_tvt_pilihan_val.csv", index=False); display(pilihan.round(3))"""),
(M, """## 6. Ringkasan temuan augmentasi

1. **Augmentasi paling membantu DistilBERT.** Dengan `aug_de` (dipilih val), macro-F1 test naik dari 0,687 ke **0,759**. F1 Death naik dari 0,40 ke 0,57, dan perbedaannya bermakna menurut McNemar (p ≈ 0,001). Ini metode terbaik di skema train/val/test. Model besar paling diuntungkan karena sebelumnya kekurangan contoh kelas kecil (Death hanya 24 di train).
2. **Untuk TF-IDF, efeknya kecil dan tidak konsisten.** TF-IDF karakter + SVM tetap terbaik **tanpa** augmentasi (val memilih `tanpa_aug`, test 0,682). TF-IDF kata + LR naik 0,564 → 0,654, tetapi tidak bermakna (p ≈ 0,60).
3. **Satu bahasa (Jerman) lebih baik daripada dua bahasa.** Rata-rata semua metode terlatih: F1 Death 0,247 → 0,274 (`aug_de`) lalu turun lagi ke 0,240 (`aug_de_fr`). Variasi kedua menambah duplikat semantik, bukan informasi baru.
4. **Ada risiko back-translation mengubah arti.** Contoh di notebook 06: kalimat asli *"patient expired"* (meninggal) diterjemahkan balik lewat bahasa Jerman menjadi *"the patient left"* (pergi). Kalimat seperti ini menjadi contoh Death yang tidak lagi menyebut kematian, yaitu label yang menyesatkan. 121 dari 528 teks augmentasi juga memunculkan lagi kata pembocor (sudah dihapus).
5. **Keterbatasan:** val dan test masing-masing hanya punya 6 laporan Death, dan ini satu split saja. Angka Death dan selisih antarskenario bisa berubah besar di split lain. Hasil 5-fold (notebook 03–05) tetap menjadi pembanding yang lebih stabil."""),
]

if __name__ == "__main__":
    pilih = sys.argv[1:] or list(NB)
    for nama in NB:
        if any(nama.startswith(p) for p in pilih):
            nb(nama, NB[nama])
