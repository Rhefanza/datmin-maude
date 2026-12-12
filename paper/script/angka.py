"""Semua angka di laporan dihitung dari hasil notebook (outputs/utama) dan data, bukan diketik ulang.

Pakai: from angka import A, f  (A = dict angka mentah, f = format desimal Indonesia).
"""
import functools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import precision_recall_fscore_support

PROYEK = Path(__file__).resolve().parents[2]
HASIL = PROYEK / "outputs" / "utama"
TABEL = HASIL / "tabel"
PRED = HASIL / "prediksi"
KELAS = ["Injury", "Malfunction", "Death", "Other"]

# urutan dan nama model di laporan (nama berkas prediksi, nama di notebook)
MODEL = [
    ("TF_IDF_NB", "TF-IDF + NB"), ("TF_IDF_LR", "TF-IDF + LR"), ("TF_IDF_SVM", "TF-IDF + SVM"), ("TF_IDF_RF", "TF-IDF + RF"),
    ("BoW_NB", "BoW + NB"), ("BoW_LR", "BoW + LR"), ("BoW_SVM", "BoW + SVM"), ("BoW_RF", "BoW + RF"),
    ("BiomedBERT_BiLSTM", "BiomedBERT + BiLSTM"), ("BiomedBERT_Hybrid", "BiomedBERT + Hybrid"),
    ("BiomedBERT_Hybrid_tuning", "BiomedBERT + Hybrid + tuning"), ("BART_fine_tune", "BART fine-tune"),
]


def f(x, d=3):
    """Desimal gaya Indonesia: 0.79 -> '0,790'."""
    return f"{x:.{d}f}".replace(".", ",")


def p(x, d=1):
    """Persen gaya Indonesia dari pecahan 0-1: 0.125 -> '12,5%'."""
    return f(100 * x, d) + "%"


def ribu(n):
    return f"{int(n):,}".replace(",", ".")


@functools.lru_cache()
def hitung():
    A = {}
    # pembersihan
    b = pd.read_csv(TABEL / "pembersihan.csv", index_col=0)
    A["bersih"] = b
    raw = pd.read_csv(PROYEK / "data/raw/maude_mri_LNH.csv", dtype=str, keep_default_na=False)
    A["n_mentah"] = len(raw)
    A["n_kosong"] = int((raw["event_type"] == "").sum())
    tahun = raw["date_received"].str[:4].astype(int)
    A["tahun_min"], A["tahun_maks"] = int(tahun.min()), int(tahun.max())

    d = pd.read_csv(PROYEK / "data/processed/data_nb13.csv", dtype={"mdr_report_key": str})
    A["n"] = len(d)
    A["jumlah_kelas"] = d["label"].value_counts()[KELAS]
    th = d["mdr_report_key"].map(raw.set_index("mdr_report_key")["date_received"].str[:4].astype(int))
    A["other_sejak_2011"] = int(((d["label"] == "Other") & (th >= 2011)).sum())
    A["other_puncak"] = (int(th[d["label"] == "Other"].value_counts().idxmax()), int(th[d["label"] == "Other"].value_counts().max()))
    A["n_grup"] = int(d["grup"].nunique())
    A["grup_multi"] = int((d.groupby("grup")["label"].nunique() > 1).sum())
    A["n_latih"] = int((d["split"] == "dev").sum())
    A["n_uji"] = int((d["split"] == "test").sum())
    A["uji_kelas"] = d.loc[d["split"] == "test", "label"].value_counts()[KELAS]
    kata = d["text_clean"].str.split().str.len()
    A["median_kata"] = float(kata.median())
    A["p90_kata"] = float(kata.quantile(0.9))
    A["maks_kata"] = int(kata.max())
    A["median_kata_kelas"] = kata.groupby(d["label"]).median()[KELAS]

    opsi = dict(ngram_range=(1, 2), min_df=2, max_df=0.9, stop_words="english")
    X = CountVectorizer(**opsi).fit_transform(d["text_clean"])
    A["n_fitur"] = X.shape[1]
    A["kepadatan"] = X.nnz / np.prod(X.shape)
    A["fitur_per_dok"] = float(X.getnnz(1).mean())
    cv1 = CountVectorizer().fit(d["text_clean"])
    X1 = cv1.transform(d["text_clean"])
    dfreq = np.asarray((X1 > 0).sum(0)).ravel()
    A["n_kata_unik"] = X1.shape[1]
    A["kata_sekali"] = float((dfreq == 1).mean())
    A["maks_ulang"] = int(X1.max())

    def persen(pola):
        m = d["text_clean"].str.contains(pola, regex=True)
        return m.groupby(d["label"]).mean()[KELAS]
    A["pola"] = {nama: persen(pola) for nama, pola in {
        "burn": r"\bburn", "blister": r"\bblister", "seal": r"\bseal\b",
        "mati": r"\bpassed away\b|\bexpired\b|\bdied\b", "patient": r"\bpatient\b",
        "philips": r"\bphilips\b", "notified": r"\breceived a report\b|\bwas notified\b",
    }.items()}
    tf = TfidfVectorizer(sublinear_tf=True, **opsi).fit(d["text_clean"])
    idf = dict(zip(tf.get_feature_names_out(), tf.idf_))
    A["idf"] = {w: idf[w] for w in ["patient", "reported", "scan", "burn", "blister", "seal", "expired", "passed away"]}

    # hasil model
    perb = pd.read_csv(TABEL / "perbandingan_model.csv").set_index("model")
    A["perb"] = perb
    baris = []
    for berkas, nama in MODEL:
        t = pd.read_csv(PRED / f"uji_{berkas}.csv")
        pr, rc, f1, _ = precision_recall_fscore_support(t["label"], t["prediksi"], labels=KELAS, average="macro", zero_division=0)
        baris.append({"model": nama, "P": pr, "R": rc, "F1": f1, "akurasi": (t["label"] == t["prediksi"]).mean(),
                      "cv": perb.loc[nama, "cv_macro_f1"], "cv_std": perb.loc[nama, "cv_std"]})
    A["tabel_uji"] = pd.DataFrame(baris).set_index("model")
    A["mayoritas"] = perb.loc["Mayoritas"]
    A["per_fold"] = pd.read_csv(TABEL / "macro_f1_per_fold.csv", index_col=0)
    A["uji_beda"] = pd.read_csv(TABEL / "uji_beda.csv")
    tun = pd.read_csv(TABEL / "tuning_hybrid.csv")
    A["tuning"] = tun
    A["periode"] = pd.read_csv(TABEL / "f1_per_periode.csv", index_col=0)
    A["uji_shap"] = pd.read_csv(TABEL / "uji_shap.csv", index_col=0)
    sal = pd.read_csv(TABEL / "kesalahan_uji.csv", dtype={"mdr_report_key": str})
    A["n_salah"] = len(sal)
    A["akurasi_batas_atas"] = None  # diisi setelah kategori dibaca
    A["pasangan_salah"] = sal.groupby(["label", "prediksi"]).size().sort_values(ascending=False)
    uji_bart = pd.read_csv(PRED / "uji_BART_fine_tune.csv")
    skor = uji_bart[[f"p_{k}" for k in KELAS]].max(1)
    benar = uji_bart["label"] == uji_bart["prediksi"]
    A["median_yakin_benar"], A["median_yakin_salah"] = float(skor[benar].median()), float(skor[~benar].median())

    # pemeriksaan label manual
    A["cek"] = pd.read_csv(TABEL / "cek_label_manual.csv", index_col=0)
    A["model_manual"] = pd.read_csv(TABEL / "model_vs_label_manual.csv")
    A["kategori"] = pd.read_csv(TABEL / "kategori_kesalahan.csv", index_col=0)
    A["akurasi_batas_atas"] = (A["n_uji"] - A["n_salah"] + int(A["kategori"].loc["Label kemungkinan salah", "jumlah"])) / A["n_uji"]
    # isian terbaru (sheet Isi), sama seperti notebook; CSV gabungan lama tidak dipakai
    cek = pd.read_excel(PROYEK / "excel/terisi/cek_label_100_terisi.xlsx", sheet_name="Isi", dtype=str)
    cek = cek.rename(columns={"ID laporan": "mdr_report_key", "Label menurut saya": "manusia"})[["mdr_report_key", "manusia"]]
    pred = pd.concat([pd.read_csv(PRED / f"{b}_BART_fine_tune.csv", dtype={"mdr_report_key": str}) for b in ["latih", "uji"]])
    gab = cek.merge(pred[["mdr_report_key", "label", "prediksi"]].rename(columns={"label": "pelapor", "prediksi": "bart"}),
                    on="mdr_report_key", validate="one_to_one")
    assert len(gab) == 100
    jelas = gab[gab["manusia"].isin(KELAS)]
    from sklearn.metrics import cohen_kappa_score
    A["kappa_manual"] = cohen_kappa_score(jelas["pelapor"], jelas["manusia"])
    A["cocok_mentah"] = float((jelas["pelapor"] == jelas["manusia"]).mean())
    c = A["cek"]
    A["cocok_timbang"] = float((c["% cocok"] * c["jumlah di data"]).sum() / c["jumlah di data"].sum() / 100)
    A["other_ke_injury"] = int(((gab["pelapor"] == "Other") & (gab["manusia"] == "Injury")).sum())
    beda = jelas[jelas["pelapor"] != jelas["manusia"]]
    A["n_beda"] = len(beda)
    A["beda_ikut_manual"] = int((beda["bart"] == beda["manusia"]).sum())
    A["beda_ikut_pelapor"] = int((beda["bart"] == beda["pelapor"]).sum())
    A["n_jelas"] = len(jelas)
    A["n_ambigu"] = int((gab["manusia"] == "Ambigu").sum())
    A["n_info"] = int((gab["manusia"] == "Informasi kurang").sum())
    return A


A = hitung()

if __name__ == "__main__":
    for k, v in A.items():
        print(k, "->", v if not isinstance(v, (pd.DataFrame, pd.Series)) else "\n" + v.round(3).to_string())
