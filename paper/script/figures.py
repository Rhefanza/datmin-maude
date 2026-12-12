"""Gambar laporan. Dua gambar dibuat di sini (flowchart dan ciri leksikal); sisanya disalin dari hasil notebook
(outputs/utama/gambar) supaya laporan memakai gambar yang persis sama dengan notebook."""
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

from angka import A, KELAS, f, ribu

DIR = Path(__file__).resolve().parent / "figures"
GAMBAR_NB = Path(__file__).resolve().parents[2] / "outputs" / "utama" / "gambar"
BIRU, ORANYE, ABU, GELAP = "#4C78A8", "#F58518", "#B8C4D0", "#1F2D3D"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# gambar notebook yang dipakai (nama sumber -> nama di laporan)
DARI_NOTEBOOK = {
    "sebaran_kelas": "fig03_sebaran_kelas", "kelas_per_tahun": "fig04_kelas_per_tahun",
    "panjang_narasi": "fig05_panjang_narasi", "wordcloud": "fig06_wordcloud",
    "per_kelompok": "fig07_per_kelompok", "sebaran_per_fold": "fig08_sebaran_per_fold",
    "confusion_matrix": "fig09_confusion_matrix", "f1_lr_vs_bart": "fig10_f1_lr_vs_bart",
    "f1_per_periode": "fig11_f1_per_periode", "shap_lr": "fig12_shap_lr", "shap_bart": "fig13_shap_bart",
    "contoh_kasus": "fig14_contoh_kasus", "keyakinan_benar_salah": "fig15_keyakinan",
    "cek_label_manual": "fig16_cek_label_manual", "kategori_kesalahan": "fig17_kategori_kesalahan",
}
FIG_TEKS = []  # (fig, nama) untuk dicek tumpang tindih teks oleh checks.py


def simpan(fig, nama):
    FIG_TEKS.append((fig, nama))
    fig.savefig(DIR / f"{nama}.png", dpi=220, bbox_inches="tight")


def kotak(ax, x, y, w, h, teks, warna="#EAF0F7", tepi=BIRU, tebal=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=warna, ec=tepi, lw=1.1))
    ax.text(x, y, teks, ha="center", va="center", fontsize=7.6, color=GELAP, fontweight="bold" if tebal else "normal",
            linespacing=1.25)


def ketupat(ax, x, y, w, h, teks):
    ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)], closed=True,
                         fc="#FFF4E6", ec=ORANYE, lw=1.1))
    ax.text(x, y, teks, ha="center", va="center", fontsize=7.2, color=GELAP, linespacing=1.2)


def panah(ax, x1, y1, x2, y2, label=None, dx=0.0, dy=0.0):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=GELAP, lw=0.9, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, label, fontsize=6.8, color=GELAP, ha="center", va="center")


def fig01_flowchart():
    b = A["bersih"]["total"]
    fig, ax = plt.subplots(figsize=(6.6, 8.6))
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(0, 1)
    ax.axis("off")
    X = 0.42
    kotak(ax, X, 0.955, 0.68, 0.05, f"Data mentah openFDA MAUDE, kode produk LNH (MRI)\n{ribu(A['n_mentah'])} laporan, {A['tahun_min']}–{A['tahun_maks']}", tebal=True)
    ketupat(ax, X, 0.865, 0.30, 0.075, "event_type\nterisi?")
    ketupat(ax, X, 0.775, 0.30, 0.075, "narasi\n≥ 10 kata?")
    ketupat(ax, X, 0.685, 0.30, 0.075, "duplikat persis\natau mirip?")
    XB = 0.85
    kotak(ax, XB, 0.865, 0.24, 0.045, f"dibuang: {ribu(A['n_kosong'])}", "#F7F7F7", ABU)
    kotak(ax, XB, 0.775, 0.24, 0.045, f"dibuang: {ribu(b['berlabel'] - b['minimal 10 kata'])}", "#F7F7F7", ABU)
    kotak(ax, XB, 0.685, 0.24, 0.06, f"dibuang: {ribu(b['minimal 10 kata'] - b['tanpa duplikat mirip'])}\n(cosine TF-IDF ≥ 0,9)", "#F7F7F7", ABU)
    panah(ax, X, 0.93, X, 0.9025)
    panah(ax, X, 0.8275, X, 0.8125, "ya", dx=0.03)
    panah(ax, X, 0.7375, X, 0.7225, "ya", dx=0.03)
    for y, lab in [(0.865, "tidak"), (0.775, "tidak"), (0.685, "ya")]:
        panah(ax, X + 0.15, y, XB - 0.12, y, lab, dy=0.013)
    kotak(ax, X, 0.585, 0.64, 0.06, f"{ribu(A['n'])} laporan bersih; hapus kata pembocor label\n(injur*, serious*, harm*, malfunction*, death)")
    panah(ax, X, 0.6475, X, 0.615, "tidak", dx=0.035)
    kotak(ax, X, 0.495, 0.64, 0.06, f"Pembagian per grup laporan mirip (StratifiedGroupKFold)\nlatih {ribu(A['n_latih'])} (5 fold) | uji {ribu(A['n_uji'])}")
    panah(ax, X, 0.555, X, 0.525)
    cols = [(0.15, "ML klasik (baseline)\nTF-IDF / BoW ×\nNB, LR, SVM, RF\ngrid pada 3 fold dalam"),
            (0.50, "DL, BiomedBERT beku\nBiLSTM → Hybrid →\nHybrid + tuning\n(nested CV)"),
            (0.85, "Fine-tuning\nBART-large-MNLI\n4 kelas, 3 epoch\nlr 1e-5")]
    for cx, t in cols:
        kotak(ax, cx, 0.365, 0.29, 0.105, t, "#FFFFFF", BIRU)
        panah(ax, X, 0.465, cx, 0.4175)
        panah(ax, cx, 0.3125, 0.5, 0.262)
    kotak(ax, 0.5, 0.235, 0.86, 0.05, "Evaluasi: macro-F1 5 fold (memilih model) dan data uji (hanya dilaporkan)\nuji beda: bootstrap per grup + permutasi, koreksi Holm")
    kotak(ax, 0.5, 0.135, 0.86, 0.065, "Analisis pascaprediksi: SHAP (TF-IDF + LR, BART), analisis kesalahan,\npemeriksaan 100 label manual dan 67 kesalahan BART oleh kelompok", "#EAF5EA", "#54A24B")
    panah(ax, 0.5, 0.21, 0.5, 0.1675)
    kotak(ax, 0.5, 0.045, 0.5, 0.045, "Model terbaik dan temuan kualitas label", "#1F2D3D", "#1F2D3D")
    ax.texts[-1].set_color("white")
    panah(ax, 0.5, 0.1025, 0.5, 0.0675)
    simpan(fig, "fig01_flowchart")
    plt.close(fig)


def fig02_ciri_leksikal():
    pola = [("seal", "seal", A["idf"]["seal"]), ("mati", "passed away / expired / died", A["idf"]["passed away"]),
            ("blister", "blister", A["idf"]["blister"]), ("patient", "patient", A["idf"]["patient"])]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5), sharey=True, constrained_layout=True)
    for ax, (k, judul, idf) in zip(axs, pola):
        v = 100 * A["pola"][k]
        bar = ax.bar(range(4), v.values, color=[ORANYE if x == v.max() else BIRU for x in v.values], width=0.7)
        ax.bar_label(bar, labels=[f(x, 0) if x >= 1 else f(x, 1) for x in v.values], fontsize=7, padding=1)
        ax.set_xticks(range(4), ["Inj", "Mal", "Dea", "Oth"], fontsize=7.5)
        ax.set_title(judul if idf is None else f"{judul}\nIDF = {f(idf, 2)}", fontsize=8)
        ax.set_ylim(0, 85)
    axs[0].set_ylabel("% laporan yang memuat kata")
    simpan(fig, "fig02_ciri_leksikal")
    plt.close(fig)


def salin_notebook():
    for sumber, tujuan in DARI_NOTEBOOK.items():
        shutil.copy(GAMBAR_NB / f"{sumber}.png", DIR / f"{tujuan}.png")


def buat_semua():
    DIR.mkdir(exist_ok=True)
    FIG_TEKS.clear()
    fig01_flowchart()
    fig02_ciri_leksikal()
    salin_notebook()


if __name__ == "__main__":
    buat_semua()
    print(sorted(p.name for p in DIR.glob("*.png")))
