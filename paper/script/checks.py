"""Cek otomatis. Build berhenti (SystemExit) bila ada yang gagal."""
import itertools
import re
from pathlib import Path

DIR = Path(__file__).resolve().parent

PADANAN_JANGGAL = {
    "pembelajaran mendalam": "*deep learning*", "pembelajaran mesin": "*machine learning*",
    "kemencengan": "*skewness*", "keruncingan": "*kurtosis*", "pencilan": "*outlier*",
    "prapemrosesan": "*preprocessing*", "pra-pemrosesan": "*preprocessing*", "penyetelan halus": "*fine-tuning*",
    "set data": "*dataset*", "kecocokan berlebih": "*overfitting*", "rekayasa fitur": "*feature engineering*",
    "jaringan saraf konvolusional": "*Convolutional Neural Network*", "penyematan": "*embedding*",
    "kantong kata": "*Bag of Words*", "mesin vektor pendukung": "*Support Vector Machine*",
    "perhatian (attention)": "*attention*", "validasi silang": "*cross-validation*",
    "penyetelan hiperparameter": "*hyperparameter tuning*",
}


def gagal(pesan):
    raise SystemExit("CEK GAGAL: " + pesan)


def cek_teks(teks, lokasi):
    if "—" in teks:
        baris = teks[:teks.index("—")].count("\n") + 1
        gagal(f"em dash di {lokasi} baris {baris}")
    for salah, benar in PADANAN_JANGGAL.items():
        m = re.search(re.escape(salah), teks, re.I)
        if m:
            baris = teks[:m.start()].count("\n") + 1
            gagal(f"padanan janggal '{salah}' di {lokasi} baris {baris}; ganti dengan {benar}")


def cek_tumpang_tindih():
    import figures
    for fig, nama in figures.FIG_TEKS:
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        kotak = [(t.get_text(), t.get_window_extent(r)) for t in fig.findobj(lambda o: hasattr(o, "get_text") and hasattr(o, "get_window_extent"))
                 if getattr(t, "get_visible", lambda: True)() and t.get_text().strip()]
        for (ta, a), (tb, b) in itertools.combinations(kotak, 2):
            if a.overlaps(b) and a.intersection(a, b).width * a.intersection(a, b).height > 4:
                gagal(f"teks bertumpuk di {nama}: '{ta[:30]}' vs '{tb[:30]}'")


def cek_sumber():
    import content as C
    from references import REFS
    for f in ["content.py", "figures.py", "references.py"]:
        cek_teks((DIR / f).read_text(encoding="utf-8"), f)
    nama_gambar = {b[1] for b in C.BLOK if b[0] == "fig"}
    for n in nama_gambar:
        if not (DIR / "figures" / f"{n}.png").exists():
            gagal(f"gambar {n}.png tidak ada")
    if "fig01_flowchart" not in nama_gambar:
        gagal("flowchart tidak dipakai di laporan")
    dipakai = C.kunci_dipakai()
    hilang = dipakai - set(REFS)
    if hilang:
        gagal(f"kunci sitasi tidak ada di references.py: {sorted(hilang)}")
    tak_dirujuk = set(REFS) - dipakai
    if tak_dirujuk:
        gagal(f"referensi tidak pernah dirujuk: {sorted(tak_dirujuk)}")
    lama = [k for k in dipakai if REFS[k]["tahun"] < 2021]
    if len(lama) > 5:
        gagal(f"referensi sebelum 2021 lebih dari 5: {sorted(lama)}")
    if len(dipakai) < 30:
        gagal(f"referensi baru {len(dipakai)}, template meminta minimal 30")
    # setiap gambar/tabel dirujuk di teks
    semua = " ".join(b[1] for b in C.BLOK if b[0] in ("p", "li"))
    for b in C.BLOK:
        if b[0] in ("fig", "tab") and "{" + f"{b[0]}:{b[1]}" + "}" not in semua:
            gagal(f"{b[0]} {b[1]} tidak dirujuk di teks")
    cek_tumpang_tindih()
    print(f"cek sumber lolos: {len(dipakai)} referensi ({len(lama)} sebelum 2021), {len(nama_gambar)} gambar")


def cek_pdf(pdf):
    import fitz
    teks = "\n".join(h.get_text() for h in fitz.open(pdf))
    cek_teks(teks, "PDF")
    for pola, arti in [(r"\{(fig|tab|eq):", "rujukan gambar/tabel tak terganti"), (r"\[@?[a-z]+\d{4}", "sitasi tak terganti"),
                       (r"(?<![\w(])\*[A-Za-z]", "tanda * tersisa"), (r"<JUDUL>|<Nama penulis|Maksimal 5>", "teks contoh template tersisa")]:
        m = re.search(pola, teks)
        if m:
            gagal(f"{arti} di PDF: ...{teks[max(0, m.start() - 40):m.end() + 40]!r}")
    print("cek PDF lolos")
