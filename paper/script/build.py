"""Bangun laporan: gambar -> cek -> DOCX (di atas template) -> PDF (Word) -> render PNG untuk dicek.

Pakai:  python build.py            (semua)
        python build.py --no-pdf   (DOCX saja, lebih cepat)
"""
import copy
import re
import sys
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

import checks
import content as C
import figures
from references import REFS

DIR = Path(__file__).resolve().parent
OUT = DIR.parent / "output"
TEMPLATE = DIR / "template" / "format_uas_fp_paper.docx"
NAMA = "Laporan_UAS_Klasifikasi_MAUDE_MRI"
RENDER = Path(tempfile.gettempdir()) / "paper_maude_render"
LEBAR_TEKS = 16.5  # cm, Letter 21,59 cm dikurangi margin 2 x 2,54 cm

TOKEN = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|\[@?[a-z0-9_]+(?:;\s*@?[a-z0-9_]+)*\]|\{(?:fig|tab|eq):[a-z0-9_]+\})")


# ---------------------------------------------------------------- sitasi dan nomor
def nama_sitasi(k):
    r = REFS[k]
    n = r["jumlah_penulis"]
    if n == 1:
        return r["penulis"]
    if n == 2:
        kedua = re.search(r"\., & ([^,]+),", r["apa"]).group(1)
        return f"{r['penulis']} & {kedua}"
    return f"{r['penulis']} et al."


def sitasi(token):
    isi = token[1:-1]
    kunci = [k.strip() for k in isi.split(";")]
    if all(k.startswith("@") for k in kunci):  # naratif: Lalani et al. (2021)
        return "; ".join(f"{nama_sitasi(k[1:]).replace(' & ', ' dan ')} ({REFS[k[1:]]['tahun']})" for k in kunci)
    return "(" + "; ".join(f"{nama_sitasi(k.lstrip('@'))}, {REFS[k.lstrip('@')]['tahun']}" for k in kunci) + ")"


def nomori(blok):
    nomor, hit = {}, {"fig": 0, "tab": 0, "eq": 0}
    for b in blok:
        if b[0] in ("fig", "tab", "eq"):
            hit[b[0]] += 1
            nomor[f"{b[0]}:{b[1]}"] = hit[b[0]]
    return nomor


def tambah_run(p, teks, bold=None, italic=None, size=None, font=None):
    r = p.add_run(teks)
    if bold is not None:
        r.bold = bold
    if italic is not None:
        r.italic = italic
    if size:
        r.font.size = Pt(size)
    if font:
        r.font.name = font
        r._element.rPr.rFonts.set(qn("w:eastAsia"), font)
    return r


def isi_teks(p, teks, nomor, **gaya):
    """Tulis teks berpenanda: *miring*, **tebal**, [kunci] sitasi, {fig:x} nomor gambar."""
    for bagian in TOKEN.split(teks):
        if not bagian:
            continue
        if not TOKEN.fullmatch(bagian):
            tambah_run(p, bagian, **gaya)
        elif bagian.startswith("**"):
            tambah_run(p, bagian[2:-2], bold=True, **gaya)
        elif bagian.startswith("*"):
            tambah_run(p, bagian[1:-1], italic=True, **gaya)
        elif bagian.startswith("["):
            tambah_run(p, sitasi(bagian), **gaya)
        elif bagian.startswith("{"):
            jenis = {"fig": "Gambar", "tab": "Tabel", "eq": "Persamaan"}[bagian[1:4].rstrip(":")]
            tambah_run(p, f"{jenis} {nomor[bagian[1:-1]]}", **gaya)
        else:
            tambah_run(p, bagian, **gaya)


# ---------------------------------------------------------------- blok dokumen
def paragraf(doc, teks, nomor, rata=WD_ALIGN_PARAGRAPH.JUSTIFY, sesudah=6, **gaya):
    p = doc.add_paragraph(style="Normal")
    p.alignment = rata
    p.paragraph_format.space_after = Pt(sesudah)
    isi_teks(p, teks, nomor, **gaya)
    return p


def judul(doc, teks, size=14, sebelum=12):
    p = doc.add_paragraph(style="Normal")
    p.paragraph_format.space_before = Pt(sebelum)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    isi_teks(p, teks, {}, bold=True, size=size)
    return p


def poin(doc, teks, nomor):
    p = paragraf(doc, teks, nomor, sesudah=3)
    p.paragraph_format.left_indent = Cm(0.75)
    p.paragraph_format.first_line_indent = Cm(-0.5)
    p.runs[0].text = "• " + p.runs[0].text if p.runs else "• "
    return p


def caption(doc, label, n, teks, nomor, atas):
    p = doc.add_paragraph(style="Normal")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0 if atas else 2)
    p.paragraph_format.space_after = Pt(4 if atas else 10)
    p.paragraph_format.keep_with_next = atas
    tambah_run(p, f"{label} {n}.", bold=True, size=10)
    tambah_run(p, " ", size=10)
    isi_teks(p, teks, nomor, size=10)


def gambar(doc, nama, teks, lebar, nomor):
    p = doc.add_paragraph(style="Normal")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(figures.DIR / f"{nama}.png"), width=Cm(min(lebar, LEBAR_TEKS)))
    caption(doc, "Gambar", nomor[f"fig:{nama}"], teks, nomor, atas=False)


def atur_sel(sel, teks, nomor, bold=False, rata=WD_ALIGN_PARAGRAPH.CENTER, size=9):
    sel.text = ""
    p = sel.paragraphs[0]
    p.alignment = rata
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    isi_teks(p, str(teks), nomor, bold=bold, size=size, font="Times New Roman")


def tabel(doc, kunci, teks, kepala, baris, lebar, nomor, rata_kiri=(1,), tebal_baris=()):
    caption(doc, "Tabel", nomor[f"tab:{kunci}"], teks, nomor, atas=True)
    t = doc.add_table(rows=1 + len(baris), cols=len(kepala))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for j, h in enumerate(kepala):
        atur_sel(t.rows[0].cells[j], h, nomor, bold=True)
    for i, r in enumerate(baris, start=1):
        for j, v in enumerate(r):
            atur_sel(t.rows[i].cells[j], v, nomor, bold=(i - 1) in tebal_baris,
                     rata=WD_ALIGN_PARAGRAPH.LEFT if j in rata_kiri else WD_ALIGN_PARAGRAPH.CENTER)
    for j, w in enumerate(lebar):
        for row in t.rows:
            row.cells[j].width = Cm(w)
    for row in t.rows[:-1]:  # tabel tidak dipotong antarhalaman
        for sel in row.cells:
            for par in sel.paragraphs:
                par.paragraph_format.keep_with_next = True
    for row in t.rows:  # baris tabel tidak terpotong antarhalaman, kepala diulang
        trPr = row._tr.get_or_add_trPr()
        el = trPr.makeelement(qn("w:cantSplit"), {})
        trPr.append(el)
    hdr = t.rows[0]._tr.get_or_add_trPr()
    hdr.append(hdr.makeelement(qn("w:tblHeader"), {}))
    jarak = doc.add_paragraph(style="Normal")
    jarak.paragraph_format.space_after = Pt(4)


def persamaan(doc, kunci, teks, nomor):
    p = doc.add_paragraph(style="Normal")
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(LEBAR_TEKS / 2), alignment=1)  # tengah
    p.paragraph_format.tab_stops.add_tab_stop(Cm(LEBAR_TEKS), alignment=2)  # kanan
    tambah_run(p, "\t")
    isi_teks(p, teks, nomor, font="Cambria Math")
    tambah_run(p, f"\t({nomor[f'eq:{kunci}']})")


def pustaka(doc, dipakai):
    # APA: urut nama penulis pertama + inisial, lalu penulis berikutnya ("&" diabaikan), lalu tahun
    for k in sorted(dipakai, key=lambda k: (REFS[k]["apa"].split(" (")[0].replace("& ", "").lower(), REFS[k]["tahun"])):
        p = doc.add_paragraph(style="Normal")
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.first_line_indent = Cm(-1.0)
        p.paragraph_format.space_after = Pt(4)
        isi_teks(p, REFS[k]["apa"], {})


# ---------------------------------------------------------------- template
def ganti_isi(p, teks, nomor, simpan_run=0, **gaya):
    """Pertahankan run label (mis. 'Background:'), ganti sisanya."""
    for r in p.runs[simpan_run:]:
        r._element.getparent().remove(r._element)
    isi_teks(p, teks, nomor, **gaya)


def kosongkan_setelah(doc, indeks):
    body = doc.element.body
    awal = doc.paragraphs[indeks]._p
    hapus, mulai = [], False
    for el in list(body):
        if el is awal:
            mulai = True
        if mulai and el.tag != qn("w:sectPr"):
            hapus.append(el)
    for el in hapus:
        body.remove(el)


def bangun_docx():
    blok = C.BLOK
    nomor = nomori(blok)
    doc = Document(TEMPLATE)
    P = doc.paragraphs
    ganti_isi(P[0], C.JUDUL, nomor, size=16, bold=True)
    ganti_isi(P[2], C.PENULIS, nomor)
    ganti_isi(P[3], C.AFILIASI, nomor)
    for i, kunci in zip([7, 9, 11, 13, 15], ["Background", "Objective", "Methods", "Results", "Conclusion"]):
        ganti_isi(P[i], " " + C.ABSTRAK[kunci], nomor, simpan_run=1)
    ganti_isi(P[17], " " + C.KATA_KUNCI, nomor, simpan_run=1, italic=True)
    kosongkan_setelah(doc, 20)

    for b in blok:
        jenis = b[0]
        if jenis == "h1":
            judul(doc, b[1], 14)
        elif jenis == "h2":
            judul(doc, b[1], 14, sebelum=8)
        elif jenis == "h3":
            judul(doc, b[1], 11, sebelum=6)
        elif jenis == "p":
            paragraf(doc, b[1], nomor)
        elif jenis == "li":
            poin(doc, b[1], nomor)
        elif jenis == "fig":
            gambar(doc, b[1], b[2], b[3], nomor)
        elif jenis == "tab":
            tabel(doc, b[1], b[2], b[3], b[4], b[5], nomor, **(b[6] if len(b) > 6 else {}))
        elif jenis == "eq":
            persamaan(doc, b[1], b[2], nomor)
        elif jenis == "refs":
            pustaka(doc, C.kunci_dipakai())
        elif jenis == "pagebreak":
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        else:
            raise ValueError(jenis)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{NAMA}.docx"
    doc.save(path)
    return path


def ke_pdf(docx):
    from docx2pdf import convert
    pdf = docx.with_suffix(".pdf")
    convert(str(docx), str(pdf))
    return pdf


def render(pdf):
    import fitz
    RENDER.mkdir(exist_ok=True)
    for f in RENDER.glob("*.png"):
        f.unlink()
    d = fitz.open(pdf)
    for i, hal in enumerate(d):
        hal.get_pixmap(dpi=110).save(RENDER / f"hal_{i + 1:02d}.png")
    return len(d)


if __name__ == "__main__":
    figures.buat_semua()
    checks.cek_sumber()
    docx = bangun_docx()
    print("DOCX:", docx)
    if "--no-pdf" not in sys.argv:
        pdf = ke_pdf(docx)
        checks.cek_pdf(pdf)
        n = render(pdf)
        print(f"PDF: {pdf} ({n} halaman); render di {RENDER}")
