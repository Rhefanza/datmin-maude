"""Buat berkas Excel untuk pemeriksaan manual (diisi pengguna, bukan asisten).

    py -3.11 scripts/buat_excel.py label        # excel/cek_label_100.xlsx
    py -3.11 scripts/buat_excel.py kesalahan    # excel/analisis_kesalahan.xlsx (butuh outputs/utama/prediksi)

Berkas yang sudah ada tidak ditimpa kecuali dengan --paksa, karena mungkin sudah diisi.
"""
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.properties import PageSetupProperties

ROOT = Path(__file__).resolve().parents[1]
KELAS = ["Injury", "Malfunction", "Death", "Other"]
PILIHAN = KELAS + ["Ambigu", "Informasi kurang"]
STRATA = {"Injury": 35, "Malfunction": 30, "Death": 10, "Other": 25}
SEED = 42
HURUF = "Arial"
ISI, KEPALA = PatternFill("solid", fgColor="FFF2CC"), PatternFill("solid", fgColor="DDE6F0")
GARIS = Border(*[Side(style="thin", color="D0D0D0")] * 4)

DEFINISI = [
    ("Death", "Narasi menyebut seseorang (pasien, petugas, atau pendamping) meninggal dan alat mungkin berperan."),
    ("Injury", "Pasien atau petugas cedera atau sakit, misalnya luka bakar, nyeri, atau perlu tindakan medis. Definisi FDA untuk "
               "cedera serius: mengancam jiwa, menyebabkan kerusakan permanen, atau perlu tindakan medis untuk mencegahnya."),
    ("Malfunction", "Alat gagal bekerja sesuai spesifikasi atau tujuannya, dan narasi tidak menyebut cedera atau kematian."),
    ("Other", "Kejadian yang tidak cocok dengan tiga kelas di atas. FDA tidak memberi definisi khusus untuk kelas ini di 21 CFR 803.3."),
    ("Ambigu", "Narasi cukup jelas, tetapi cocok dengan lebih dari satu kelas."),
    ("Informasi kurang", "Narasi terlalu singkat atau tidak menjelaskan kejadiannya."),
]


def bersih(teks):
    return ILLEGAL_CHARACTERS_RE.sub("", " ".join(str(teks).split()))


def tulis(ws, baris, kolom, nilai, tebal=False, isi=None, format_angka=None, bungkus=False, garis=True):
    c = ws.cell(baris, kolom, nilai)
    c.font = Font(name=HURUF, size=10, bold=tebal)
    c.alignment = Alignment(vertical="top", wrap_text=bungkus)
    if isi:
        c.fill = isi
    if garis:
        c.border = GARIS
    if format_angka:
        c.number_format = format_angka
    return c


def kepala(ws, baris, judul, lebar=None):
    for k, j in enumerate(judul, 1):
        tulis(ws, baris, k, j, tebal=True, isi=KEPALA, bungkus=True)
        if lebar:
            ws.column_dimensions[ws.cell(baris, k).column_letter].width = lebar[k - 1]


def petunjuk(ws, judul, langkah, contoh):
    ws.title = "Petunjuk"
    ws.sheet_view.showGridLines = False
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width, ws.column_dimensions["C"].width = 20, 80, 45
    c = tulis(ws, 1, 1, judul, tebal=True, garis=False)
    c.font = Font(name=HURUF, size=13, bold=True)
    r = 3
    for n, teks in enumerate(langkah, 1):
        tulis(ws, r, 1, f"Langkah {n}", tebal=True, garis=False)
        tulis(ws, r, 2, teks, bungkus=True, garis=False)
        r += 1
    r += 1
    kepala(ws, r, ["Pilihan", "Kapan dipakai"])
    for nama, arti in DEFINISI:
        r += 1
        tulis(ws, r, 1, nama)
        tulis(ws, r, 2, arti, bungkus=True)
    r += 1
    tulis(ws, r, 2, "Sumber definisi cedera serius dan malfungsi: 21 CFR 803.3. Kalimat lainnya aturan kerja proyek ini.", garis=False, bungkus=True)
    r += 2
    kepala(ws, r, ["Contoh isian", "Narasi (rekaan)", "Alasan"])
    for nilai, narasi, alasan in contoh:
        r += 1
        tulis(ws, r, 1, nilai, isi=ISI)
        tulis(ws, r, 2, narasi, bungkus=True)
        tulis(ws, r, 3, alasan, isi=ISI, bungkus=True)


def lembar_isi(wb, d):
    ws = wb.create_sheet("Isi")
    kepala(ws, 1, ["No", "ID laporan", "Narasi", "Label menurut saya", "Alasan singkat"], [6, 13, 100, 20, 45])
    for r, (_, b) in enumerate(d.iterrows(), 2):
        teks = bersih(b.event_text)
        tulis(ws, r, 1, r - 1)
        tulis(ws, r, 2, b.mdr_report_key)
        tulis(ws, r, 3, teks, bungkus=True).data_type = "s"
        tulis(ws, r, 4, None, isi=ISI)
        tulis(ws, r, 5, None, isi=ISI, bungkus=True)
        ws.row_dimensions[r].height = min(409, max(30, 13.5 * (len(teks) // 88 + 1)))
    dv = DataValidation(type="list", formula1=f'"{",".join(PILIHAN)}"', allow_blank=True, showErrorMessage=True,
                        errorTitle="Pilihan tidak dikenal", error="Pilih salah satu dari daftar.")
    ws.add_data_validation(dv)
    dv.add(f"D2:D{len(d) + 1}")
    ws.freeze_panes = "A2"
    ws.print_title_rows = "1:1"
    return ws


def buku():
    wb = Workbook()
    return wb, wb.active


def cek_label(d):
    s = pd.concat([d[d.label == k].sample(n, random_state=SEED) for k, n in STRATA.items()]).sample(frac=1, random_state=SEED)
    n = len(s) + 1
    wb, ws = buku()
    petunjuk(ws, "Pemeriksaan label 100 laporan", [
        "Buka sheet Isi. Baca narasinya, lalu pilih kelas di kolom kuning dan tulis alasan singkat.",
        "Jangan membuka sheet Kunci sebelum 100 baris selesai, supaya jawabanmu tidak terpengaruh label pelapor.",
        "Setelah selesai, buka Kunci untuk melihat label pelapor dan Ringkasan untuk melihat persentase kecocokan."],
        [("Injury", "The patient felt heat during the scan and a blister was found on the right arm.", "Ada lepuh setelah pemindaian."),
         ("Malfunction", "The table stopped moving and the scan was cancelled. No one was hurt.", "Meja rusak, tidak ada yang cedera.")])
    lembar_isi(wb, s)

    ws = wb.create_sheet("Kunci")
    kepala(ws, 1, ["No", "ID laporan", "Label pelapor", "Label menurut saya", "Hasil"], [6, 13, 18, 20, 20])
    for r, (_, b) in enumerate(s.iterrows(), 2):
        tulis(ws, r, 1, r - 1)
        tulis(ws, r, 2, b.mdr_report_key)
        tulis(ws, r, 3, b.label)
        tulis(ws, r, 4, f'=IF(Isi!D{r}="","",Isi!D{r})')
        tulis(ws, r, 5, f'=IF(D{r}="","",IF(OR(D{r}="Ambigu",D{r}="Informasi kurang"),D{r},IF(D{r}=C{r},"Cocok","Berbeda")))')
    ws.conditional_formatting.add(f"E2:E{n}", FormulaRule(formula=['$E2="Berbeda"'], fill=PatternFill("solid", bgColor="F8D7C4")))
    ws.freeze_panes = "A2"

    ws = wb.create_sheet("Ringkasan")
    kepala(ws, 1, ["Label pelapor", "Jumlah di data", "Sampel", "Sudah diisi", "Cocok", "Berbeda", "Ambigu", "Informasi kurang", "% cocok"],
           [26, 14, 10, 12, 10, 10, 10, 18, 12])
    K, H = f"Kunci!$C$2:$C${n}", f"Kunci!$E$2:$E${n}"
    for r, k in enumerate(KELAS, 2):
        tulis(ws, r, 1, k)
        tulis(ws, r, 2, int((d.label == k).sum()), format_angka="#,##0")
        tulis(ws, r, 3, f"=COUNTIF({K},A{r})")
        tulis(ws, r, 4, f"=SUM(E{r}:H{r})")
        for c, h in enumerate(["Cocok", "Berbeda", "Ambigu", "Informasi kurang"], 5):
            tulis(ws, r, c, f'=COUNTIFS({K},$A{r},{H},"{h}")')
        tulis(ws, r, 9, f'=IF(E{r}+F{r}=0,"",E{r}/(E{r}+F{r}))', format_angka="0.0%")
    tulis(ws, 6, 1, "Total", tebal=True)
    for c in "BCDEFGH":
        tulis(ws, 6, "ABCDEFGH".index(c) + 1, f"=SUM({c}2:{c}5)", tebal=True, format_angka="#,##0")
    tulis(ws, 6, 9, None)
    tulis(ws, 8, 1, "% cocok berbobot", tebal=True)
    tulis(ws, 8, 2, '=IF(COUNT(I2:I5)<4,"",SUMPRODUCT(B2:B5,I2:I5)/SUM(B2:B5))', tebal=True, format_angka="0.0%")
    tulis(ws, 9, 1, "Bobotnya jumlah tiap kelas di data (3.604 laporan), karena Death dan Other sengaja diambil lebih banyak. "
                    "% cocok dihitung tanpa Ambigu dan Informasi kurang.", garis=False)
    kepala(ws, 11, ["Pelapor \\ Menurut saya"] + PILIHAN)
    for r, k in enumerate(KELAS, 12):
        tulis(ws, r, 1, k)
        for c, p in enumerate(PILIHAN, 2):
            tulis(ws, r, c, f'=COUNTIFS({K},$A{r},Kunci!$D$2:$D${n},"{p}")')
    return wb


def analisis_kesalahan(d):
    p = pd.read_csv(ROOT / "outputs/utama/prediksi/uji_BART_fine_tune.csv", dtype={"mdr_report_key": str})
    total = len(p)
    p["skor"] = p[[f"p_{k}" for k in KELAS]].max(axis=1)
    p = p[p.label != p.prediksi].merge(d.drop(columns="label"), on="mdr_report_key", validate="one_to_one").sample(frac=1, random_state=SEED)
    n = len(p) + 1
    wb, ws = buku()
    petunjuk(ws, f"Analisis kesalahan BART: {len(p)} dari {total} laporan uji", [
        "Semua laporan di sini diprediksi berbeda dari label pelapor. Di sheet Isi, baca narasinya lalu pilih kelas menurutmu dan tulis alasannya.",
        "Jangan membuka sheet Kunci sebelum selesai. Label pelapor dan prediksi BART ada di sana.",
        "Setelah selesai, sheet Kunci menentukan siapa yang lebih cocok dengan jawabanmu, dan Ringkasan menghitung jumlahnya.",
        "Label data uji tidak diubah. Hasil ini hanya untuk pembahasan, bukan untuk menaikkan skor."],
        [("Injury", "The patient felt heat during the scan and a blister was found on the right arm.", "Ada lepuh setelah pemindaian."),
         ("Ambigu", "The coil cable was damaged and the patient felt a mild warm spot.", "Ada kerusakan alat dan keluhan pasien sekaligus.")])
    lembar_isi(wb, p)

    HASIL = ["Model salah", "Label kemungkinan salah", "Keduanya tidak cocok", "Ambigu", "Informasi kurang"]
    ws = wb.create_sheet("Kunci")
    kepala(ws, 1, ["No", "ID laporan", "Tahun", "Label pelapor", "Prediksi BART", "Skor BART", "Label menurut saya", "Kategori"],
           [6, 13, 8, 16, 16, 11, 20, 26])
    for r, (_, b) in enumerate(p.iterrows(), 2):
        for c, v in enumerate([r - 1, b.mdr_report_key, b.date_received[:4], b.label, b.prediksi], 1):
            tulis(ws, r, c, v)
        tulis(ws, r, 6, round(float(b.skor), 4), format_angka="0.00")
        tulis(ws, r, 7, f'=IF(Isi!D{r}="","",Isi!D{r})')
        tulis(ws, r, 8, f'=IF(G{r}="","",IF(OR(G{r}="Ambigu",G{r}="Informasi kurang"),G{r},IF(G{r}=D{r},"Model salah",'
                        f'IF(G{r}=E{r},"Label kemungkinan salah","Keduanya tidak cocok"))))')
    ws.freeze_panes = "A2"

    ws = wb.create_sheet("Ringkasan")
    kepala(ws, 1, ["Kategori", "Jumlah", "Persen"], [28, 12, 12])
    for r, h in enumerate(HASIL, 2):
        tulis(ws, r, 1, h)
        tulis(ws, r, 2, f"=COUNTIF(Kunci!$H$2:$H${n},A{r})")
        tulis(ws, r, 3, f'=IF($B$7=0,"",B{r}/$B$7)', format_angka="0.0%")
    tulis(ws, 7, 1, "Sudah diisi", tebal=True)
    tulis(ws, 7, 2, "=SUM(B2:B6)", tebal=True)
    tulis(ws, 8, 1, "Belum diisi")
    tulis(ws, 8, 2, f"={n - 1}-B7")
    kepala(ws, 10, ["Label pelapor", "Prediksi BART", "Jumlah"] + HASIL)
    for c in "DEFGH":
        ws.column_dimensions[c].width = 16
    for r, ((a, b), m) in enumerate(p.groupby(["label", "prediksi"]).size().sort_values(ascending=False).items(), 11):
        tulis(ws, r, 1, a)
        tulis(ws, r, 2, b)
        tulis(ws, r, 3, f"=COUNTIFS(Kunci!$D$2:$D${n},$A{r},Kunci!$E$2:$E${n},$B{r})")
        for c, h in enumerate(HASIL, 4):
            tulis(ws, r, c, f'=COUNTIFS(Kunci!$D$2:$D${n},$A{r},Kunci!$E$2:$E${n},$B{r},Kunci!$H$2:$H${n},"{h}")')
    return wb


if __name__ == "__main__":
    nama, fungsi = {"label": ("cek_label_100.xlsx", cek_label), "kesalahan": ("analisis_kesalahan.xlsx", analisis_kesalahan)}[sys.argv[1]]
    out = ROOT / "excel" / nama
    if out.exists() and "--paksa" not in sys.argv:
        sys.exit(f"{out} sudah ada dan mungkin sudah diisi; pakai --paksa untuk menimpa")
    raw = pd.read_csv(ROOT / "data/raw/maude_mri_LNH.csv", dtype=str, keep_default_na=False)[["mdr_report_key", "date_received", "event_text"]]
    data = pd.read_csv(ROOT / "data/processed/data_nb13.csv", dtype=str)[["mdr_report_key", "label"]].merge(raw, on="mdr_report_key", validate="one_to_one")
    out.parent.mkdir(exist_ok=True)
    wb = fungsi(data)
    for ws in wb:
        ws.page_setup.paperSize, ws.page_setup.orientation = 9, "landscape"
        ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
        ws.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
    wb.save(out)
    print("ditulis:", out)
