# Laporan UAS: Klasifikasi Jenis Kejadian Laporan MRI FDA MAUDE

## Aturan utama
Semua edit lewat `script/`, lalu jalankan build. Berkas di `output/` adalah hasil generate; **jangan diedit manual** (akan tertimpa).

```
cd paper/script
set PYTHONIOENCODING=utf-8
py -3.11 build.py            # gambar -> cek -> DOCX -> PDF (Word) -> render PNG
py -3.11 build.py --no-pdf   # DOCX saja
```

Hasil: `output/Laporan_UAS_Klasifikasi_MAUDE_MRI.docx` dan `.pdf` (22 halaman, 17 gambar, 6 tabel, 37 referensi).
Render tiap halaman untuk dicek: `%TEMP%\paper_maude_render\hal_XX.png`.

Dependensi: `pip install -r requirements.txt`. PDF dibuat dengan `docx2pdf` (memakai Microsoft Word); LibreOffice tidak terpasang di laptop ini.

## Peta file (`script/`)
| File | Isi |
|---|---|
| `template/format_uas_fp_paper.docx` | salinan template dosen (format JISEBI, Letter, margin 2,54 cm) |
| `content.py` | **seluruh teks**: judul, penulis, abstrak, bab, tabel, caption. Penanda: `*miring*`, `[kunci]` sitasi, `[@kunci]` sitasi naratif, `G()/T()/E()` nomor gambar/tabel/persamaan otomatis |
| `angka.py` | semua angka dihitung dari `outputs/utama` (tabel, prediksi), `data/processed/data_nb13.csv`, `data/raw/maude_mri_LNH.csv`, dan `excel/terisi/cek_label_100_terisi.xlsx` |
| `figures.py` | `fig01_flowchart` dan `fig02_ciri_leksikal` digambar di sini; gambar lain disalin dari `outputs/utama/gambar` (peta nama di `DARI_NOTEBOOK`) |
| `references.py` | 37 referensi APA 7 (metadata Crossref, dirapikan manual). Pembangkit: `alat/gen_refs.py` + `alat/fix_refs.py` |
| `checks.py` | em dash, `PADANAN_JANGGAL`, gambar hilang, sitasi tak dikenal/tak dirujuk, ≥ 30 referensi, ≤ 5 sebelum 2021, setiap gambar/tabel dirujuk, teks bertumpuk di flowchart, sisa penanda di PDF |
| `build.py` | membuka template, mengisi judul/penulis/abstrak, menghapus isi contoh mulai "Introduction", lalu menambahkan bab |

## Keputusan
- Bahasa Indonesia formal; judul bab tetap seperti template (Introduction ... References), label abstrak Inggris dipertahankan.
- Istilah teknis Inggris dicetak miring (*fine-tuning*, *embedding*, *macro-F1*, ...); nama model dan kelas (BART, Injury) tegak.
- Tanpa em dash (dicek otomatis). Teks sudah melewati audit `ai-paraphrase` (13 Des 2026).
- Visual: gambar notebook + flowchart. **Tanpa pohon masalah** (permintaan pengguna).
- Tabel wajib template "Comparison Method" (No | Method | P | R | F1-Score) = metrik makro pada **data uji**; hasil 5 fold ada di Tabel 4.
- Alasan TF-IDF diturunkan dari karakteristik data (Tabel 2, Gambar 2); BoW sebagai pembanding dengan pengaturan identik.
- Sitasi APA: 1 penulis "Opitz, 2024"; 2 penulis "Wang & Magrabi, 2025" (naratif: "Wang dan Magrabi (2025)"); ≥ 3 "et al.".

## Catatan teknis
- Isian cek label dibaca dari `cek_label_100_terisi.xlsx` sheet `Isi` (sama dengan notebook). `excel/terisi/cek_label_100_gabung.csv` **sudah usang** (7266793 masih Other), jangan dipakai.
- "250 laporan mencapai 256 token" diketik tangan (perlu tokenizer BiomedBERT untuk menghitung ulang).
- Tabel diberi `keep_with_next` di semua baris agar tidak terpotong antarhalaman; tabel panjang bisa meninggalkan ruang kosong di halaman sebelumnya.
- Flowchart ditempatkan setelah subbab 2.1 supaya halaman Methodology tidak kosong.
- `TOKEN` di `build.py`: teks berkurung siku yang bukan kunci (mis. `[isi nama penulis]`) dibiarkan apa adanya.

## Yang masih perlu diisi pengguna
- Nama penulis, nama dosen, dan afiliasi (`PENULIS`, `AFILIASI` di `content.py`).

## Checklist sebelum selesai
1. `build.py` lolos tanpa "CEK GAGAL".
2. Lihat setiap `hal_XX.png`: gambar tidak terpotong, caption menempel pada gambar/tabel, tidak ada judul bab yatim.
3. DOCX dan PDF identik (PDF dikonversi dari DOCX oleh Word).
