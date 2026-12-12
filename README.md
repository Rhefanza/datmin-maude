# UAS Data Mining II: Klasifikasi Otomatis Jenis Insiden Keselamatan MRI dari Narasi Laporan FDA MAUDE

Topik ini menggantikan topik "Pemetaan Paper Data Science" (folder `../UAS DATMIN`, tidak diubah) sejak 18 Nov 2026.
Target: **4 kelas** `event_type` (Injury, Malfunction, Death, Other), sesuai keputusan pengguna 18 Nov 2026.

## Berkas utama (11 Des 2026)
| Path | Isi |
|---|---|
| `notebooks/klasifikasi_maude_mri.ipynb` | **Satu-satunya notebook utama** (versi 2, berisi keluaran run 2): data, EDA, praproses, 12 model + baseline, k-fold, uji beda, post prediction, analisis kesalahan |
| `scripts/build_notebook.py` | Generator notebook utama (menolak menimpa notebook berkeluaran tanpa `--paksa`) |
| `kaggle/run_kaggle_utama.py` | Menjalankan notebook utama di Kaggle (privat): `py -3.11 kaggle/akun2.py run_kaggle_utama.py` |
| `outputs/utama/` | Hasil run 2: `tabel/`, `gambar/`, `prediksi/`, `simpanan/` (run 1 di `outputs/utama_run1/`) |
| `excel/cek_label_100.xlsx` | Pemeriksaan label 100 laporan, **diisi pengguna** |
| `excel/analisis_kesalahan.xlsx` | Semua prediksi BART yang berbeda dari label di data uji, **diisi pengguna** |
| `excel/terisi/` | Isian kelompok (dari Google Sheets) dan gabungannya dengan label pelapor dan prediksi |
| `scripts/buat_excel.py` | Pembuat kedua Excel (menolak menimpa tanpa `--paksa`) |
| `arsip/` | Notebook percobaan lama 01-15. Path `../data` di dalamnya tetap jalan. Generator `build_nb*.py` dan peluncur `run_kaggle_nb*.py` lama masih menulis/membaca di `notebooks/`, jadi pindahkan dulu notebooknya bila ingin dipakai lagi |

### Keputusan notebook utama
- **Gaya:** mengikuti notebook NLP Kelompok L, yaitu hanya judul pendek tanpa sel penjelasan (permintaan pengguna). Alasan metode ditulis di bawah ini, bukan di notebook.
- **Isi (versi 2, 12 Des 2026, keputusan pengguna):** ML klasik hanya **TF-IDF kata dan BoW** × NB/LR/SVM/RF (8 model) sebagai baseline. DL empat tahap: BiomedBERT beku + BiLSTM → Hybrid → **Hybrid + tuning** → BART-large-MNLI fine-tune. BiomedBERT + NB/LR/SVM/RF dibuang (dulu BiomedBERT + LR 0,685 = ML terbaik; laporan harus menyebut ML hanya memakai representasi kata). Augmentasi, fusion, soft voting tidak masuk.
- **Alasan TF-IDF + BoW:** literatur tidak menetapkan salah satu lebih baik; Chen dkk. 2023 menemukan hasilnya bergantung model. TF-IDF karakter (cocok untuk singkatan/salah ketik) sudah diuji di nb14 dan tidak lebih baik (LR 0,653 vs TF-IDF kata 0,679; SVM 0,672 vs 0,664), jadi cukup disebut satu kalimat.
- **Tuning Hybrid:** random search 8 kandidat (kandidat 0 = setelan bawaan: hidden 128, dropout 0,3, lr 1e-3, batch 32) dari ruang hidden {64,128,256}, dropout {0,1;0,3;0,5}, lr {3e-4;1e-3;3e-3}, batch {16,32,64}; kandidat dan epoch (1–10) dipilih di 3 fold dalam setiap fold luar (nested CV), jadi fold validasi dan data uji tidak dipakai memilih. BART tidak dituning (lr 1e-5 dari literatur); ketimpangan ini disebut di laporan.
- **K-fold ditampilkan eksplisit:** tabel macro-F1 per fold semua model (`tabel/macro_f1_per_fold.csv`) dan boxplot `gambar/sebaran_per_fold.png`. Analisis kesalahan BART di akhir notebook (`tabel/kesalahan_uji.csv`).
- **Pembagian data:** memakai pembagian beku yang sama dengan nb13/nb14 (3.070 latih dalam 5 fold, 534 uji). Pembersihan dari data mentah sudah dicek: 3.604 laporan, label dan teks identik dengan `data_nb13.csv`.
- **Model dipilih dengan macro-F1 5 fold.** Data uji hanya dilaporkan.
- **Empat uji beda ditetapkan sebelum run 2:** TF-IDF vs BoW (LR), Hybrid vs BiLSTM, Hybrid + tuning vs Hybrid, BART vs Hybrid + tuning. Bootstrap per grup, uji permutasi, koreksi Holm. (Run 1 memakai BiomedBERT vs TF-IDF (LR) sebagai pasangan kedua.)

| Pilihan | Alasan singkat | Rujukan |
|---|---|---|
| TF-IDF dan BoW dibandingkan | Hasilnya bergantung pada model, jadi perlu diuji | Chen dkk. 2023, 10.1177/21695067231193645 |
| BiomedBERT + BiLSTM/Hybrid | Gabungan BERT dan BiLSTM pernah dipakai pada laporan MAUDE | Li dkk. 2024, 10.3389/fncom.2024.1476164 |
| Fine-tune | BERT fine-tune unggul pada laporan insiden yang sedikit dan timpang | Wang & Magrabi 2025, 10.1136/bmjhci-2024-101146 |
| Cek label manual | Kode `event_type` MAUDE tidak selalu andal | Lalani dkk. 2021, 10.1001/jamainternmed.2021.3942 |
| Kata pembocor dihapus | `injur*`, `serious*`, `harm*`, `malfunction*`, `death` sama dengan nama label atau kalimat template | aturan proyek |

### Hasil pemeriksaan manual (diisi pengguna dan kelompok, 12 Des 2026)
Isian diambil dari Google Sheets pengguna (hanya dibaca) ke `excel/terisi/*_terisi.xlsx`; gabungan dengan label pelapor dan prediksi di `excel/terisi/*_gabung.csv`. Kategori kesalahan dihitung ulang dengan aturan sheet Kunci (sheet Kunci tidak ada di versi Google untuk cek label; kunci diambil dari berkas asli).
- **Cek 100 label:** 98 jelas, 1 Ambigu, 1 Informasi kurang. Cocok dengan pelapor: Injury 91%, Malfunction 76%, Death 89%, **Other 8%** (21 dari 25 Other dinilai Injury, hampir semua luka bakar/lepuh). Cocok mentah 65%, **tertimbang jumlah kelas 79%**, Cohen's kappa 0,50 (sedang).
- BART (prediksi dari fold yang tidak melatih laporan itu) setuju dengan pelapor 79% tetapi dengan kelompok 72%; macro-F1 0,78 vs pelapor, 0,60 vs kelompok. Dari 34 laporan yang labelnya diperdebatkan, BART ikut pelapor 18, ikut kelompok 12. BART meniru kebiasaan pelapor (luka bakar → Other), sejalan dengan SHAP.
- **67 kesalahan BART:** label kemungkinan salah 32 (48%), model salah 22 (33%), keduanya tidak cocok 9, ambigu 2, informasi kurang 2. Kesalahan model terbanyak: laporan Injury luka bakar diprediksi Other/Malfunction. Median keyakinan pada "label kemungkinan salah" 0,92, pada "model salah" 0,83.
- Tiga laporan muncul di kedua Excel dan dinilai sama (konsisten).
- **Masuk notebook (13 Des 2026):** bagian `## Pemeriksaan Label Manual` (7 sel) setelah Analisis Kesalahan: tabel silang, % cocok + kappa, gambar `cek_label_manual.png`, BART/TF-IDF+LR vs pelapor vs manual, kategori kesalahan + gambar `kategori_kesalahan.png`, akurasi uji bila label kemungkinan salah dihitung benar (0,875 → 0,934, batas atas kasar). Tabel: `cek_label_manual.csv`, `model_vs_label_manual.csv`, `kategori_kesalahan.csv`. Sel baru dijalankan di laptop dengan prediksi tersimpan (tanpa Kaggle) lalu dipasang ke notebook run 2; notebook identik dengan generator. Peluncur Kaggle kini menyertakan `excel/terisi/*_terisi.xlsx` di dataset.
- 7266793 (pendamping pasien meninggal karena tabung oksigen tertarik magnet) semula dinilai Other karena petunjuk Excel menulis "pasien meninggal"; kelompok menggantinya menjadi **Death** (13 Des 2026) karena definisi FDA tidak terbatas pada pasien. Angka di atas sudah memakai isian terbaru; isian lama dicadangkan di scratchpad sesi.

### Hasil run 2 (12 Des 2026, T4, ±1,5 jam setelah antre ±3,5 jam) — `outputs/utama/`, keluaran ada di notebook utama
| Model | macro-F1 5 fold | macro-F1 uji | Akurasi uji |
|---|---|---|---|
| BART fine-tune | **0,790** ± 0,034 | 0,748 | 0,875 |
| BiomedBERT + Hybrid + tuning | 0,750 ± 0,059 | 0,675 | 0,820 |
| BiomedBERT + Hybrid | 0,748 ± 0,048 | 0,635 | 0,837 |
| BiomedBERT + BiLSTM | 0,704 ± 0,064 | 0,716 | 0,852 |
| TF-IDF + LR (terbaik di ML) | 0,679 ± 0,032 | 0,614 | 0,848 |
| BoW + SVM (terbaik di BoW) | 0,644 ± 0,072 | 0,594 | 0,835 |
| Mayoritas | 0,185 | 0,195 | 0,639 |

- Angka ML, BiLSTM, dan Hybrid bawaan sama persis dengan run 1 (cek bahwa perubahan kode tidak merusak). BART bergeser 0,795 → 0,790 karena GPU tidak deterministik.
- **Tuning:** kandidat 5 (hidden 128, dropout 0,1, lr 3e-3, batch 32) terpilih di **semua** 6 pemilihan (skor fold dalam rata-rata 0,739 vs bawaan 0,699), tetapi pada fold luar Hybrid + tuning tidak berbeda dari Hybrid (+0,002, p = 0,92). Kandidat 5 ada di ujung ruang (lr tertinggi, dropout terendah); laporan menyebut ini dan bahwa fold dalam (2/3 data) memberi skor lebih rendah daripada fold luar.
- Uji beda (Holm): Hybrid > BiLSTM (+0,044), BART > Hybrid + tuning (+0,041), TF-IDF > BoW pada LR (+0,056), ketiganya p_holm = 0,019. Hybrid + tuning vs Hybrid tidak berbeda.
- F1 BART per kelas (5 fold): Injury 0,90; Malfunction 0,88; Death 0,81; Other 0,56. F1 Other per periode: 0,63 / 0,13 / 0,19.
- SHAP BART: kata teratas Other tetap burn/blister(s). Hapus 5 kata SHAP teratas menurunkan skor 2,31; acak 0,10.
- Kesalahan BART di data uji: 67 dari 534 (12,5%); terbanyak Malfunction→Injury 16, Injury→Other 12, Other→Injury 12, Injury→Malfunction 11. Median keyakinan prediksi salah ±0,90, jadi model sering salah dengan yakin.
- **Wordcloud memakai warna bawaan WordCloud (viridis, warna-warni), permintaan pengguna 12 Des 2026.** Hanya sel dan gambar wordcloud di notebook dan `outputs/utama/gambar/wordcloud.png` yang diganti dengan versi laptop (kata dan ukurannya sama, hanya warna). Generator sudah diubah.
- `excel/analisis_kesalahan.xlsx` dibuat ulang dari run 2 (67 baris; versi run 1 dicadangkan di scratchpad sesi). Notebook berkeluaran diambil lewat kernel penyalin yang sama; keluaran stderr/widget (bar progres) dihapus, kode identik dengan generator.

### Hasil run 1 (11 Des 2026, T4, 1,5 jam GPU) — diarsipkan di `outputs/utama_run1/` (termasuk notebook berkeluarannya)
| Model | macro-F1 5 fold | macro-F1 uji | Akurasi uji |
|---|---|---|---|
| BART fine-tune | **0,795** ± 0,030 | 0,751 | 0,875 |
| BiomedBERT + Hybrid | 0,748 ± 0,048 | 0,635 | 0,837 |
| BiomedBERT + BiLSTM | 0,704 ± 0,064 | 0,716 | 0,852 |
| BiomedBERT + LR | 0,685 ± 0,059 | 0,657 | 0,792 |
| TF-IDF + LR | 0,679 ± 0,032 | 0,614 | 0,848 |
| BoW + SVM (terbaik di BoW) | 0,644 ± 0,072 | 0,594 | 0,835 |
| Mayoritas | 0,185 | 0,195 | 0,639 |

- Tabel 15 model lengkap: `outputs/utama/tabel/perbandingan_model.csv`. Percobaan lama memberi BART 0,790 / 0,757; selisihnya kecil.
- Uji beda (Holm): BART > Hybrid (+0,047), Hybrid > BiLSTM (+0,044), TF-IDF > BoW pada LR (+0,056), ketiganya p = 0,018. BiomedBERT vs TF-IDF pada LR tidak berbeda (p = 0,852).
- F1 BART per kelas (5 fold): Injury 0,90; Malfunction 0,88; Death 0,83 (n=30); Other 0,56. F1 Other 0,62 sampai 2010, lalu 0,16 dan 0,20 (n=23 dan 11).
- SHAP BART: kata teratas kelas Other adalah burn/blister, yaitu kata cedera. Hapus 5 kata SHAP teratas menurunkan skor 2,32, hapus 5 kata acak 0,18.
- Data uji hanya punya 6 Death, jadi macro-F1 uji sangat peka terhadap satu-dua laporan.
- **Wordcloud diperbaiki setelah run** (`min_word_length=2`): run 1 menampilkan huruf lepas "s" dan "b" dari `patient's` dan `(b)(4)`. Hanya sel dan gambar wordcloud yang berubah; model tidak terpengaruh. Gambar di `outputs/utama/gambar/wordcloud.png` dibuat ulang di laptop.
- **(Run 1) Notebook berkeluaran run 1 ada di `outputs/utama_run1/`.** `kaggle kernels pull` hanya memberi versi kosong, jadi `__notebook__.ipynb` diambil lewat kernel privat `amzakarizi/salin-keluaran-maude-mri` (CPU, memakai kernel utama sebagai `kernel_sources`). Hanya kode dan gambar sel wordcloud yang diganti dengan versi laptop. Cadangkan sebelum membangun ulang.
- Gambar BART dari angka lama dipindah ke `arsip/visual_bart_lama/`; pakai `outputs/utama/gambar/`.

## Peta folder (percobaan lama)
| Path | Isi |
|---|---|
| `src/unduh.py` | Unduh data openFDA (kode produk `LNH`), 500 laporan per permintaan |
| `src/util.py` | Path, daftar kelas, pembersih teks + pola kata pembocor, `bar_labels()`, fungsi skor |
| `scripts/build_nb.py` | Generator semua notebook (**menimpa notebook beserta keluarannya**) |
| `arsip/01_data` | Sebaran kelas, panjang narasi, kelas per periode, contoh narasi |
| `arsip/02_pembersihan` | Filter, buang duplikat persis/mirip, kata pembocor, pembagian 5 fold |
| `arsip/03_klasik` | 5 metode TF-IDF, skenario pembersihan A/B/C, kata pembeda |
| `kaggle/maude_gpu.py` | Kernel Kaggle GPU: embedding 3 model, zero-shot BART-MNLI, fine-tune DistilBERT 5 fold |
| `kaggle/akun2.py` | Menjalankan `run_kaggle*.py` atau CLI kaggle dengan akun Kaggle kedua (kredensial di `C:/Users/user/.kaggle2/`) |
| `kaggle/run_kaggle.py` | Unggah dataset privat + push kernel privat, tunggu, unduh keluaran ke `outputs/cache/` |
| `arsip/04_pretrained` | Memuat kode kernel + hasil Kaggle; LR di atas embedding; nilai zero-shot & fine-tune |
| `arsip/05_analisis` | Tabel perbandingan, McNemar, confusion matrix, Death, Other, kandidat salah label |
| `src/tvt.py` | Split train/val/test 70/15/15 per grup (StratifiedGroupKFold 20 lipatan: 14/3/3) |
| `kaggle/maude_aug_gpu.py`, `kaggle/run_kaggle_aug.py` | Kernel Kaggle GPU: back-translation train (Death & Other; de, fr), embedding teks augmentasi, DistilBERT 3 skenario dengan early stopping val → `outputs/cache_aug/` |
| `arsip/06_split_augmentasi` | Split train/val/test, hasil back-translation, contoh, kemiripan dengan teks asli |
| `arsip/07_eksperimen_tvt` | 9 metode terlatih × 3 skenario (tanpa_aug, aug_de, aug_de_fr) + zero-shot; hiperparameter & skenario dipilih val, dinilai di test; McNemar |
| `scripts/build_nb08.py`, `arsip/08_eksperimen_lengkap` | Notebook mandiri untuk Kaggle: cleaning, EDA, praproses, split, augmentasi, 5 keluarga model × 6 skenario, confusion matrix, analisis kesalahan (**menimpa notebook saat dibangun**) |
| `kaggle/run_kaggle_nb08.py`, `outputs/nb08/` | Unggah data mentah + push kernel notebook GPU, tunggu, unduh keluaran |
| `scripts/build_nb09.py`, `arsip/09_audit_label_metadata`, `outputs/nb09/` | Audit label dan diagnostik metadata dari jsonl (CPU, ±2 menit). Menimpa notebook saat dibangun; jalankan ulang dengan nbconvert. |
| `docs/dasar_paper_metode.md` | Peta metode ↔ paper (DOI sudah dicek) |
| `src/bahaya.py`, `data/bahaya/gold_ids.csv` | (DITUNDA) taksonomi jenis bahaya Lee 2026 + label lemah; gold set 300 laporan dikunci (seed 2026) |
| `data/raw/` | `maude_LNH_raw.jsonl` (semua field), `maude_mri_LNH.csv` (kolom ringkas) |
| `data/processed/` | `set_A_dedup_persis.csv`, `data_eksperimen.csv` (dengan `grup` & `fold`), `set_4kelas_bersih.csv` |
| `outputs/predictions/` | Prediksi out-of-fold per metode |
| `outputs/tables/`, `outputs/figures/` | Tabel dan gambar hasil |
| `outputs/cache/` | Embedding, skor zero-shot, prediksi per fold fine-tune (agar jalan ulang cepat) |

## Cara menjalankan ulang
```
set PYTHONIOENCODING=utf-8
python scripts/build_nb.py 05          # hanya bila kode notebook diubah (menimpa keluaran!)
cd notebooks
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 05_analisis.ipynb
```
Urutan: 01 → 02 → 03 → (Kaggle: `python kaggle/run_kaggle.py --username mdevian`) → 04 → 05. Bila `data_eksperimen.csv` berubah, Kaggle wajib dijalankan ulang.

## Keputusan
0. **(19 Nov 2026) Target tetap hanya `event_type`.** Target kedua `patient` (jenis bahaya dari `patient_problems` atau keparahan outcome) dipertimbangkan lalu tidak dipakai. Field pasien tidak boleh jadi fitur: outcome `Death` cocok dengan `event_type = Death` pada 36/37 laporan, dan ±1.800 Malfunction berkode *No Clinical Signs*. **Rujukan hanya paper terbit 2021 ke atas** (permintaan pengguna). Acuan utama: Li dkk. 2026 (*npj Digit Med* 9:221; GPT-4.1 mengode ulang event_type MAUDE), Lin dkk. 2025 (*Laryngoscope Investig Otolaryngol* 10:e70073), Lalani dkk. 2021. Pesaing terdekat yang belum dibaca: "semi-automated NLP pipeline ... MRI safety incidents ... MAUDE 2018–2024" (*J Anal Sci Technol* 2026, doi 10.1186/s40543-026-00559-8).
0b. **(19 Nov 2026) Tanpa augmentasi teks.** Skema utama = `tanpa_aug` (bobot kelas saja). Hasil back-translation di notebook 06/07 dibiarkan sebagai arsip, bukan hasil utama. Alasan: paper MAUDE ≥2021 tidak ada yang memakai augmentasi teks (Li dkk. 2024 da Vinci; Luschi dkk. 2023; MADE 2026); BT berisiko mengubah arti ("patient expired" → "the patient left"). Konsekuensi: DistilBERT test macro-F1 0,687 (tanpa_aug), bukan 0,759 (aug_de). Pembanding terdekat: Li dkk. 2024 (*Front Comput Neurosci*, PMC11682881) — 4.568 laporan da Vinci, `event_type` digabung jadi biner bahaya/tanpa bahaya, split acak 70/30, micro-F1 0,90.
1. **Data** diunduh ulang dari openFDA pada 18 Nov 2026 (data openFDA per 11 Nov 2026): 4.833 laporan, distribusi sama dengan draf pengguna.
2. **X = `event_text`** (*Description of Event or Problem*). *Additional Manufacturer Narrative* dan `patient_outcome` tidak dipakai (ditulis setelah investigasi / hampir sama dengan label).
3. **4 kelas**; label kosong (89) dibuang. Narasi < 10 kata dibuang.
4. **Duplikat mirip**: TF-IDF (uni+bigram) cosine ≥ 0,9; dalam kelas yang sama, dipertahankan laporan paling awal. Hasil berbeda dari draf awal (Malfunction 1.082 vs 854) karena vektorisasi dan aturan greedy berbeda; angka di sini yang berlaku.
5. **Grup kemiripan lintas kelas** (komponen terhubung graf cosine ≥ 0,9) dipakai sebagai grup pada `StratifiedGroupKFold`, agar laporan kembar tidak terpisah ke data latih dan data uji.
6. **Evaluasi 5-fold, bukan split 80/20**, karena Death hanya 36 laporan (±7 per fold). Metrik utama macro-F1 (mean ± std antarfold); recall Death ditampilkan.
7. **Kata pembocor dihapus**: `injur*`, `serious*`, `harm*`, `malfunction*`, `death(s)`. Kata kejadian (`died`, `expired`, `passed away`, `burn`) **dipertahankan**.
8. **Ketidakseimbangan kelas**: `class_weight="balanced"` dan cross-entropy berbobot untuk fine-tune; tanpa oversampling sintetis.
9. **Naive Bayes** memakai ComplementNB (varian NB yang lebih tahan kelas tidak seimbang).
10. Signifikansi: **uji McNemar** metode terbaik vs yang lain, koreksi Holm.
11. **Model transformer dijalankan di Kaggle GPU, bukan di laptop** (permintaan pengguna 18 Nov 2026). Model yang sempat terunduh ke cache Hugging Face lokal (MiniLM, PubMedBERT, BioClinicalBERT) sudah dihapus. Dataset `mdevian/maude-mri-4kelas` dan kernel `mdevian/maude-mri-4-kelas-gpu` dibuat **privat**. Ulangi dengan `python kaggle/run_kaggle.py --username mdevian` (±20 menit di GPU T4 + antrean); `--hanya-unduh` untuk memantau kernel yang sudah berjalan.

## Temuan penting saat eksplorasi
- **Kelas Other adalah artefak pengodean lama**: 319 dari 389 laporan Other diterima s.d. 2010, lalu praktis hilang. Isinya mirip cedera ("burn" di 64% laporan Other). Kata pembeda Other menurut LR: `pt`, `mr`, `form`, `filed notification`, yaitu gaya penulisan laporan lama, bukan jenis kejadian.
- **Template Philips QBC seal**: grup kemiripan terbesar berisi 230 laporan Malfunction. Lonjakan 2025 (1.279 laporan) didominasi template ini.
- **"serious injury"** ada di 48,5% Malfunction vs 5,4% Injury (setelah buang duplikat persis): kalimat template pabrikan.

## Hasil
Data bersih: **3.604 laporan** (Injury 2.144, Malfunction 1.082, Other 342, Death 36). 5-fold, macro-F1 rata-rata ± std:

| Metode | Jenis | Macro-F1 | F1 Inj | F1 Mal | F1 Death | F1 Other | Recall Death | Waktu |
|---|---|---|---|---|---|---|---|---|
| TF-IDF karakter + SVM | Klasik | **0,669 ± 0,034** | 0,89 | 0,86 | 0,42 | 0,52 | 0,31 | 9 dtk (CPU) |
| TF-IDF kata + LR | Klasik | 0,667 ± 0,057 | 0,89 | 0,86 | 0,41 | 0,53 | 0,28 | 4 dtk |
| TF-IDF kata + SVM | Klasik | 0,655 ± 0,037 | 0,89 | 0,86 | 0,36 | 0,52 | 0,22 | 2 dtk |
| PubMedBERT + LR | Embedding | 0,652 ± 0,023 | 0,85 | 0,84 | 0,44 | 0,48 | 0,47 | 30 dtk (T4) |
| MiniLM + LR | Embedding | 0,633 ± 0,022 | 0,82 | 0,81 | 0,49 | 0,42 | 0,58 | 10 dtk (T4) |
| BioClinicalBERT + LR | Embedding | 0,632 ± 0,025 | 0,84 | 0,82 | 0,40 | 0,47 | 0,44 | 32 dtk (T4) |
| DistilBERT fine-tuning | Fine-tuning | 0,609 ± 0,093 | 0,88 | 0,86 | 0,24 | 0,54 | 0,14 | 7,3 mnt (T4) |
| TF-IDF kata + Naive Bayes | Klasik | 0,597 ± 0,047 | 0,88 | 0,84 | 0,27 | 0,42 | 0,17 | 2 dtk |
| TF-IDF kata + Random Forest | Klasik | 0,580 ± 0,052 | 0,88 | 0,83 | 0,11 | 0,51 | 0,06 | 9 dtk |
| BART-MNLI zero-shot | Zero-shot | 0,478 ± 0,034 | 0,76 | 0,28 | **0,83** | 0,06 | **0,75** | 10,4 mnt (T4) |

- Skenario pembersihan (LR): A 0,702 → B 0,696 → C 0,667; SVM: 0,698 → 0,685 → 0,655. NB datar (±0,597).
- McNemar (akurasi, Holm): char-SVM tidak berbeda bermakna dari LR, SVM kata, DistilBERT, NB, RF; bermakna lebih baik dari ketiga embedding dan zero-shot. McNemar menguji akurasi (didominasi Injury), jadi bukan pengganti macro-F1.
- Death: 6/36 tidak tertangkap metode mana pun; 4 di antaranya tidak menyebut kematian di narasi.
- 25 kandidat salah label (16 Other, 9 Malfunction) di `outputs/tables/kandidat_salah_label.csv`. Ini **pembacaan model**, belum ditelaah manusia.

### Skema kedua: train/val/test + augmentasi (permintaan pengguna 18 Nov 2026)
Split 70/15/15 per grup: train 2.530 (Death 24, Other 240), val 537, test 537 (masing-masing Death 6, Other 51). Augmentasi **hanya train**, kelas Death & Other, back-translation MarianMT en→de→en dan en→fr→en (528 teks; kata pembocor dihapus ulang setelah terjemahan). Hiperparameter, epoch DistilBERT, dan skenario dipilih dengan val; test dinilai sekali.

| Metode | Test macro-F1 tanpa_aug | aug_de | aug_de_fr | Skenario pilihan val |
|---|---|---|---|---|
| **DistilBERT fine-tuning** | 0,687 | **0,759** | 0,694 | aug_de (McNemar p ≈ 0,001; F1 Death 0,40 → 0,57) |
| TF-IDF karakter + SVM | 0,682 | 0,669 | 0,684 | tanpa_aug |
| PubMedBERT + LR | 0,681 | 0,666 | 0,631 | aug_de (test turun) |
| TF-IDF kata + LR | 0,564 | 0,654 | 0,647 | aug_de (p ≈ 0,60) |
| BioClinicalBERT + LR | 0,602 | 0,609 | 0,616 | aug_de_fr |
| MiniLM + LR | 0,608 | 0,612 | 0,578 | aug_de_fr (test turun) |
| TF-IDF kata + SVM / RF / NB | 0,560 / 0,554 / 0,520 | ±0,01–0,02 | ±0,01–0,02 | — |
| BART-MNLI zero-shot | 0,487 | (tidak dilatih) | | — |

- Augmentasi paling berguna untuk **fine-tuning**; untuk TF-IDF kecil dan tidak konsisten. Satu bahasa (de) lebih baik daripada dua.
- **Risiko arti berubah**: "patient expired" → (de) "the patient left". 121/528 teks augmentasi memunculkan lagi kata pembocor (dihapus).
- Keterbatasan: satu split, Death hanya 6 di val/test → angka Death sangat sensitif. 5-fold tetap pembanding utama.
- Kaggle: dataset `mdevian/maude-mri-tvt`, kernel `mdevian/maude-mri-tvt-aug-gpu` (privat), ±12 menit GPU T4.

### Notebook 08: eksperimen lengkap train/val/test di Kaggle (permintaan pengguna 23 Nov 2026)
`scripts/build_nb08.py` → `arsip/08_eksperimen_lengkap.ipynb` (62 sel, mandiri: membaca data mentah). Dijalankan di Kaggle: `python kaggle/run_kaggle_nb08.py --username mdevian` (dataset privat `mdevian/maude-mri-lnh-mentah`, kernel notebook privat `mdevian/maude-mri-nb08-eksperimen-lengkap`, GPU + internet). Keluaran diunduh ke `outputs/nb08/` (`tables/`, `figures/`, `predictions/`, `run_info.json`). Uji kilat lokal: `NB08_SMOKE=1` (subset 228 laporan, model mini `hf-internal-testing/*`, 1 epoch); lolos 23 Nov 2026 dan cleaning-nya mereproduksi 3.604 laporan / 3.503 grup / 2 grup multi-kelas.
- Alur: cleaning → EDA (5 pertanyaan + tabel keputusan) → praproses (`text_clean`, `text_tf`) → split 70/15/15 per grup (fungsi sama dengan `src/tvt.py`) → back-translation en→de→en (train saja, Death & Other) → 6 skenario per model.
- **6 skenario = penanganan ketidakseimbangan {tanpa, bobot, resample} × augmentasi {tanpa_aug, aug_bt}.** Resample = **SMOTE** untuk ML (vektor TF-IDF), **ROS** (sampler seimbang, panjang epoch tetap) untuk model neural, karena SMOTE menginterpolasi vektor dan tidak bermakna untuk urutan indeks token. Perbandingan augmentasi ini atas permintaan pengguna; keputusan 0b (hasil utama tanpa augmentasi) ditinjau ulang setelah hasil keluar.
- **Keluarga model** (definisi "hybrid" mengikuti contoh pengguna sebelumnya, IndoBERT/SciBERT + BiLSTM): ML = TF-IDF + NB/LR/SVM/RF dan TF-IDF karakter + SVM; DL = BiLSTM dari nol; DL hybrid = BiomedBERT (fine-tune) + BiLSTM + attention + [CLS]; DL hybrid + HP = pencarian acak 8 percobaan (lr encoder, lr kepala, dropout, unit BiLSTM, batch) pada skenario hybrid terbaik menurut val; BART-large-MNLI **di-fine-tune** sebagai 4 kelas (kepala MNLI diganti), bukan zero-shot.
- Pemilihan epoch/skenario/hiperparameter dengan macro-F1 val; test dilaporkan untuk semua run tetapi tidak dipakai memilih. McNemar eksak + Holm (model terbaik vs terbaik keluarga lain). Analisis kesalahan berbasis aturan yang bisa diperiksa (8 alasan) + kandidat salah label (keyakinan ≥ 0,90).
- **Hasil (Kaggle T4, selesai 23 Nov 2026, ±2 jam; BART ±63 menit).** Split train/val/test = 2.536/534/534 (Death 26/4/6), aug = 292 teks. Terbaik per keluarga (macro-F1 test / akurasi / F1 Death):
  - ML SVM+SMOTE: 0,606 / 0,839 / 0,286
  - BiLSTM ROS+aug: 0,583 / 0,824 / 0,182
  - Hybrid bobot+aug: 0,669 / 0,843 / 0,533
  - Hybrid+HP: 0,662 / 0,852 / 0,500
  - **BART fine-tune ROS+aug: 0,722 / 0,856 / 0,727**

  McNemar-Holm: BART tidak berbeda bermakna dari model mana pun (p_holm ≥ 0,185). Rata-rata efek: resample ≈ bobot > tanpa. Augmentasi membantu ML, DL, dan hybrid sedikit, tetapi **menurunkan rata-rata BART** (0,734 → 0,709). Karena itu keputusan 0b (hasil utama tanpa augmentasi) tetap dapat dipertahankan; aug ditulis sebagai perbandingan. Other adalah kelas tersulit (F1 0,40; 15/37 tertukar ke Injury). HP tuning tidak menaikkan test (0,669 → 0,662) walau val naik, tanda val kecil (4 Death) mudah overfit saat seleksi.
- **Push ke GitHub `Rhefanza/datmin-maude` (commit a973d20, 23 Nov 2026, atas permintaan pengguna):**
  - tambah `arsip/01_cleaning_eda.ipynb` (notebook cleaning pengguna + fallback `data/raw` + sel yang menghitung dan meng-assert angka Temuan);
  - perbaiki `02` (baca `data/interim/data_bersih.csv`, assert 0 grup menyeberang split temporal; `data_eksperimen.csv` hasil jalan ulang identik);
  - tambah `08`, `outputs/nb08/` (tanpa log), `data/raw`, README, dan `.gitignore`.
  - Notebook 08 di repo tanpa keluaran sel; hasilnya ada di `outputs/nb08/`.
- **Keputusan 23 Nov 2026 (pengguna):**
  - Notebook 03 milik teman di repo (zahwamayr36) dibiarkan apa adanya. Laporan memakai hasil notebook 08 kita.
  - Hasil cek notebook 03: logikanya benar, tetapi bergantung pada Colab, satu baris tabel tercatat dua kali, BiomedBERT hanya 3 epoch, dan tabel telaah masih kosong.
- **Diskusi Claude–Codex, 23 Nov 2026** ([`D:\claude\diskusi bro 1 dan bro 2\2026-11-23-insight-lanjut-maude-kolom-tambahan.md`](../../../../claude/diskusi%20bro%201%20dan%20bro%202/2026-11-23-insight-lanjut-maude-kolom-tambahan.md)):
  - `patient_outcome` hanya dipakai untuk audit label, bukan sebagai fitur. Alasannya, outcome Death muncul pada 35/36 laporan Death dan tidak pernah di kelas lain.
  - Kolom terstruktur (flag, `patient_problems`, `product_problems`) juga tidak dijadikan fitur.
  - **Split Kaggle berbeda dengan split lokal.** Split lokal identik dengan `data/processed/split_tvt.csv`, sedangkan test Kaggle hanya beririsan 92/534 dengannya. Jadi pernyataan "fungsi sama dengan `src/tvt.py`" berlaku untuk kodenya, tetapi partisinya bisa berbeda antar-lingkungan.
  - Test Kaggle tetap utuh per grup (0 grup menyeberang), sehingga skor 0,722 tetap sah untuk partisi historisnya. Train/val Kaggle tidak bisa dipulihkan dari keluarannya.
  - Rencana lanjutan:
    - **P0:** simpan manifest split dan versi pustaka di notebook 08.
    - **P1–P2:** notebook baru `09_audit_label_metadata` untuk audit label dan diagnostik metadata.
    - **P3 (opsional):** kontrol positif kebocoran.
- **P0 selesai (23 Nov 2026).**
  - `outputs/nb08/tables/05_manifest_test.csv` berisi 534 ID test Kaggle historis.
  - `build_nb08.py` kini membaca `split_nb08_beku.csv` bila file itu ada, lalu meng-assert bahwa tidak ada grup yang menyeberang. Setiap run menyimpan `05_manifest_split.csv` dan mencatat versi pustaka di `run_info.json`.
  - Notebook sudah dibangun ulang (cadangan lama ada di scratchpad). Kedua jalur sudah diuji lokal: hitung ulang dan split beku.
  - Run Kaggle tidak diulang, karena test historis terbukti utuh per grup.
- **P1–P3 selesai: notebook 09 audit label dan metadata.** Semua hasil ada di `outputs/nb09/tables/`.
  - **Inkonsistensi kode pelapor:**
    - 68/1.082 Malfunction punya kode luka bakar (definisi ketat; 89 dengan definisi longgar);
    - 41/2.144 Injury hanya berkode tanpa dampak;
    - 35 laporan non-Death menyebut kematian di narasi;
    - 1 laporan Death tanpa outcome Death.
  - **Kesalahan notebook 08:** kode luka bakar muncul pada 7/19 Malfunction yang diprediksi Injury, dibanding 3/124 yang diprediksi benar (Fisher p = 2,3e-05).
  - **Kelas Other:** recall test 0,48 untuk laporan sampai 2010, dan 0 setelahnya.
  - **Metadata:**
    - enam metadata mendapat macro-F1 0,409 (5-fold) dan 0,428 (temporal), jauh di bawah narasi (0,667 / 0,567);
    - era saja turun dari 0,335 ke 0,164 pada evaluasi temporal;
    - indikator kolom kosong saja mendapat 0,429.
    - Angka ini berbeda dengan angka Codex di diskusi (0,459 / 0,221) karena definisi kolom berbeda. Notebook memakai nilai yang sudah dibersihkan (umur dikelompokkan, nilai NA/UNKNOWN/I dianggap kosong). Kesimpulannya tetap sama: metadata tidak dijadikan fitur.
  - **Kontrol positif kebocoran:** narasi 0,667 → narasi + outcome 0,846, dan Death benar 10/36 → 35/36. Kenaikan ini **bukan** skor resmi.
  - **Narasi analisis kesalahan dalam bahasa Indonesia (permintaan pengguna 23 Nov 2026):**
    - 237 narasi diterjemahkan oleh Claude, tanpa model terjemahan, karena bobot NLLB/opus-mt tidak ada di cache dan pengguna memilih tidak mengunduh.
    - Hasilnya disimpan di `data/processed/terjemahan_narasi_id.csv`, dengan kolom `teks_en`, `narasi_id`, dan keterangan "belum ditelaah manusia".
    - Notebook 09 menambahkan kolom `narasi_id` ke `09_telaah_buta.csv` dan membuat `09_prediksi_salah_nb08_id.csv` (77 kesalahan notebook 08).
    - File yang dibuka di Excel disimpan dalam UTF-8 dengan BOM.
    - Teks Inggris tetap menjadi acuan.
  - **Telaah buta:** 152 kandidat + 21 kontrol di `09_telaah_buta.csv`. Prediksi dan alasan terpilihnya disimpan di `09_telaah_kunci.csv`. Kolom `keputusan` harus diisi pengguna.
- **Dasar paper setiap metode:** lihat `docs/dasar_paper_metode.md`.
  - Isinya: metode ↔ paper (DOI sudah dicek di Crossref), status sama/modifikasi/data proyek, dan tingkat verifikasi.
  - Rujukan ≥2021. Satu-satunya pengecualian adalah paper asal model BART (2020) dan pendekatan entailment (2019).
  - Celah yang masih terbuka: AdamW/warmup/early stopping belum punya rujukan, dan ambang 10 kata serta cosine 0,9 hanya berdasar data proyek.

### Notebook 10: DistilBERT & BART sebagai embedding, fusion, soft voting (permintaan pengguna 25 Nov 2026)
`scripts/build_nb10.py` → `data/processed/data_nb10.csv` dan `arsip/10_embedding_fusion.ipynb`. **Selesai di Kaggle 26 Nov 2026 (±95 menit GPU; BART fine-tune 46 menit), tanpa uji smoke.** Hasil di `outputs/nb10/`; notebook lokal tanpa keluaran sel. Run penuh (GPU, unggah dataset privat, perlu izin): `python kaggle/run_kaggle_nb10.py --username mdevian` → `outputs/nb10/`.
- 7 kombinasi: {DistilBERT, BART, gabungan keduanya} beku × {LR, RF}; soft voting DistilBERT + BART fine-tune. Dua fine-tune tunggal = pembanding.
- Test = 534 ID manifest nb08; 3.070 sisanya 5 fold per grup (6 Death per fold), **dibekukan di CSV** karena partisi nb08 berbeda antar-lingkungan. Kombinasi dipilih dengan CV, bukan test. Probabilitas BART nb08 tidak dipakai ulang (train/val-nya tidak bisa dipulihkan).
- Bobot kelas, tanpa augmentasi (0b); LR/RF disetel nested per grup; epoch fine-tune tetap (DistilBERT 4, BART 3).
- **Hasil (CV 5 fold macro-F1 ± std / test macro-F1 / F1 Death test):** soft voting 0,792 ± 0,031 / 0,752 / 0,727 (terbaik CV); BART fine-tune 0,790 / 0,757 / 0,727; DistilBERT fine-tune 0,758 / 0,692 / 0,545; fusion+LR 0,686 / 0,717 / 0,714; BART+LR 0,672 / 0,657; DistilBERT+LR 0,634 / 0,652; ketiga RF 0,515–0,551 dengan **F1 Death 0** (CV dan test).
  - Soft voting ≈ BART saja (McNemar p_holm = 1,0); voting hanya menambah 0,002. Fine-tune ≫ embedding beku; LR ≫ RF; fusion menambah 0,014 atas BART+LR.
  - **Tambahan 26 Nov 2026 (CPU lokal, permintaan pengguna): fusion BiomedBERT (embedding nb04) + BART (embedding nb10) + LR**, protokol sama dengan nb10 → `outputs/nb10/tables/09_fusion_biomedbert_bart.csv`. CV 0,679 ± 0,070 (BiomedBERT+LR 0,666; BART+LR 0,655 pada run yang sama); test 0,710. Δ vs BART+LR +0,025 (4/5 fold) tetapi CI95 bootstrap grup [−0,010; +0,061] → **tidak lolos** aturan; vs fusion DistilBERT+BART nb10 Δ −0,007. Tetap jauh di bawah BART fine-tune (0,790).
  - Jebakan: BART+LR yang sama memberi 0,655 di lokal (sklearn 1.8) vs 0,672 di Kaggle (sklearn 1.6.1); pilihan `C` dalam CV berbeda. Bandingkan hanya dalam satu lingkungan.
  - Test 534 sudah dilihat di nb08, jadi skor test = laporan. Selisih dengan nb08 (0,722) tercampur oleh data latih lebih besar dan penanganan berbeda.
- Jebakan: `D:\kaggle\working` ada di laptop, jadi deteksi Kaggle memakai `KAGGLE_KERNEL_RUN_TYPE`, bukan keberadaan folder.

### Notebook 11: BART fine-tune 4 vs 10 epoch (diskusi Claude–Codex 26 Nov 2026)
`scripts/build_nb11.py` → `arsip/11_bart_epoch.ipynb`; run: `python kaggle/run_kaggle_nb11.py --username mdevian`. **Selesai di Kaggle 26 Nov 2026 (K4 ±50 menit, K10 ±128 menit GPU), tanpa uji smoke.** Hasil di `outputs/nb11/`; notebook lokal tanpa keluaran sel.
- Hanya dev (3.070, 5 fold beku nb10); test 534 tidak disentuh. Pembanding: OOF BART 3 epoch nb10 (CV 0,790). Aturan lolos dikunci sebelum run (Δ ≥ +0,020, ≥4/5 fold naik, batas bawah CI95 bootstrap grup > 0, Δ F1 3 kelas ≥ 0; Holm atas 3 perbandingan).
- **Hasil (CV macro-F1, Δ, fold naik, CI95, p Holm, Death benar/30):** K4 0,781 (−0,010; 2/5; [−0,030; +0,007]; 0,695; 24→23); K10 0,780 (−0,010; 1/5; [−0,038; +0,016]; 0,805; 24→24); K10 vs K4 Δ −0,001 (p Holm 0,940). **Keduanya gagal → tetap BART 3 epoch.**
- Kurva K10 (deskripsi, tidak dipakai memilih): puncak epoch 6 = 0,787, masih di bawah baseline; train loss turun ke 0,005 sementara F1 datar 0,77–0,79 → lebih banyak epoch hanya menghafal. Konfirmasi seed 43 tidak diperlukan karena tidak ada kandidat yang lolos.
- Jebakan: `kaggle kernels output` di konsol Windows gagal menulis log (`'charmap' codec ... '\u0394'`) sehingga `.log` kosong; file lain utuh. Set `PYTHONUTF8=1` (runner sudah melakukannya).

### Notebook 12: embedding beku BiomedBERT vs BART untuk semua classifier ML (permintaan pengguna 26 Nov 2026)
`scripts/build_nb12.py` → `arsip/12_embedding_biomedbert_bart.ipynb` (berkeluaran, CPU lokal ±15 menit, sklearn 1.8). Hasil di `outputs/nb12/`. Embedding tersimpan: BiomedBERT nb04, BART encoder nb10 (mean pooling, 256 token). Protokol nb10 (5 fold beku, grid nested per grup, bobot kelas; Gaussian NB + `sample_weight`).
- **CV macro-F1 (BiomedBERT / BART):** LR 0,666 / 0,655; SVM linear 0,664 / 0,666; RF 0,546 / 0,515; Gaussian NB 0,481 / 0,474. Rata-rata 0,589 / 0,577.
- Uji bootstrap grup berpasangan: hanya RF berbeda nyata (BiomedBERT lebih baik, Δ 0,030, CI95 [−0,055; −0,007] untuk BART − BiomedBERT); LR, SVM, NB tidak berbeda nyata.
- RF hampir tidak pernah menebak Death (1 dan 0 dari 30); NB menangkap 16–20 Death tetapi Injury/Malfunction-nya buruk.
- Semua jauh di bawah BART fine-tune (0,790). Angka sklearn 1.8 lokal tidak sebanding langsung dengan nb10 Kaggle (sklearn 1.6.1).

### Rencana notebook 13: embedding sama per keluarga (keputusan pengguna 3 Des 2026)
Latar: asprak/asdos meminta agar perbandingan model memakai embedding yang sama, dengan classifier yang berbeda. Dua diskusi Claude–Codex (`D:\claude\diskusi bro 1 dan bro 2\2026-12-03-satu-embedding-biomedbert-ml-dl-hybrid.md` dan `...\2026-12-03-masukan-asprak-embedding-sama.md`, keduanya SELESAI) membahas versi "satu embedding untuk semua". Pengguna lalu memilih **embedding sama di dalam tiap keluarga**:
- **ML klasik:** TF-IDF kata dan BoW (CountVectorizer), masing-masing untuk ComplementNB, LR, SVM linear, RF. TF-IDF karakter + SVM hanya pembanding representasi. Vektorisasi di-fit di dalam data latih tiap fold.
- **DL dan hybrid:** satu embedding **BiomedBERT beku** (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, `text_tf`, maks 256 token), diekstrak sekali per token. DL = BiLSTM 128 unit + max+mean pooling. Hybrid = BiLSTM 128 unit + attention + [CLS]. Cache lama `outputs/cache/emb_BiomedNLP-...npy` sudah di-pooling, jadi tidak bisa dipakai BiLSTM.
- **BART fine-tune:** embedding BART sendiri (pembanding sistem utuh). Prediksi OOF/test nb10 dipakai ulang karena foldnya identik.
- Rancangan awal nb08 sudah memenuhi syarat ini untuk ML (NB/LR/SVM/RF berbagi `vek_kata`), tetapi tidak untuk DL vs hybrid (embedding dari nol vs BiomedBERT fine-tune), dan ML-nya tidak di-tuning. nb13 menutup keduanya dengan protokol nb10.
- Protokol: 5 fold beku nb10 (3.070 dev), 3 fold grup dalam untuk seleksi, bobot kelas, tanpa augmentasi; test 534 hanya deskriptif. Semua model di-tuning dengan aturan sama. Epoch neural: maks 10 (permintaan pengguna), dipilih dari rata-rata macro-F1 fold dalam, bukan 10 tetap (nb11: BART 10 epoch tidak lebih baik dari 3). Gerbang diagnostik: LR pada mean pooling BiomedBERT harus 0,646–0,686 CV, cosine pooling fp16 vs fp32 ≥ 0,999.
- Perbandingan antar-keluarga = sistem utuh; klaim "embedding sama" hanya berlaku di dalam keluarga.
- Berkas: `scripts/build_nb13.py` → `data/processed/data_nb13.csv`, `arsip/13_embedding_per_keluarga.ipynb` (20 sel, sintaks dicek, **belum pernah dieksekusi**); `kaggle/run_kaggle_nb13.py` → `outputs/nb13/` (dataset privat `mdevian/maude-mri-nb13` berisi data_nb13.csv, prediksi BART nb10, dan cache pooling nb04 untuk diagnostik; kernel privat `mdevian/maude-mri-nb13-embedding-per-keluarga`). Tensor per token (±1,4 GiB) tidak disimpan; yang disimpan hanya pooling (`pooling_biomedbert.npz`). Perkiraan ±45–60 menit di T4 [asumsi]: ML CPU ±20 menit, neural ±25 menit.
- Kontras yang dikunci: K1 hybrid − BiLSTM (embedding sama), K2 neural terbaik − ML terbaik, K3 BART − terbaik lainnya (keduanya sistem utuh, deskriptif). Bootstrap grup 4.000, uji tukar grup 9.999, Holm atas 3 kontras, aturan lolos nb11 + p Holm < 0,05.
- **Selesai di Kaggle 3 Des 2026, tanpa uji smoke** (ML CPU ±13 menit, neural ±12 menit, ekstraksi 33 dtk). Hasil di `outputs/nb13/`; notebook lokal tanpa keluaran sel. Runner lokal sempat berhenti karena batas waktu terminal saat kernel masih RUNNING; hasil diunduh dengan `--hanya-unduh`. Grafik 04b dibuat ulang lokal dari tabel (legenda dipindah keluar; generator sudah diperbaiki).
  - Gerbang lolos: cosine fp16/fp32 min 0,9999998; pooling baru identik dengan cache nb04 (cosine min 0,9999998); LR pooling CV 0,685 (batas atas 0,686).
  - **CV macro-F1 ± sd (Death benar/30; test):** ML TF-IDF kata: LR 0,679 ± 0,032 (9; 0,614), SVM 0,664 (7; 0,615), ComplementNB 0,615 (20, tetapi FP Death 95), RF 0,580 (3). ML BoW: SVM 0,644, LR 0,624, RF 0,610, ComplementNB 0,609. TF-IDF karakter + SVM 0,672 (test 0,660). DL BiomedBERT beku + BiLSTM 0,704 ± 0,064 (21; test 0,716). Hybrid BiomedBERT beku + BiLSTM + attention + [CLS] 0,748 ± 0,048 (21, FP 7; test 0,635). BART fine-tune nb10 0,790 ± 0,033 (24; test 0,757).
  - **K1 hybrid − BiLSTM (embedding sama): Δ +0,044, 4/5 fold, CI95 [+0,009; +0,076], p Holm 0,014, Δ F1 3 kelas +0,026 → lolos.** K2 hybrid − TF-IDF LR: Δ +0,069, 5/5, CI95 [+0,020; +0,126], p Holm 0,018, tetapi Δ F1 3 kelas −0,007 → tidak lolos (kenaikan hampir seluruhnya dari Death: 9 → 21). K3 BART − hybrid: Δ +0,042, 5/5, CI95 [+0,011; +0,083], p Holm 0,018 → lolos.
  - Dalam ML, TF-IDF ≥ BoW untuk LR (+0,055), SVM (+0,020), dan NB (+0,006); RF kebalikannya (BoW +0,030). Tidak diuji formal.
  - Catatan: epoch terpilih neural hampir selalu 9–10 (batas atas 10), jadi kurva fold dalam masih naik; kepala beku mungkin belum jenuh. Test hybrid (0,635) jauh di bawah CV (0,748) sedangkan BiLSTM naik (0,716); test hanya 6 Death, jadi tidak dipakai menyimpulkan.

### Notebook 14: semua kombinasi embedding × classifier (permintaan pengguna 3 Des 2026)
`scripts/build_nb14.py` → `arsip/14_grid_embedding_classifier.ipynb` (memakai `data/processed/data_nb13.csv`); run: `python kaggle/run_kaggle_nb14.py --username mdevian` (dataset privat `mdevian/maude-mri-nb14`, kernel privat `mdevian/maude-mri-nb14-grid-embedding-classifier`; `--tanpa-tunggu` berhenti setelah push, lalu `--hanya-unduh`). **Selesai di Kaggle 3 Des 2026 (±90 menit T4), tanpa uji smoke.** Hasil di `outputs/nb14/`; notebook lokal tanpa keluaran sel. Grafik 05 dibuat ulang lokal dari tabel (judul terpotong; generator sudah diperbaiki).
- Grid: 5 embedding (TF-IDF kata, BoW, TF-IDF karakter, BiomedBERT beku, BART beku) × NB/LR/SVM/RF, ditambah BiLSTM dan hybrid untuk dua embedding transformer (hybrid BART memakai token `<s>`). NB = ComplementNB untuk embedding teks, Gaussian NB untuk embedding transformer. Protokol, grid, dan aturan sama dengan nb13; BART fine-tune nb10 sebagai pembanding sistem utuh.
- Reproduksi: semua sel yang juga ada di nb13/nb10 identik (selisih CV ≤ 0,0004), jadi nb13 dan nb14 bisa digabung. Cosine fp16/fp32 min 0,9999998 untuk kedua encoder.
- **Matriks CV macro-F1** (baris classifier; kolom TF-IDF kata / BoW / TF-IDF karakter / BiomedBERT beku / BART beku):
  - NB 0,615 / 0,609 / 0,549 / 0,481 / 0,474
  - LR 0,679 / 0,624 / 0,653 / 0,685 / 0,672
  - SVM 0,664 / 0,644 / 0,672 / 0,671 / 0,654
  - RF 0,580 / 0,610 / 0,543 / 0,545 / 0,515
  - BiLSTM – / – / – / 0,704 / 0,677
  - Hybrid – / – / – / **0,748** / 0,674
  - BART fine-tune (pembanding): 0,790
- **Kontras (Holm atas 5):** K1a hybrid − BiLSTM di BiomedBERT Δ +0,044, CI95 [+0,009; +0,076], p Holm 0,019 → hybrid lebih baik. K1b hybrid − BiLSTM di BART Δ −0,002, p Holm 0,914 → tidak beda. K2a BiLSTM BiomedBERT − BART Δ +0,028, CI95 [−0,017; +0,075], p Holm 0,457 → tidak beda. K2b hybrid BiomedBERT − BART Δ +0,074, CI95 [+0,028; +0,124], p Holm 0,004 → BiomedBERT lebih baik. K3 BART fine-tune − hybrid BiomedBERT Δ +0,042, 5/5 fold, p Holm 0,027 → BART fine-tune lebih baik.
- **Post-hoc (eksploratif, tanpa Holm; bootstrap grup 4.000 dari OOF nb14), BiomedBERT beku − embedding lain dengan classifier sama:** LR vs TF-IDF kata +0,005 CI95 [−0,047; +0,066], SVM vs TF-IDF kata +0,008 [−0,052; +0,070] → setara; LR vs BoW +0,061 [+0,013; +0,108] → BiomedBERT lebih baik; NB vs TF-IDF kata −0,134 dan RF vs TF-IDF kata −0,035 / vs BoW −0,065 → BiomedBERT lebih buruk. Jadi BiomedBERT bukan embedding yang lebih baik untuk semua classifier; keunggulannya baru muncul lewat kepala neural (hybrid 0,748), yang tidak bisa dipakai TF-IDF/BoW.
- Bacaan: di setiap embedding, LR/SVM > NB/RF; kepala neural hanya unggul jelas di BiomedBERT. BART beku (0,672–0,677 untuk LR/BiLSTM/hybrid) jauh di bawah BART fine-tune (0,790), jadi keunggulan BART datang dari fine-tuning, bukan dari encoder bekunya. RF paling baik dengan BoW; NB paling baik dengan TF-IDF kata. Death benar/30 tertinggi: TF-IDF karakter + NB 25 (dengan banyak FP), BiomedBERT BiLSTM/hybrid 21.

### Notebook 15: hybrid + pencarian hiperparameter di atas BiomedBERT beku (keputusan pengguna 3 Des 2026)
Latar: pengguna ingin laporan menampilkan model terbaik tiap keluarga (ML, DL, hybrid, hybrid + HP, dan lainnya). Hybrid + HP yang ada (nb08) memakai protokol berbeda, jadi pengguna memilih **menjalankan baru dengan protokol nb13/nb14**.
`scripts/build_nb15.py` → `arsip/15_hybrid_hp.ipynb` (11 sel, sintaks dicek, tanpa uji smoke); run: `python kaggle/run_kaggle_nb15.py --username mdevian` (dataset privat `mdevian/maude-mri-nb15` berisi data_nb13.csv, prediksi hybrid nb14, dan `pooling.npz` nb14 untuk gerbang; kernel privat `mdevian/maude-mri-nb15-hybrid-hp`). **Dikirim ke Kaggle 3 Des 2026, status RUNNING; hasil belum diunduh** (`--hanya-unduh` → `outputs/nb15/`).
- Pencarian acak 8 konfigurasi (konfigurasi 0 = setelan bawaan nb14: lr 1e-3, dropout 0,3, 128 unit, batch 32, weight decay 0,01; 7 lainnya acak dengan seed 42 dari lr {3e-4, 1e-3, 3e-3}, dropout {0,1; 0,3; 0,5}, unit {64, 128, 256}, batch {16, 32, 64}, weight decay {0; 0,01}) × epoch 1–10. Pasangan (konfigurasi, epoch) dipilih dari rata-rata macro-F1 3 fold grup dalam; fold luar tidak ikut memilih. Untuk test, pencarian diulang di dev penuh.
- Gerbang: pooling BiomedBERT harus identik dengan `outputs/nb14/pooling.npz` (cosine ≥ 0,999); prediksi hybrid nb14 harus memberi CV 0,748.
- Kontras terkunci (satu): hybrid + HP − hybrid nb14 pada fold identik. Naik nyata bila Δ ≥ +0,020, ≥ 4/5 fold naik, CI95 bootstrap grup bawah > 0, p uji tukar < 0,05, Δ F1 3 kelas ≥ 0.
- Perkiraan 45–70 menit T4 [asumsi]: 8 konfigurasi × 3 fold dalam × 10 epoch × 6 tahap = 1.440 epoch.

### Rencana tabel hasil di laporan MAUDE (keputusan pengguna 3 Des 2026)
1. **Matriks semua kombinasi embedding × classifier** (nb14): bukti bahwa semua embedding sudah dicoba; sel BiLSTM/hybrid untuk TF-IDF/BoW/karakter ditulis "tidak berlaku".
2. **Tabel terbaik per keluarga** (protokol sama: fold nb10, test 534; dipilih dari CV, test hanya laporan):

   | Keluarga | Model terbaik | Embedding | CV | Death /30 | Test | Sumber |
   |---|---|---|---|---|---|---|
   | ML klasik | LR | BiomedBERT beku | 0,685 | 19 | 0,657 | nb14 |
   | DL | BiLSTM | BiomedBERT beku | 0,704 | 21 | 0,716 | nb14 |
   | DL hybrid | BiLSTM + attention + [CLS] | BiomedBERT beku | 0,748 | 21 | 0,635 | nb14 |
   | DL hybrid + HP | BiLSTM + attention + [CLS], tuning | BiomedBERT beku | menunggu nb15 | | | nb15 |
   | Transformer fine-tune | BART-large-MNLI | BART sendiri | 0,790 | 24 | 0,757 | nb10 |
   | Ensemble | soft voting DistilBERT + BART | masing-masing | 0,792 | | 0,752 | nb10 |

   "ML terbaik" dipilih dari semua embedding (BiomedBERT + LR 0,685), bukan hanya TF-IDF (TF-IDF kata + LR 0,679); definisi ini harus disebut di laporan. Klaim "lebih baik" merujuk ke kontras yang diuji (nb14 K1a, K2b, K3; nb15), bukan urutan tabel. Soft voting ≈ BART saja (nb10, McNemar p_holm = 1,0).

## Sisa tugas
- Pengguna menelaah 25 kandidat salah label dan memutuskan apakah bagian ini masuk laporan.
- Laporan (DOCX/PDF) dan PPT belum dibuat. Isi tabel hasil sudah diputuskan (lihat "Rencana tabel hasil di laporan MAUDE"); baris hybrid + HP menunggu nb15.
- Unduh dan periksa hasil nb15: `python kaggle/run_kaggle_nb15.py --username mdevian --hanya-unduh`.
- Verifikasi klaim research gap ("MAUDE MRI text classification") di Google Scholar; kutip langsung Lalani et al. (JAMA Intern Med 2021) alih-alih CASRAI/Healthcare Dive.

## Jebakan
- **Akun Kaggle kedua (11 Des 2026, GPU akun `mdevian` dipakai proyek lain):** `python kaggle/akun2.py cek`, lalu `python kaggle/akun2.py run_kaggle_nbXX.py` (username otomatis). `KAGGLE_CONFIG_DIR` saja tidak cukup: CLI 2.2.4 tetap membaca `~/.kaggle/access_token` (akun pertama) lebih dulu, karena itu `akun2.py` juga mengisi `KAGGLE_API_TOKEN`. Kernel lama, termasuk nb15, ada di akun `mdevian`; unduh dengan perintah biasa, bukan lewat `akun2.py`.
- openFDA tanpa API key menolak `limit=1000` (403 API_KEY_MISSING); pakai 500.
- Kaggle membentuk slug kernel dari **judul**: judul "MAUDE MRI 4 kelas GPU" → `maude-mri-4-kelas-gpu`. Id di metadata harus sama dengan slug itu.
- Konsol Windows: set `PYTHONIOENCODING=utf-8`. Nama folder memuat `&`.
- `build_nb.py` menimpa notebook; jalankan ulang notebook setelah build.
- Kaggle bisa melaporkan `CANCEL_ACKNOWLEDGED` sesaat setelah antre panjang padahal kernel lalu RUNNING (23 Nov 2026, nb08). `run_kaggle_nb08.py` kini baru menyerah setelah 3 status gagal berturut-turut.
- Pemantau `run_kaggle*.py` bisa mati saat kernel lama antre (exit code 4) padahal kernel tetap jalan. Cek `kaggle kernels status mdevian/<slug>` lalu unduh dengan `--hanya-unduh` atau `kaggle kernels output`.
