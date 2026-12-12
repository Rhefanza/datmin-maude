"""Isi laporan (satu-satunya sumber teks). Penanda: *miring*, **tebal**, [kunci] sitasi kurung,
[@kunci] sitasi naratif, G()/T()/E() nomor gambar/tabel/persamaan otomatis. Angka diambil dari angka.py."""
import re

from angka import A, KELAS, f, p, ribu


def G(nama):
    return "{fig:" + nama + "}"


def T(nama):
    return "{tab:" + nama + "}"


def E(nama):
    return "{eq:" + nama + "}"


B = A["bersih"]
U = A["tabel_uji"]
PF = A["perb"]
CK = A["cek"]
MM = A["model_manual"].set_index(["model", "acuan"])
KT = A["kategori"]
PER = A["periode"]
UB = A["uji_beda"].set_index(["model_a", "model_b"])
POLA = A["pola"]
IDF = A["idf"]
PS = A["pasangan_salah"]
SH = A["uji_shap"]
uji_injury = A["uji_kelas"]["Injury"] / A["n_uji"]
bart, hyb, hybt, bil, lr = (U.loc[m] for m in ["BART fine-tune", "BiomedBERT + Hybrid", "BiomedBERT + Hybrid + tuning",
                                                 "BiomedBERT + BiLSTM", "TF-IDF + LR"])


def beda(a, b):
    r = UB.loc[(a, b)]
    return f"+{f(r['selisih'])}", f"{f(r['ci_bawah'])} s.d. {f(r['ci_atas'])}", f(r["p"], 4), f(r["p_holm"], 4)


def pct(kunci, kelas, d=1):
    return f(100 * POLA[kunci][kelas], d) + "%"


JUDUL = ("Klasifikasi Jenis Kejadian pada Laporan Insiden MRI FDA MAUDE: "
         "Perbandingan TF-IDF, BiomedBERT, dan BART serta Pemeriksaan Kualitas Label")
PENULIS = "[isi nama penulis], [isi nama penulis], [isi nama dosen pengampu]"
AFILIASI = "[isi program studi, fakultas, universitas]"

ABSTRAK = {
    "Background": (
        "Laporan kejadian tidak diinginkan pada alat MRI di basis data FDA MAUDE memuat narasi bebas dan label jenis kejadian "
        "(*event_type*) yang diisi pelapor. Luka bakar akibat pemanasan frekuensi radio adalah insiden MRI yang paling sering "
        "dilaporkan, sementara studi terdahulu menemukan bahwa label MAUDE tidak selalu sesuai dengan isi narasinya. "
        "Penyaringan manual atas ribuan laporan juga lambat."),
    "Objective": (
        "Penelitian ini membangun model klasifikasi empat kelas (Injury, Malfunction, Death, Other) dari narasi laporan MRI, "
        "memilih representasi teks berdasarkan karakteristik data, dan memeriksa sejauh mana kesalahan model berasal dari label."),
    "Methods": (
        f"Sebanyak {ribu(A['n'])} laporan unik (kode produk LNH, {A['tahun_min']}–{A['tahun_maks']}) dibagi per grup laporan "
        f"mirip menjadi {ribu(A['n_latih'])} data latih (5 *fold*) dan {A['n_uji']} data uji. TF-IDF dipakai sebagai "
        "representasi utama model klasik dan BoW sebagai pembanding, masing-masing dengan NB, LR, SVM, dan RF. "
        "Tahap *deep learning* memakai *embedding* BiomedBERT dengan BiLSTM dan model Hybrid berbasis *attention*, "
        "lalu *fine-tuning* BART-large-MNLI. Evaluasi memakai *macro-F1*, uji *bootstrap* dan permutasi dengan koreksi Holm, "
        "SHAP, serta pemeriksaan 100 label dan 67 kesalahan oleh kelompok."),
    "Results": (
        f"BART *fine-tune* memberi *macro-F1* {f(PF.loc['BART fine-tune', 'cv_macro_f1'])} ± "
        f"{f(PF.loc['BART fine-tune', 'cv_std'])} pada 5 *fold* dan {f(bart['F1'])} pada data uji (akurasi {f(bart['akurasi'])}), "
        f"lebih tinggi secara bermakna daripada model terbaik berikutnya (Hybrid + *tuning*) dan jauh di atas TF-IDF + LR "
        f"({f(lr['F1'])}). TF-IDF mengungguli BoW pada tiga dari "
        f"empat *classifier*. Pemeriksaan manual menilai {A['other_ke_injury']} dari 25 laporan berlabel Other sebagai Injury, "
        f"dan {f(KT.loc['Label kemungkinan salah', 'persen'], 1)}% kesalahan BART di data uji kemungkinan bersumber dari label."),
    "Conclusion": (
        "BART *fine-tune* layak dipakai sebagai alat bantu penyaringan laporan MRI. Batas akurasinya lebih banyak ditentukan "
        "oleh konsistensi label, terutama kelas Other yang praktis hilang setelah 2011, daripada oleh kapasitas model."),
}
KATA_KUNCI = "MAUDE; MRI; klasifikasi teks; BART; kualitas label"

# ---------------------------------------------------------------------------------------------------------------
BLOK = [
    ("h1", "Introduction"),
    ("p", "Pemeriksaan *Magnetic Resonance Imaging* (MRI) tergolong aman karena tidak memakai radiasi pengion, tetapi lingkungan "
          "magnet kuat dan medan frekuensi radio (RF) membawa risiko tersendiri. Tinjauan sepuluh tahun atas laporan MRI ke FDA "
          "menemukan bahwa 59% insiden bersifat termal, disusul cedera mekanis (11%), efek proyektil (9%), dan cedera akustik "
          "(6%) [delfino2019]. Temuan serupa muncul pada tinjauan sistematis terbaru: luka bakar akibat pemanasan RF tetap menjadi "
          "cedera fisik yang paling sering, dan sebagian besar sebenarnya dapat dicegah melalui posisi pasien, bantalan, serta "
          "pemantauan [baker2024; tang2023; shah2023]. Karena itu, laporan insiden MRI dapat dipakai untuk "
          "mengenali pola bahaya yang berulang, asalkan isinya bisa dipilah dengan benar."),
    ("p", "Di Amerika Serikat, laporan tersebut terkumpul dalam *Manufacturer and User Facility Device Experience* (MAUDE), "
          "basis data surveilans pasif milik FDA. Setiap laporan memiliki kolom terstruktur, termasuk jenis kejadian "
          "(*event_type*), dan narasi bebas yang ditulis produsen atau fasilitas kesehatan [ensign2017]. Masalahnya, kolom "
          f"terstruktur itu diisi pelapor dan tidak diverifikasi. [@lalani2021] menemukan bahwa 47,9% laporan yang narasinya "
          "menyebut kematian pasien tidak dikode sebagai Death. Jika label resmi saja bisa meleset sejauh itu, analisis yang hanya "
          "mengandalkan kolom terstruktur akan salah menghitung besarnya masalah. Membaca seluruh narasi secara manual juga tidak "
          f"realistis, karena volume laporan terus bertambah; pada data penelitian ini, laporan Malfunction untuk MRI saja "
          f"melonjak tajam pada 2025."),
    ("p", "*Natural Language Processing* (NLP) menawarkan jalan tengah. Model BERT-BiLSTM telah dipakai untuk mengklasifikasikan "
          "kejadian tidak diinginkan robot bedah da Vinci dari MAUDE [li2024], model bahasa besar mulai dipakai untuk mengode "
          "laporan alat kesehatan dalam skala regulasi [li2026], dan sebuah *benchmark* hidup untuk klasifikasi multilabel "
          "laporan MAUDE baru saja dirilis [agarwal2026]. Untuk MRI secara khusus, [@lee2026] memakai *pipeline* NLP "
          "semi-otomatis berbasis kata kunci dan penilaian pakar untuk melacak pergeseran pola insiden 2018–2024. Meski begitu, "
          "masih jarang studi yang membandingkan representasi klasik, *embedding* biomedis, dan model *transformer* yang "
          "di-*fine-tune* pada narasi MRI dengan pembagian data yang tahan kebocoran, lalu memeriksa apakah "
          "kesalahan model berasal dari model itu sendiri atau dari labelnya."),
    ("p", "Penelitian ini mengisi celah tersebut melalui empat kontribusi. Pertama, pilihan representasi diturunkan dari karakteristik "
          "narasi yang diukur langsung pada data. Kedua, evaluasi dirancang untuk "
          "mencegah kebocoran: duplikat dan laporan yang hampir identik dibuang atau dikelompokkan, pemilihan "
          "*hyperparameter* dilakukan dengan *nested cross-validation*, dan perbedaan antarmodel diuji secara statistik. "
          "Ketiga, prediksi model dijelaskan dengan SHAP dan penjelasan itu diuji ulang dengan menghapus kata. Keempat, kelompok "
          "memeriksa 100 label pelapor dan seluruh 67 kesalahan model terbaik di data uji untuk memisahkan kesalahan model dari "
          "kesalahan label."),

    ("h1", "Related Works"),
    ("p", "Klasifikasi otomatis laporan keselamatan pasien telah berkembang dari model berbasis kata menuju model kontekstual. "
          "[@chen2023] menunjukkan bahwa representasi kontekstual (RoBERTa dengan SVM) mengungguli representasi statis untuk "
          "laporan kejadian keselamatan pasien, dan *confusion matrix* mereka memperlihatkan kebingungan terbesar terjadi antara "
          "kategori yang konsepnya berdekatan. [@wangmagrabi2025] menguji BERT pada beberapa jenis laporan insiden yang berukuran "
          "kecil dan timpang, sedangkan [@wang2024] mengotomatiskan identifikasi kejadian keselamatan yang melibatkan alat "
          "kesehatan berbasis *machine learning*. Pada MAUDE, [@li2024] menggabungkan BERT dan BiLSTM untuk laporan robot bedah, "
          "[@agarwal2026] menekankan pentingnya pembagian data berdasarkan waktu dan kuantifikasi ketidakpastian, dan [@li2026] "
          "menunjukkan bahwa model bahasa besar dapat mempercepat pengodean laporan regulasi."),
    ("p", "Dari sisi representasi, survei klasifikasi teks menempatkan TF-IDF dan *Bag of Words* (BoW) sebagai *baseline* yang "
          "tetap kompetitif, terutama untuk *dataset* kecil dengan kosakata khas domain [li2022; taha2024]. [@siino2024] juga "
          "mencatat bahwa pengaruh *preprocessing* berbeda antara *classifier* tradisional dan *transformer*, sehingga langkah "
          "pembersihan perlu dipilih sesuai jenis model. Untuk teks biomedis, model yang dilatih dari awal pada PubMed, seperti "
          "BiomedBERT, mengungguli model umum [gu2021; kalyan2022], sementara arsitektur BERT [devlin2019] dan BART [lewis2020] "
          "menjadi dasar banyak model klasifikasi saat ini. [@percha2021] memperlihatkan bahwa model *natural language "
          "inference* (NLI) dapat dipakai untuk mengurasi registri klinis dari teks bebas, dan [@prabhakar2021] menggabungkan "
          "*deep learning* hibrida dengan *multihead attention* untuk klasifikasi teks medis."),
    ("p", "Sejumlah studi metodologis menjadi pegangan rancangan evaluasi di sini. Kebocoran data merupakan salah satu sumber "
          "utama hasil yang tidak dapat direproduksi [kapoor2023]; duplikat dalam data latih membuat model menghafal dan "
          "menggelembungkan skor [lee2022]; dan pembagian acak cenderung terlalu optimistis dibanding pembagian yang lebih "
          "menantang [sogaard2021]. Pemilihan *hyperparameter* perlu dipisahkan dari estimasi kinerja melalui *resampling* "
          "bersarang [bischl2023], metrik dan uji statistik harus dipilih sesuai pertanyaan [rainio2024; opitz2024], dan "
          "ketimpangan kelas dapat ditangani dengan pembobotan atau *resampling* [henning2023; mujahid2024]. Untuk *fine-tuning* "
          "*transformer* pada data kecil, [@mosbach2021] menyarankan *learning rate* kecil, *warmup*, dan jumlah *epoch* yang "
          "cukup agar pelatihan stabil."),
    ("p", "Dua kelompok literatur terakhir berkaitan dengan kepercayaan terhadap model dan label. SHAP [lundberg2017] menjadi metode "
          "atribusi yang paling banyak dipakai, tetapi survei interpretabilitas mengingatkan bahwa penjelasan perlu diuji "
          "kesetiaannya terhadap perilaku model [madsen2023; lyu2024]. Di sisi lain, label dari manusia tidak selalu tunggal dan "
          "benar: variasi label antarmanusia merupakan sinyal, bukan sekadar derau [plank2022], dan kesalahan label dapat "
          "diperkirakan dari ketidaksesuaian antara label dan prediksi yang yakin [northcutt2021; song2023]. Penelitian ini "
          "menerapkan keduanya pada laporan MRI."),

    ("h1", "Methods"),
    ("p", "Bagian ini menjelaskan dua hal: data yang dipakai beserta proses pembersihannya (Material), lalu alur penelitian dari "
          "pemilihan representasi sampai pemeriksaan label (Methodology). Setiap pilihan metode disertai alasan yang dapat "
          "ditelusuri ke karakteristik data."),
    ("h2", "1. Material"),
    ("p", f"Data diunduh dari openFDA *Device Adverse Event* API untuk kode produk LNH (*Nuclear Magnetic Resonance Imaging "
          f"System*), mencakup {ribu(A['n_mentah'])} laporan yang diterima FDA pada {A['tahun_min']}–{A['tahun_maks']}. Dua kolom "
          f"yang dipakai adalah narasi kejadian dan *event_type* sebagai label. Kelas Injury berarti pasien atau orang lain "
          f"mengalami cedera, Malfunction berarti alat tidak berfungsi sebagaimana mestinya tanpa cedera yang dilaporkan, Death "
          f"berarti ada orang yang meninggal dan alat mungkin berperan, sedangkan Other dipakai pelapor untuk kejadian di luar "
          f"ketiganya. Sebanyak {A['n_kosong']} laporan tanpa label dibuang."),
    ("p", f"Pembersihan dilakukan bertahap ({T('pembersihan')}). Laporan dengan narasi kurang dari 10 kata dibuang karena tidak "
          f"cukup informatif. Duplikat persis setelah normalisasi teks dihapus dengan menyimpan laporan paling awal. Laporan yang "
          f"hampir identik (kemiripan kosinus TF-IDF ≥ 0,9) dengan label sama juga dihapus, karena satu produsen sering mengirim "
          f"puluhan laporan dengan templat yang sama. Tahap ini paling banyak mengurangi kelas Malfunction, dari "
          f"{ribu(B.loc['minimal 10 kata', 'Malfunction'])} menjadi {ribu(B.loc['tanpa duplikat mirip', 'Malfunction'])} laporan. "
          f"Tanpa langkah ini, laporan kembar dapat masuk ke data latih dan data uji sekaligus sehingga skor menjadi terlalu tinggi "
          f"[lee2022; kapoor2023]. Hasil akhirnya adalah {ribu(A['n'])} laporan unik."),
    ("tab", "pembersihan", "Jumlah laporan per kelas pada setiap tahap pembersihan",
     ["Tahap", "Injury", "Malfunction", "Death", "Other", "Total"],
     [[nama, *[ribu(B.loc[k, c]) for c in KELAS + ["total"]]] for nama, k in
      [("Berlabel", "berlabel"), ("Narasi ≥ 10 kata", "minimal 10 kata"), ("Tanpa duplikat persis", "tanpa duplikat persis"),
       ("Tanpa duplikat mirip (data final)", "tanpa duplikat mirip")]],
     [5.2, 2.1, 2.3, 1.8, 1.8, 1.8], {"rata_kiri": (0,), "tebal_baris": (3,)}),
    ("p", f"Data final sangat timpang: Injury {ribu(A['jumlah_kelas']['Injury'])} laporan "
          f"({p(A['jumlah_kelas']['Injury'] / A['n'])}), Malfunction {ribu(A['jumlah_kelas']['Malfunction'])} "
          f"({p(A['jumlah_kelas']['Malfunction'] / A['n'])}), Other {A['jumlah_kelas']['Other']} "
          f"({p(A['jumlah_kelas']['Other'] / A['n'])}), dan Death hanya {A['jumlah_kelas']['Death']} "
          f"({p(A['jumlah_kelas']['Death'] / A['n'])}). Ketimpangan ini menentukan pilihan metrik dan pembobotan kelas yang "
          f"dijelaskan pada Methodology."),

    ("h2", "2. Methodology"),
    ("p", f"Alur penelitian diringkas pada {G('fig01_flowchart')}. Setelah pembersihan, kata yang secara langsung membocorkan "
          "label dihapus dari narasi, data dibagi per grup, lalu tiga keluarga model dilatih dan dievaluasi dengan protokol yang "
          "sama. Model terbaik kemudian dijelaskan dengan SHAP dan kesalahannya diperiksa manual."),

    ("h3", "2.1 Pencegahan kebocoran dan pembagian data"),
    ("p", "Narasi MAUDE kadang menyebut kategorinya secara eksplisit, misalnya “*the device malfunctioned*” atau “*serious "
          "injury*”. Kata seperti itu membuat tugas klasifikasi menjadi pencocokan kata label, bukan pemahaman kejadian. Karena itu, "
          "kata dengan akar *injur*, *serious*, *harm*, *malfunction*, dan *death* dihapus dari teks masukan semua model. Kata lain "
          "yang bermakna kematian, seperti *died* atau *passed away*, sengaja dipertahankan karena itulah informasi yang harus "
          "dipelajari model."),
    ("p", f"Laporan yang mirip (kemiripan kosinus ≥ 0,9) tetapi berbeda label tidak dibuang. Laporan seperti ini digabung menjadi "
          f"satu grup, sehingga terbentuk {ribu(A['n_grup'])} grup, {A['grup_multi']} di antaranya berisi lebih dari satu kelas. "
          f"Pembagian memakai *StratifiedGroupKFold*: anggota satu grup selalu berada di bagian yang sama. Hasilnya adalah "
          f"{ribu(A['n_latih'])} data latih yang dibagi menjadi 5 *fold* tetap dan {A['n_uji']} data uji (Death hanya "
          f"{A['uji_kelas']['Death']} laporan). Semua pemilihan model memakai 5 *fold* ini; data uji hanya disentuh satu kali "
          f"di akhir [sogaard2021; bischl2023]."),

    ("fig", "fig01_flowchart", "Alur penelitian dari data mentah sampai pemeriksaan label", 11.0),
    ("h3", "2.2 Dari karakteristik narasi ke pilihan TF-IDF"),
    ("p", f"Sebelum memilih representasi, kami mengukur bentuk narasi yang akan diolah. {T('karakteristik')} merangkum temuan "
          f"tersebut beserta konsekuensinya. Ada tiga pengamatan utama. Pertama, penanda kelas di MAUDE bersifat leksikal dan "
          f"sangat spesifik. Kata *seal* muncul di {pct('seal', 'Malfunction')} laporan Malfunction tetapi hampir tidak pernah "
          f"di kelas lain, dan ungkapan kematian (*passed away*, *expired*, *died*) muncul di {pct('mati', 'Death')} laporan "
          f"Death ({G('fig02_ciri_leksikal')}). Representasi berbasis *n-gram* mampu menangkap penanda seperti ini secara "
          f"langsung, termasuk frasa dua kata seperti *passed away*."),
    ("p", f"Kedua, banyak kata yang sering muncul justru tidak membedakan kelas. Kata *patient* muncul di "
          f"{pct('patient', 'Other', 0)} sampai {pct('patient', 'Malfunction', 0)} laporan pada semua kelas, begitu pula frasa "
          f"templat seperti *it was reported* dan *was notified*. Pada BoW, kata seperti ini mendapat bobot sebesar frekuensinya. "
          f"TF-IDF menurunkan bobotnya melalui *inverse document frequency* (IDF): IDF *patient* hanya {f(IDF['patient'], 2)}, "
          f"sedangkan *expired* {f(IDF['expired'], 2)} dan *passed away* {f(IDF['passed away'], 2)}. Ketiga, panjang narasi sangat "
          f"bervariasi, dari 10 sampai {ribu(A['maks_kata'])} kata (median {f(A['median_kata'], 0)}), dan satu kata dapat "
          f"berulang hingga {A['maks_ulang']} kali dalam satu laporan. Tanpa penyesuaian, laporan panjang yang repetitif akan "
          f"mendominasi vektor."),
    ("tab", "karakteristik", "Karakteristik narasi MAUDE MRI dan konsekuensinya pada pilihan metode",
     ["Karakteristik", "Bukti pada data", "Konsekuensi"],
     [["Penanda kelas leksikal dan spesifik",
       f"*seal*: {pct('seal', 'Malfunction')} Malfunction, ≤ {pct('seal', 'Injury')} kelas lain; ungkapan kematian: "
       f"{pct('mati', 'Death')} Death",
       "*n-gram* (1,2) cukup untuk menangkap penanda, termasuk bigram"],
      ["Kata umum dan templat ada di semua kelas",
       f"*patient* di {pct('patient', 'Other', 0)}–{pct('patient', 'Malfunction', 0)} laporan; IDF {f(IDF['patient'], 2)} "
       f"vs *expired* {f(IDF['expired'], 2)}",
       "IDF menurunkan bobot kata umum; BoW tidak"],
      ["Panjang sangat bervariasi dan repetitif",
       f"10–{ribu(A['maks_kata'])} kata, median {f(A['median_kata'], 0)}, p90 {f(A['p90_kata'], 0)}; satu kata hingga "
       f"{A['maks_ulang']} kali",
       "*sublinear tf* dan normalisasi L2"],
      ["Kosakata jarang dan vektor sangat *sparse*",
       f"{ribu(A['n_kata_unik'])} kata unik, {p(A['kata_sekali'])} hanya di satu laporan; {ribu(A['n_fitur'])} fitur, "
       f"kepadatan {f(100 * A['kepadatan'], 2)}%",
       "*min_df* = 2; *classifier* linear (LR, SVM) cocok untuk dimensi tinggi"],
      ["Kelas sangat timpang",
       f"Death {A['jumlah_kelas']['Death']} laporan ({p(A['jumlah_kelas']['Death'] / A['n'])})",
       "bobot kelas *balanced*; metrik *macro-F1*"],
      ["Makna bergantung pada konteks",
       f"*burn* muncul di {pct('burn', 'Injury')} Injury dan {pct('burn', 'Other')} Other",
       "perlu representasi kontekstual pada tahap *deep learning*"]],
     [4.2, 6.6, 5.7], {"rata_kiri": (0, 1, 2)}),
    ("fig", "fig02_ciri_leksikal", "Persentase laporan per kelas yang memuat kata penanda; batang oranye menandai kelas "
                                   "dengan persentase tertinggi", 16.0),
    ("p", f"Atas dasar itu, TF-IDF dipilih sebagai representasi utama tahap *machine learning*. Bobot setiap *term* *t* pada "
          f"dokumen *d* dihitung dengan *sublinear tf* ({E('tfidf')}), lalu setiap vektor dinormalisasi L2 sehingga panjang "
          f"laporan tidak lagi berpengaruh. Pengaturannya: unigram dan bigram, *min_df* = 2, *max_df* = 0,9, dan *stop words* "
          f"bahasa Inggris dibuang."),
    ("eq", "tfidf", "w(t, d) = (1 + ln tf(t, d)) × (ln[(1 + N) / (1 + df(t))] + 1)"),
    ("p", "BoW dipakai sebagai pembanding dengan pengaturan *n-gram*, *min_df*, *max_df*, dan *stop words* yang persis sama. "
          "Satu-satunya perbedaan adalah pembobotan (hitungan mentah, tanpa IDF dan tanpa *sublinear tf*), sehingga selisih "
          "kinerja keduanya dapat dibaca sebagai efek pembobotan saja. Kedua representasi dipasangkan dengan empat "
          "*classifier*: *Complement Naive Bayes* (NB), yang dirancang untuk data teks timpang; *Logistic Regression* (LR) dan "
          "*linear Support Vector Machine* (SVM), yang efisien pada vektor *sparse* berdimensi tinggi; serta *Random Forest* (RF) "
          "sebagai pembanding nonlinear. *Hyperparameter* dicari dengan *grid search* pada 3 *fold* dalam (NB: *alpha* 0,1; 0,3; "
          "1; LR: C 1; 10; 100; SVM: C 0,1; 0,5; 1; RF: 300 pohon, *min_samples_leaf* 1; 2; 5). Semua model memakai bobot kelas "
          "*balanced*. Kami memilih pembobotan daripada *oversampling* karena menggandakan narasi kelas langka berisiko membuat "
          "model menghafal laporan yang sama [henning2023; mujahid2024]."),

    ("h3", "2.3 Tahap deep learning: konteks dan bahasa biomedis"),
    ("p", f"TF-IDF memperlakukan teks sebagai kumpulan kata tanpa urutan. Keterbatasan ini nyata pada data MRI: kata *burn* "
          f"muncul di Injury maupun Other ({T('karakteristik')}), kalimat “*no burn was observed*” mengandung kata yang sama "
          f"dengan laporan luka bakar, dan istilah klinis seperti *erythema* atau *second degree* membutuhkan pengetahuan domain. "
          f"Untuk itu, tahap *deep learning* memakai BiomedBERT, model yang dilatih dari awal pada abstrak dan artikel PubMed "
          f"[gu2021]. Bobot BiomedBERT dibekukan dan hanya dipakai untuk menghasilkan *embedding* *token* (maksimal 256 *token*). "
          f"Dengan hanya {ribu(A['n_latih'])} laporan latih, membekukan *encoder* mengurangi risiko *overfitting* dan biaya "
          f"komputasi."),
    ("p", "Di atas *embedding* itu dibangun dua model secara bertahap. BiLSTM membaca urutan *embedding* dari dua arah, lalu "
          "menggabungkan *max pooling* dan *mean pooling*. Model Hybrid menambahkan dua hal: vektor [CLS] sebagai ringkasan "
          f"global dan lapisan *attention* yang memberi bobot pada setiap posisi ({E('attention')}). Keduanya dilatih dengan "
          "AdamW, *hidden size* 128, *dropout* 0,3, *learning rate* 10⁻³, *batch* 32, dan *loss* berbobot kelas. Jumlah "
          "*epoch* (1–10) dipilih pada *fold* dalam. Pemilihan arsitektur Hybrid mengikuti temuan bahwa gabungan representasi "
          "kontekstual dan *attention* membantu klasifikasi teks medis [prabhakar2021; li2024]."),
    ("eq", "attention", "αₜ = softmax(wᵀhₜ),   c = Σₜ αₜhₜ,   ŷ = MLP([h_CLS ; c])"),
    ("p", "Hybrid kemudian disetel dengan *random search* 8 kandidat dari ruang *hidden size* {64, 128, 256}, *dropout* {0,1; "
          "0,3; 0,5}, *learning rate* {3×10⁻⁴; 10⁻³; 3×10⁻³}, dan *batch* {16, 32, 64}, dengan kandidat 0 berupa setelan "
          "bawaan. Pemilihan kandidat dilakukan di dalam setiap *fold* luar (*nested*), sehingga skor *fold* luar tetap menjadi "
          "estimasi yang jujur [bischl2023]."),

    ("h3", "2.4 Fine-tuning BART-large-MNLI"),
    ("p", "Model terakhir adalah BART-large yang telah dilatih pada *Multi-Genre Natural Language Inference* (MNLI) "
          "[lewis2020]. Pilihan ini didasari kemiripan tugasnya. Menentukan apakah sebuah narasi menggambarkan cedera, kerusakan "
          "alat, atau kematian pada dasarnya adalah pertanyaan inferensi: apakah teks ini mengimplikasikan hipotesis tertentu. "
          "Model NLI terbukti dapat dialihkan ke kurasi informasi klinis dari teks bebas [percha2021]. Kepala klasifikasi NLI "
          "diganti dengan kepala empat kelas, lalu seluruh bobot di-*fine-tune* selama 3 *epoch* dengan AdamW (*learning rate* "
          "10⁻⁵, *weight decay* 0,01), *batch* 8, *warmup* linear 10%, *gradient clipping* 1,0, presisi campuran (fp16), dan "
          "*loss* berbobot kelas. *Learning rate* kecil dan *warmup* dipilih untuk menjaga stabilitas *fine-tuning* pada data "
          "kecil [mosbach2021]."),

    ("h3", "2.5 Evaluasi dan uji beda"),
    ("p", f"Metrik utama adalah *macro-F1* ({E('macrof1')}), yaitu rata-rata F1 keempat kelas dengan bobot sama. Akurasi tidak "
          f"dipakai sebagai acuan utama karena model yang selalu menebak Injury sudah mencapai akurasi "
          f"{f(PF.loc['Mayoritas', 'uji_akurasi'])} di data uji, tetapi *macro-F1*-nya hanya {f(PF.loc['Mayoritas', 'uji_macro_f1'])} "
          f"[opitz2024]. *Precision* (P) dan *recall* (R) makro dilaporkan sebagai pelengkap."),
    ("eq", "macrof1", "F1_makro = (1/K) Σₖ 2·Pₖ·Rₖ / (Pₖ + Rₖ),   K = 4"),
    ("p", "Perbedaan antarmodel diuji pada prediksi 5 *fold* untuk empat pasangan yang mewakili setiap langkah alur: BoW lawan "
          "TF-IDF (dengan LR), BiLSTM lawan Hybrid, Hybrid lawan Hybrid + *tuning*, dan Hybrid + *tuning* lawan BART. Selang "
          "kepercayaan 95% dihitung dengan *bootstrap* per grup (4.000 ulangan), dan nilai p dihitung dengan uji permutasi yang "
          "menukar prediksi kedua model per grup (9.999 ulangan). Nilai p dikoreksi dengan metode Holm. Sebuah perbedaan "
          "dinyatakan bermakna jika p Holm < 0,05 dan selang kepercayaannya tidak memuat nol [rainio2024]."),

    ("h3", "2.6 Interpretasi dan pemeriksaan label"),
    ("p", "SHAP [lundberg2017] dipakai untuk dua model. Untuk TF-IDF + LR, nilai SHAP dihitung secara eksak dari koefisien model "
          "linear. Untuk BART, dipakai *partition explainer* dengan *masker* teks. Karena penjelasan pasca-hoc belum tentu setia "
          "pada perilaku model [madsen2023; lyu2024], penjelasan BART diuji dengan menghapus lima kata ber-SHAP tertinggi dari "
          "setiap laporan dan membandingkannya dengan penghapusan lima kata acak."),
    ("p", "Pemeriksaan label dilakukan dalam dua bagian. Pertama, 100 laporan diambil secara terstratifikasi (35 Injury, 30 "
          "Malfunction, 10 Death, 25 Other) lalu dilabeli ulang oleh kelompok tanpa melihat label pelapor maupun prediksi "
          "model. Kedua, seluruh 67 kesalahan BART di data uji dibaca dan dikategorikan menjadi model salah, label kemungkinan "
          "salah, keduanya tidak cocok, ambigu, atau informasi kurang. Pendekatan ini mengikuti pandangan bahwa ketidaksesuaian "
          "antara label dan prediksi yang yakin merupakan petunjuk adanya kesalahan label [northcutt2021; song2023; plank2022]."),

    ("h1", "Result"),
    ("p", "Seluruh eksperimen dijalankan dalam satu *notebook* di Kaggle dengan GPU, memakai *seed* 42 dan pembagian data "
          "yang sama untuk semua model. Hasil disajikan berurutan: eksplorasi data, perbandingan model, "
          "stabilitas antar-*fold* dan uji beda, kinerja per kelas, interpretasi, analisis kesalahan, dan pemeriksaan label."),
    ("h3", "Eksplorasi data"),
    ("p", f"{G('fig03_sebaran_kelas')} memperlihatkan ketimpangan kelas yang telah dibahas. Pola per tahunnya tidak "
          f"merata ({G('fig04_kelas_per_tahun')}). Laporan Other memuncak pada {A['other_puncak'][0]} ({A['other_puncak'][1]} laporan), lalu hampir hilang; hanya "
          f"{A['other_sejak_2011']} laporan Other yang tercatat sejak 2011. Sebaliknya, Malfunction meningkat tajam "
          f"pada 2025. Pergeseran ini mengisyaratkan bahwa makna “Other” bergantung pada kebiasaan pelaporan di suatu periode, "
          f"bukan semata-mata pada isi kejadian."),
    ("fig", "fig03_sebaran_kelas", "Sebaran kelas pada data final", 9.0),
    ("fig", "fig04_kelas_per_tahun", "Jumlah laporan per tahun untuk setiap kelas; garis putus-putus menandai batas 2010/2011", 15.0),
    ("p", f"Narasi umumnya pendek ({G('fig05_panjang_narasi')}). Median panjangnya {f(A['median_kata_kelas']['Injury'], 0)} kata "
          f"untuk Injury, {f(A['median_kata_kelas']['Malfunction'], 0)} untuk Malfunction, "
          f"{f(A['median_kata_kelas']['Death'], 0)} untuk Death, dan {f(A['median_kata_kelas']['Other'], 0)} untuk Other. Batas "
          f"256 *token* pada model *transformer* hanya tercapai oleh 250 dari {ribu(A['n'])} laporan "
          f"({p(250 / A['n'])}), sehingga pemotongan teks tidak banyak membuang informasi. *Wordcloud* per kelas ({G('fig06_wordcloud')}) menegaskan penanda leksikal dari "
          f"{T('karakteristik')}: *burn* dan *blister* menonjol di Injury dan Other, *seal*, *coil*, dan *cover* di Malfunction, "
          f"serta *expired* dan *passed* di Death. Kemiripan visual antara *wordcloud* Injury dan Other menjadi tanda awal bahwa "
          f"kedua kelas ini akan sulit dipisahkan."),
    ("fig", "fig05_panjang_narasi", "Sebaran jumlah kata narasi per kelas (tanpa *outlier*)", 10.0),
    ("fig", "fig06_wordcloud", "*Wordcloud* per kelas setelah kata pembocor label dan *stop words* dibuang", 15.0),

    ("h3", "Perbandingan model"),
    ("p", f"{T('perbandingan')} menyajikan kinerja semua model pada data uji. BART *fine-tune* unggul pada F1 "
          f"({f(bart['F1'])}) dan *recall* ({f(bart['R'])}). Model klasik menunjukkan pola yang khas: *precision*-nya tinggi "
          f"(TF-IDF + SVM {f(U.loc['TF-IDF + SVM', 'P'])}) tetapi *recall*-nya rendah ({f(U.loc['TF-IDF + SVM', 'R'])}), karena "
          f"kelas langka sering terlewat. NB berperilaku sebaliknya, dengan *recall* tinggi dan *precision* rendah. Model "
          f"*deep learning* menyeimbangkan keduanya."),
    ("tab", "perbandingan", "Comparison Method: *precision* (P), *recall* (R), dan F1 makro pada data uji "
                            f"({A['n_uji']} laporan)",
     ["No", "Method", "P", "R", "F1-Score"],
     [[str(i + 1), m.replace("fine-tune", "*fine-tune*").replace("tuning", "*tuning*"),
       f(U.loc[m, "P"]), f(U.loc[m, "R"]), f(U.loc[m, "F1"])] for i, m in enumerate(U.index)]
     + [[str(len(U) + 1), "*Baseline* mayoritas (selalu Injury)", f(uji_injury / 4), f(0.25),
         f(PF.loc["Mayoritas", "uji_macro_f1"])]],
     [1.0, 6.5, 2.2, 2.2, 2.4], {"tebal_baris": (11,)}),
    ("p", f"Karena data uji kecil, terutama kelas Death yang hanya berisi {A['uji_kelas']['Death']} laporan, peringkat pada data "
          f"uji perlu dibaca bersama hasil 5 *fold* ({T('perfold')} dan {G('fig07_per_kelompok')}). Pada 5 *fold*, BART tetap "
          f"teratas dengan *macro-F1* {f(PF.loc['BART fine-tune', 'cv_macro_f1'])} ± {f(PF.loc['BART fine-tune', 'cv_std'])}. "
          f"Hybrid ({f(PF.loc['BiomedBERT + Hybrid', 'cv_macro_f1'])}) jauh lebih baik dari BiLSTM "
          f"({f(PF.loc['BiomedBERT + BiLSTM', 'cv_macro_f1'])}) pada 5 *fold*, tetapi urutannya terbalik di data uji "
          f"({f(hyb['F1'])} lawan {f(bil['F1'])}). Pembalikan seperti ini wajar terjadi ketika satu atau dua kesalahan pada kelas "
          f"Death mengubah F1 kelas itu secara drastis, dan menjadi alasan mengapa pemilihan model didasarkan pada 5 *fold*, "
          f"bukan pada data uji."),
    ("tab", "perfold", "*Macro-F1* per *fold* (data latih) dan akurasi pada data uji",
     ["Model", "F1", "F2", "F3", "F4", "F5", "Rata-rata ± SD", "Akurasi uji"],
     [[m.replace("BiomedBERT + ", "").replace("fine-tune", "*fine-tune*").replace("tuning", "*tuning*"),
       *[f(A["per_fold"].loc[m, f"fold {k}"]) for k in range(1, 6)],
       f"{f(A['per_fold'].loc[m, 'rata-rata'])} ± {f(A['per_fold'].loc[m, 'std'])}", f(PF.loc[m, "uji_akurasi"])]
      for m in A["per_fold"].index],
     [3.6, 1.35, 1.35, 1.35, 1.35, 1.35, 2.75, 1.9], {"rata_kiri": (0,), "tebal_baris": (0,)}),
    ("fig", "fig07_per_kelompok", "*Macro-F1* rata-rata 5 *fold* per kelompok model; batang biru tua menandai yang terbaik "
                                  "di setiap kelompok", 16.0),

    ("h3", "Stabilitas antar-fold dan uji beda"),
    ("p", f"{G('fig08_sebaran_per_fold')} memperlihatkan bahwa BART tidak hanya unggul rata-rata, tetapi juga paling stabil "
          f"(SD {f(PF.loc['BART fine-tune', 'cv_std'])}), dengan *fold* terburuknya "
          f"({f(A['per_fold'].loc['BART fine-tune', 'fold 2'])}) masih di atas rata-rata semua model klasik. Hasil uji beda "
          f"({T('ujibeda')}) mendukung tiga langkah utama alur penelitian. TF-IDF lebih baik dari BoW pada LR, Hybrid lebih baik "
          f"dari BiLSTM, dan BART lebih baik dari Hybrid + *tuning*; ketiganya bermakna setelah koreksi Holm. Sebaliknya, "
          f"*tuning* Hybrid tidak memberi perbaikan yang berarti. Kandidat 5 (*hidden* 128, *dropout* 0,1, *learning rate* "
          f"3×10⁻³, *batch* 32) memang terpilih pada keenam pemilihan, tetapi selisihnya terhadap setelan bawaan hanya "
          f"{beda('BiomedBERT + Hybrid', 'BiomedBERT + Hybrid + tuning')[0]} dengan p Holm "
          f"{beda('BiomedBERT + Hybrid', 'BiomedBERT + Hybrid + tuning')[3]}. Setelan bawaan "
          f"ternyata sudah hampir sebaik kandidat terbaik."),
    ("fig", "fig08_sebaran_per_fold", "Sebaran *macro-F1* lima *fold* per model", 15.0),
    ("tab", "ujibeda", "Uji beda *macro-F1* pada 5 *fold* (*bootstrap* per grup dan uji permutasi, koreksi Holm)",
     ["Pasangan (A → B)", "Selisih B − A", "SK 95%", "p", "p Holm", "Bermakna"],
     [[f"{a.replace('BiomedBERT + ', '')} → {b.replace('BiomedBERT + ', '')}".replace("tuning", "*tuning*")
       .replace("fine-tune", "*fine-tune*"), *beda(a, b), "ya" if UB.loc[(a, b), "berbeda"] else "tidak"]
      for a, b in [("BoW + LR", "TF-IDF + LR"), ("BiomedBERT + BiLSTM", "BiomedBERT + Hybrid"),
                   ("BiomedBERT + Hybrid", "BiomedBERT + Hybrid + tuning"),
                   ("BiomedBERT + Hybrid + tuning", "BART fine-tune")]],
     [4.6, 2.0, 3.2, 1.6, 1.7, 2.0], {"rata_kiri": (0,)}),
    ("p", f"Keunggulan TF-IDF atas BoW konsisten dengan alasan pada {T('karakteristik')}. TF-IDF lebih baik pada NB, LR, dan "
          f"SVM; satu-satunya pengecualian adalah RF ({f(PF.loc['TF-IDF + RF', 'cv_macro_f1'])} lawan "
          f"{f(PF.loc['BoW + RF', 'cv_macro_f1'])}). Penjelasan yang paling mungkin, pohon keputusan membagi data "
          f"berdasarkan ambang nilai fitur, sehingga keuntungan utama TF-IDF, yaitu penyesuaian skala bobot antarkata, tidak "
          f"banyak berarti bagi RF."),

    ("h3", "Kinerja per kelas dan pergeseran waktu"),
    ("p", f"*Confusion matrix* BART ({G('fig09_confusion_matrix')}) memperlihatkan bahwa kesalahan terkonsentrasi di antara "
          f"Injury, Malfunction, dan Other. Pada 5 *fold*, F1 BART mencapai {f(PF.loc['BART fine-tune', 'f1_Injury'], 2)} untuk "
          f"Injury, {f(PF.loc['BART fine-tune', 'f1_Malfunction'], 2)} untuk Malfunction, "
          f"{f(PF.loc['BART fine-tune', 'f1_Death'], 2)} untuk Death, tetapi hanya {f(PF.loc['BART fine-tune', 'f1_Other'], 2)} "
          f"untuk Other ({G('fig10_f1_lr_vs_bart')}). Selisih terbesar terhadap TF-IDF + LR ada pada Death: "
          f"{f(PF.loc['BART fine-tune', 'f1_Death'], 2)} lawan {f(PF.loc['TF-IDF + LR', 'f1_Death'], 2)}. Dengan hanya 36 "
          f"contoh, model linear tidak mendapat cukup bukti untuk memberi bobot besar pada ungkapan kematian yang beragam, "
          f"sedangkan BART sudah membawa pemahaman bahasa dari pra-pelatihannya."),
    ("fig", "fig09_confusion_matrix", "*Confusion matrix* BART *fine-tune* pada 5 *fold* (kiri) dan data uji (kanan)", 15.5),
    ("fig", "fig10_f1_lr_vs_bart", "F1 per kelas pada 5 *fold*: TF-IDF + LR dibandingkan BART *fine-tune*", 11.0),
    ("p", f"Kelas Other perlu perhatian khusus. Jika F1 dipecah menurut periode ({G('fig11_f1_per_periode')}), F1 Other mencapai "
          f"{f(PER.loc['Other', 's.d. 2010'], 2)} untuk laporan sampai 2010, lalu anjlok menjadi "
          f"{f(PER.loc['Other', '2011-2019'], 2)} (2011–2019) dan {f(PER.loc['Other', '2020 ke atas'], 2)} (2020 ke atas). "
          f"Sebaliknya, F1 Injury dan Malfunction justru membaik pada periode terbaru. Model belajar bahwa “Other” adalah label "
          f"yang dipakai untuk laporan luka bakar pada era sebelum 2011, dan pola itu tidak berlaku lagi setelahnya."),
    ("fig", "fig11_f1_per_periode", "F1 BART per kelas menurut periode penerimaan laporan (prediksi 5 *fold*)", 10.5),

    ("h3", "Interpretasi SHAP"),
    ("p", f"Nilai SHAP rata-rata per kelas ({G('fig12_shap_lr')} dan {G('fig13_shap_bart')}) memperlihatkan perbedaan cara kedua "
          f"model mengambil keputusan. Untuk Malfunction dan Death, keduanya sepakat: *seal*, *lead*, dan *damaged* mendorong "
          f"Malfunction, sedangkan *expired*, *died*, dan *passed away* mendorong Death. Perbedaan muncul pada Other. Kata "
          f"terpenting TF-IDF + LR untuk Other adalah *pt*, *pt mr*, *notification*, dan *filed notification*, yaitu gaya "
          f"penulisan laporan lama, bukan isi kejadian. Pola seperti ini disebut *shortcut*, yaitu model memanfaatkan ciri pelapor. "
          f"BART lebih banyak bertumpu pada *burn* dan *blister* untuk Other, yang setidaknya merupakan isi kejadian, meskipun "
          f"tetap mencerminkan kebiasaan memberi label Other pada laporan luka bakar."),
    ("fig", "fig12_shap_lr", "Rata-rata nilai SHAP kata teratas per kelas untuk TF-IDF + LR", 13.5),
    ("fig", "fig13_shap_bart", "Rata-rata nilai SHAP kata teratas per kelas untuk BART *fine-tune*", 13.5),
    ("p", f"Contoh per laporan ({G('fig14_contoh_kasus')}) memperjelas pola tersebut. Pada laporan Death yang benar, *died*, "
          f"*cardiac*, dan *passed* memberi kontribusi terbesar. Narasi itu juga menyebut bahwa rumah sakit menilai "
          f"kejadian tersebut tidak berhubungan dengan *scanner*, jadi label Death di sini mengikuti fakta kematian, bukan "
          f"keterlibatan alat. Pada laporan Other yang diprediksi Injury, kata *burn* dan *blister* justru menarik prediksi "
          f"menjauhi Injury, karena dalam data latih kedua kata itu sering berlabel Other. Uji hapus kata menunjukkan bahwa "
          f"penjelasan ini setia pada perilaku model: menghapus lima kata ber-SHAP tertinggi menurunkan skor kelas prediksi "
          f"rata-rata {f(SH.iloc[0, 0], 2)} poin *logit* dan menjatuhkan {f(SH.iloc[0, 1], 1)}% skor di bawah 0,5, sedangkan lima "
          f"kata acak hanya menurunkan {f(SH.iloc[1, 0], 2)} poin ({f(SH.iloc[1, 1], 1)}%)."),
    ("fig", "fig14_contoh_kasus", "Narasi dan nilai SHAP BART untuk tiga laporan data uji: Death benar, Other diprediksi "
                                  "Injury, dan Malfunction diprediksi Injury", 15.5),

    ("h3", "Analisis kesalahan"),
    ("p", f"BART salah pada {A['n_salah']} dari {A['n_uji']} laporan uji ({p(A['n_salah'] / A['n_uji'])}). Pasangan yang paling "
          f"sering tertukar adalah Malfunction → Injury ({PS.loc[('Malfunction', 'Injury')]} laporan), Injury → Other "
          f"({PS.loc[('Injury', 'Other')]}), Other → Injury ({PS.loc[('Other', 'Injury')]}), dan Injury → Malfunction "
          f"({PS.loc[('Injury', 'Malfunction')]}). Hanya {PS.loc[('Death', 'Injury')] + PS.loc[('Injury', 'Death')]} kesalahan melibatkan Death. Banyak laporan Malfunction yang "
          f"diprediksi Injury sebenarnya menyebut gejala pada pasien, seperti laporan 18570131 pada {G('fig14_contoh_kasus')} "
          f"yang mencatat luka bakar 2 cm. Keyakinan model juga informatif ({G('fig15_keyakinan')}): median skor prediksi yang "
          f"benar {f(A['median_yakin_benar'])}, sedangkan yang salah {f(A['median_yakin_salah'])}. Selisih ini berguna untuk "
          f"penyaringan, tetapi banyak kesalahan tetap memiliki skor tinggi, sehingga skor saja tidak cukup untuk menandai "
          f"semua kasus bermasalah."),
    ("fig", "fig15_keyakinan", "Sebaran skor keyakinan BART untuk prediksi benar dan salah pada data uji", 13.0),

    ("h3", "Pemeriksaan label manual"),
    ("p", f"Hasil pelabelan ulang 100 laporan ditunjukkan pada {G('fig16_cek_label_manual')}. Label pelapor untuk Injury "
          f"({f(CK.loc['Injury', '% cocok'], 1)}% cocok) dan Death ({f(CK.loc['Death', '% cocok'], 1)}%, 8 dari 9 laporan yang "
          f"dapat dinilai) umumnya sesuai dengan penilaian kelompok, Malfunction cukup sesuai "
          f"({f(CK.loc['Malfunction', '% cocok'], 1)}%), tetapi Other hanya {f(CK.loc['Other', '% cocok'], 1)}%: "
          f"{A['other_ke_injury']} dari 25 laporan Other dinilai sebagai Injury, sebagian besar karena menggambarkan luka bakar "
          f"pada pasien. Secara keseluruhan, kesesuaian mentah {p(A['cocok_mentah'])}, kesesuaian tertimbang menurut ukuran "
          f"kelas {p(A['cocok_timbang'])}, dan kappa Cohen {f(A['kappa_manual'])}."),
    ("fig", "fig16_cek_label_manual", "Persentase label pelapor yang sesuai dengan penilaian kelompok per kelas", 10.0),
    ("p", f"Perbandingan model terhadap dua acuan ({T('acuan')}) memperlihatkan konsekuensinya. Terhadap label pelapor, BART "
          f"mencapai *macro-F1* {f(MM.loc[('BART fine-tune', 'pelapor'), 'macro_f1'])}; terhadap label kelompok, nilainya turun "
          f"menjadi {f(MM.loc[('BART fine-tune', 'manual'), 'macro_f1'])}. Penurunan ini wajar, karena model dilatih untuk "
          f"meniru label pelapor, termasuk kebiasaan memberi label Other pada luka bakar. Pada {A['n_beda']} laporan yang labelnya "
          f"diperdebatkan, BART mengikuti kelompok pada {A['beda_ikut_manual']} laporan dan mengikuti pelapor pada "
          f"{A['beda_ikut_pelapor']} laporan."),
    ("tab", "acuan", "Kinerja model pada 100 laporan sampel terhadap label pelapor dan label kelompok",
     ["Model", "Acuan", "Akurasi", "*Macro-F1*", "Kappa"],
     [[m.replace("fine-tune", "*fine-tune*"), {"pelapor": "Pelapor", "manual": "Kelompok"}[a],
       f(MM.loc[(m, a), "akurasi"]), f(MM.loc[(m, a), "macro_f1"]), f(MM.loc[(m, a), "kappa"])]
      for m in ["BART fine-tune", "TF-IDF + LR"] for a in ["pelapor", "manual"]],
     [4.2, 2.6, 2.2, 2.2, 2.2], {"rata_kiri": (0,)}),
    ("p", f"Pemeriksaan 67 kesalahan BART ({G('fig17_kategori_kesalahan')}) memberi gambaran yang serupa. Sebanyak "
          f"{int(KT.loc['Label kemungkinan salah', 'jumlah'])} kesalahan ({f(KT.loc['Label kemungkinan salah', 'persen'], 1)}%) "
          f"dinilai sebagai label yang kemungkinan salah: prediksi BART lebih sesuai dengan narasi daripada label pelapor. "
          f"Kesalahan model yang sebenarnya berjumlah {int(KT.loc['Model salah', 'jumlah'])} "
          f"({f(KT.loc['Model salah', 'persen'], 1)}%), didominasi laporan luka bakar berlabel Injury yang diprediksi Other atau "
          f"Malfunction. Sisanya adalah kasus yang tidak cocok dengan keduanya ({int(KT.loc['Keduanya tidak cocok', 'jumlah'])}), "
          f"ambigu ({int(KT.loc['Ambigu', 'jumlah'])}), atau kurang informasi ({int(KT.loc['Informasi kurang', 'jumlah'])}). "
          f"Median skor keyakinan pada kelompok label kemungkinan salah ({f(KT.loc['Label kemungkinan salah', 'median_skor'])}) "
          f"lebih tinggi dibanding kelompok model salah ({f(KT.loc['Model salah', 'median_skor'])}). Jika kesalahan yang "
          f"bersumber dari label dihitung benar, akurasi uji naik dari {f(bart['akurasi'])} menjadi {f(A['akurasi_batas_atas'])}. Angka ini merupakan "
          f"batas atas kasar, bukan klaim kinerja."),
    ("fig", "fig17_kategori_kesalahan", "Kategori 67 kesalahan BART pada data uji berdasarkan pembacaan kelompok", 13.0),

    ("h1", "Discussion"),
    ("p", "Temuan pertama menyangkut pilihan representasi. TF-IDF dipilih karena narasi MAUDE "
          "memiliki penanda kelas yang leksikal, kata templat yang muncul di semua kelas, dan panjang yang sangat bervariasi. "
          "Ketiga ciri itu tepat menjadi sasaran IDF, *sublinear tf*, dan normalisasi L2. Perbandingan dengan BoW, yang "
          "pengaturannya disamakan, menunjukkan selisih bermakna pada LR. Hasil ini sejalan dengan survei yang menempatkan TF-IDF "
          "sebagai *baseline* yang kuat [li2022; taha2024]. Meski begitu, SHAP memperlihatkan bahwa representasi yang baik secara "
          "statistik tetap dapat menangkap *shortcut*. Bobot tinggi pada *pt filed notification* untuk Other dan kemunculan "
          f"*philips* di {pct('philips', 'Malfunction', 0)} laporan Malfunction menunjukkan bahwa model klasik "
          "ikut mengenali identitas dan gaya pelapor."),
    ("p", "Temuan kedua adalah alasan keunggulan BART. *Embedding* BiomedBERT yang dibekukan sudah memperbaiki kelas Death, tetapi "
          "*fine-tuning* seluruh bobot BART memberi lompatan berikutnya yang bermakna secara statistik. Kami menduga dua hal "
          "berperan: pra-pelatihan NLI yang dekat dengan bentuk tugas ini [percha2021], dan kemampuan menyesuaikan seluruh "
          "representasi dengan bahasa laporan MAUDE yang penuh singkatan seperti *pt* dan *unk*. Temuan ini sejalan dengan "
          "keunggulan representasi kontekstual yang dilaporkan [@chen2023] dan keberhasilan BERT pada laporan insiden yang kecil "
          "dan timpang [wangmagrabi2025]. Sebaliknya, *tuning* Hybrid tidak memberi perbaikan berarti, yang menunjukkan bahwa "
          "batas kinerja model berbasis *embedding* beku lebih ditentukan oleh representasinya daripada oleh *hyperparameter* "
          "kepala klasifikasinya."),
    ("p", "Temuan ketiga, dan menurut kami yang paling penting, adalah bahwa sebagian besar sisa kesalahan berasal dari label. "
          "Kelas Other praktis hilang setelah 2011, F1-nya runtuh pada periode terbaru, dan 21 dari 25 laporan Other yang "
          "diperiksa ternyata menggambarkan cedera. Ini konsisten dengan temuan [@lalani2021] bahwa kode *event_type* MAUDE tidak "
          "selalu mencerminkan isi narasi, dan dengan pandangan bahwa variasi label perlu diperlakukan sebagai bagian "
          "dari data [plank2022]. Model tidak semestinya dipakai untuk menggantikan label pelapor, tetapi untuk "
          "menandai laporan yang label dan narasinya tidak konsisten, terutama ketika model sangat yakin. Pendekatan ini sejalan "
          "dengan *confident learning* [northcutt2021]. Dengan cara ini, petugas surveilans dapat memusatkan pembacaan pada "
          "laporan yang paling mungkin salah kode, termasuk laporan luka bakar yang tercatat sebagai Other."),
    ("p", "Penelitian ini memiliki beberapa keterbatasan. Pemeriksaan label dilakukan oleh satu kelompok mahasiswa, bukan pakar "
          "keselamatan MRI, dan hanya mencakup 100 laporan (90 di antaranya berasal dari data latih dengan prediksi 5 *fold*). "
          "Data uji kecil, khususnya untuk Death, sehingga angka per kelas di data uji memiliki ketidakpastian besar. Pembagian "
          "data bersifat acak per grup, bukan berdasarkan waktu, padahal pergeseran kelas Other menunjukkan bahwa evaluasi "
          "temporal seperti yang disarankan [@agarwal2026] akan memberi gambaran yang lebih realistis. Terakhir, SHAP pada BART "
          "telah diuji dengan penghapusan kata, tetapi uji kesetiaan yang lebih lengkap tetap diperlukan [lyu2024]."),

    ("h1", "Conclusion"),
    ("p", f"Penelitian ini mengklasifikasikan jenis kejadian laporan insiden MRI dari FDA MAUDE ke dalam empat kelas. Pemilihan "
          f"TF-IDF sebagai representasi utama model klasik didasarkan pada karakteristik narasi yang diukur langsung, dan "
          f"keunggulannya atas BoW terbukti bermakna. BART-large-MNLI yang di-*fine-tune* menjadi model terbaik dengan "
          f"*macro-F1* {f(PF.loc['BART fine-tune', 'cv_macro_f1'])} pada 5 *fold* dan {f(bart['F1'])} pada data uji, serta "
          f"lebih baik secara bermakna daripada model berbasis *embedding* BiomedBERT. Pemeriksaan manual menunjukkan bahwa "
          f"hampir separuh kesalahan model kemungkinan bersumber dari label pelapor, terutama kelas Other yang sebagian besar "
          f"berisi laporan cedera luka bakar dari era sebelum 2011."),
    ("p", "Penelitian lanjutan dapat menempuh tiga arah. Pertama, evaluasi berbasis waktu untuk mengukur ketahanan model terhadap "
          "perubahan kebiasaan pelaporan. Kedua, pelabelan ulang kelas Other oleh pakar keselamatan MRI, yang dilanjutkan dengan "
          "*confident learning* untuk membersihkan label secara sistematis. Ketiga, perluasan ke klasifikasi multilabel dan "
          "pemanfaatan model bahasa besar untuk mengode mekanisme bahaya, seperti termal, proyektil, atau akustik, sejalan dengan "
          "arah [@li2026] dan [@agarwal2026]."),

    ("h1", "References"),
    ("refs",),
]


def kunci_dipakai():
    teks = " ".join(str(x) for b in BLOK for x in b[1:] if isinstance(x, str)) + " ".join(ABSTRAK.values())
    for b in BLOK:
        if b[0] == "tab":
            teks += " ".join(" ".join(r) for r in b[4])
    return {k.lstrip("@") for grup in re.findall(r"\[(@?[a-z0-9_]+(?:;\s*@?[a-z0-9_]+)*)\]", teks)
            for k in re.split(r";\s*", grup)}
