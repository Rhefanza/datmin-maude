# Dasar paper untuk setiap metode (notebook 10)

Disusun 9 Desember 2026. Notebook acuan:
`10. percobaaan embedding deep learning lainnya.ipynb`.

Dokumen ini memetakan literatur yang dibahas dalam percakapan untuk
mendukung keputusan metodologis pada eksperimen E1--E7 klasifikasi
narasi insiden keselamatan MRI dari FDA MAUDE.

## Catatan penggunaan dan verifikasi

-   Rentang literatur yang diminta: **2021--2026**.
-   **A (abstrak/metadata):** informasi bibliografi atau ringkasan yang
    tersedia telah diperiksa, tetapi isi penuh belum diverifikasi secara
    menyeluruh.
-   **T (teks penuh):** klaim spesifik sebaiknya hanya dipakai setelah
    pembaca memeriksa teks penuh.
-   **M (metadata/model card):** informasi berasal dari metadata
    publikasi atau model card; jangan mengutip sebagai bukti hasil
    eksperimen tanpa pemeriksaan sumber.
-   Daftar di bawah merekam 18 rujukan yang sebelumnya disarankan.
    Sebelum naskah akhir diserahkan, buka DOI/laman penerbit dan
    cocokkan kembali judul, penulis, tahun, volume, halaman, serta klaim
    yang akan dikutip. Jangan menganggap semua uraian ringkas di sini
    sudah merupakan verifikasi teks penuh.
-   Paper yang berupa review atau scoping review dapat dipakai untuk
    konteks dan pemetaan bidang, tetapi bukan sebagai bukti eksperimen
    primer.
-   Klaim tentang kemampuan model pada dataset MAUDE/MRI harus dibatasi
    pada tugas dan label yang benar-benar diuji oleh paper sumber.

**Arti kolom "Hubungan":** - **Sama:** rancangan penelitian menggunakan
pendekatan yang sejenis. - **Modifikasi:** pendekatan diadaptasi;
perbedaannya harus dijelaskan. - **Pendukung konsep:** mendukung prinsip
umum, bukan konfigurasi persis. - **Konteks:** membantu menjelaskan
domain, dataset, atau urgensi.

## 1. Urgensi dan penelitian terkait MAUDE / MRI safety

  --------------------------------------------------------------------------------------------------------
  Klaim di laporan  Paper dasar                                       Hubungan           Cek
  ----------------- ------------------------------------------------- ------------------ -----------------
  Narasi insiden    Lee dkk. (2026), *A semi-automated natural        Konteks domain     T --- periksa
  MRI dari MAUDE    language processing-based analytical pipeline for paling dekat.      teks penuh
  dapat dianalisis  identifying structural shifts in MRI safety       Studi ini          
  secara sistematis incidents: an analysis of FDA MAUDE reports       menggunakan        
  untuk memahami    (2018--2024)*, *Journal of Analytical Science and pipeline           
  pola keselamatan  Technology*, 17, Article 33.                      semi-otomatis dan  
  dan perubahan     <https://doi.org/10.1186/s40543-026-00559-8>      telaah pakar;      
  jenis insiden.                                                      bukan pembanding   
                                                                      langsung untuk     
                                                                      klasifikasi        
                                                                      supervised empat   
                                                                      kelas.             

  Clinical language Luschi, Nesi, & Iadanza (2023), *Evidence-based   Konteks dan        A/T --- cek
  model dapat       clinical engineering: Health information          metode: penggunaan detail eksperimen
  diterapkan pada   technology adverse events identification and      Bio_ClinicalBERT   
  klasifikasi       classification with natural language processing*, pada laporan       
  laporan adverse   *Heliyon*, 9(11), e21723.                         MAUDE. Target      
  event dari FDA    <https://doi.org/10.1016/j.heliyon.2023.e21723>   penelitian berbeda 
  MAUDE.                                                              dari empat label   
                                                                      proyek ini.        

  Laporan           Wang dkk. (2024), *Automating the Identification  Konteks MAUDE dan  A
  keselamatan       of Safety Events Involving Machine                rare-event         
  perangkat medis   Learning-Enabled Medical Devices*, *Studies in    classification;    
  dapat disaring    Health Technology and Informatics*, 310,          bukan model MRI    
  menggunakan       604--608. <https://doi.org/10.3233/SHTI231036>    empat kelas.       
  klasifikasi teks                                                                       
  dan dievaluasi                                                                         
  pada data                                                                              
  eksternal.                                                                             

  Laporan           Wunnava dkk. (2024), *Development of a Benchmark  Konteks dataset    A --- cocokkan
  medical-device    Corpus for Medical Device Adverse Event           dan NLP            metadata
  adverse events    Detection*, Proceedings of the First Workshop on  medical-device     prosiding
  dapat dijadikan   Patient-Oriented Language Processing (CL4Health), adverse events.    
  korpus untuk      240--245. [ACL                                                       
  pengembangan NLP  Anthology](https://aclanthology.org/)                                
  dan anotasi                                                                            
  informasi.                                                                             
  --------------------------------------------------------------------------------------------------------

## 2. Biomedical pretrained Transformer

  -------------------------------------------------------------------------------------------------------------
  Metode kita              Paper dasar                                      Hubungan          Cek
  ------------------------ ------------------------------------------------ ----------------- -----------------
  Membandingkan encoder    Gu dkk. (2021), *Domain-Specific Language Model  Pendukung konsep: A/T
  biomedical dengan korpus Pretraining for Biomedical Natural Language      domain            
  pretraining berbeda      Processing*, *ACM Transactions on Computing for  pretraining       
  (misalnya                Healthcare*, 3(1).                               memengaruhi       
  PubMedBERT/BiomedBERT,   <https://doi.org/10.1145/3458754>                representasi      
  BioBERT, dan                                                              untuk tugas       
  ClinicalBERT).                                                            biomedical NLP.   
                                                                            Pastikan penamaan 
                                                                            model di notebook 
                                                                            cocok dengan      
                                                                            checkpoint yang   
                                                                            benar-benar       
                                                                            dipakai.          

  Membandingkan frozen     Tinn dkk. (2023), *Fine-tuning Large Neural      Pendukung konsep  A/T
  encoder dengan           Language Models for Biomedical Natural Language  untuk menguji     
  fine-tuning pada data    Processing*, *Patterns*, 4(4), 100729.           pembaruan bobot   
  biomedical berlabel      <https://doi.org/10.1016/j.patter.2023.100729>   encoder dan       
  terbatas.                                                                 stabilitas        
                                                                            fine-tuning.      
                                                                            Tidak berarti     
                                                                            frozen selalu     
                                                                            lebih baik.       

  Penggunaan Transformer   Yang dkk. (2021), *Transformers-sklearn: A       Pendukung konsep  A
  untuk medical language   Toolkit for Medical Language Understanding with  penerapan         
  understanding dan tugas  Transformer-Based Models*, *BMC Medical          Transformer pada  
  klasifikasi teks medis.  Informatics and Decision Making*, 21, 90.        medical NLP.      
                           <https://doi.org/10.1186/s12911-021-01459-0>                       
  -------------------------------------------------------------------------------------------------------------

### Argumen metode

Biomedical pretrained language models dipilih karena narasi insiden MRI
mengandung istilah medis dan teknis. Membandingkan beberapa encoder
memungkinkan penelitian menguji apakah perbedaan sumber korpus
pretraining menghasilkan representasi yang lebih sesuai. Eksperimen
frozen mengisolasi penggunaan representasi yang telah dipelajari,
sedangkan fine-tuning mengizinkan encoder beradaptasi pada data tugas.

## 3. Sentence-level embedding

  ---------------------------------------------------------------------------------------------------------
  Metode kita         Paper dasar                                      Hubungan           Cek
  ------------------- ------------------------------------------------ ------------------ -----------------
  Sentence/document   Zhao dkk. (2021), *Sentence Representation with  Pendukung konsep   A
  embedding untuk     Manifold Learning for Biomedical Texts*,         representasi       
  merepresentasikan   *Knowledge-Based Systems*, 218, 106869.          tingkat kalimat    
  teks biomedical     <https://doi.org/10.1016/j.knosys.2021.106869>   untuk teks         
  dalam satu vektor.                                                   biomedical.        
                                                                       Periksa detail     
                                                                       tugas dan metode   
                                                                       sebelum menyebut   
                                                                       hasil spesifik.    

  Evaluasi            Wang dkk. (2022), *Manifold Biomedical Text      Pendukung konsep   A
  representasi        Sentence Embedding*, *Neurocomputing*, 492,      sentence           
  sentence embedding  117--125.                                        representation     
  untuk teks          <https://doi.org/10.1016/j.neucom.2022.04.009>   pada teks          
  biomedical.                                                          biomedical.        

  Rujukan yang        Deka, Jurek-Loughrey, & Deepak (2021),           Konteks            M --- periksa
  dicantumkan oleh    *Unsupervised Keyword Combination Query          model/provenance   model card dan
  pembuat model       Generation from Online Health Related Content    sebagaimana        paper
  SBioBERT terkait    for Evidence-Based Fact Checking*, Proceedings   disebut dalam      
  konten kesehatan    of iiWAS 2021, 267--277.                         model card; bukan  
  dan pembentukan     <https://doi.org/10.1145/3487664.3487701>        bukti langsung     
  query.                                                               kinerja SBioBERT   
                                                                       untuk klasifikasi  
                                                                       insiden MRI.       
  ---------------------------------------------------------------------------------------------------------

### Catatan khusus E5

Model yang dibahas sebelumnya adalah
`pritamdeka/S-BioBert-snli-multinli-stsb`. Sebelum finalisasi, pastikan
repository model, nama checkpoint, model card, pooling, dimensi
embedding, dan batas token yang benar-benar digunakan di notebook.

Jika model membatasi input lebih pendek daripada encoder lain, perbedaan
hasil E5 dapat dipengaruhi truncation. Karena itu, hasil E5 tidak boleh
langsung ditafsirkan sebagai bukti bahwa sentence embedding lebih buruk
atau lebih baik tanpa membahas perbedaan panjang konteks.

## 4. BiLSTM dan Attention

  ---------------------------------------------------------------------------------------------------------
  Metode kita       Paper dasar                                    Hubungan               Cek
  ----------------- ---------------------------------------------- ---------------------- -----------------
  BiLSTM dan        Alfattni dkk. (2021), *Attention-Based         Pendukung konsep       A --- verifikasi
  attention untuk   Bidirectional Long Short-Term Memory Networks  BiLSTM-attention pada  judul/metadata
  menangkap         for Extracting Temporal Relationships from     teks klinis; tugasnya  
  informasi         Clinical Discharge Summaries*, *Journal of     bukan klasifikasi      
  kontekstual dua   Biomedical Informatics*, 123, 103915.          MAUDE MRI.             
  arah pada teks    <https://doi.org/10.1016/j.jbi.2021.103915>                           
  klinis.                                                                                 

  Kombinasi         *Contextual Classification of Clinical Records Pendukung arsitektur   M/A
  contextual BERT   with Bidirectional Long Short-Term Memory      hybrid                 
  dan BiLSTM untuk  (Bi-LSTM) and Bidirectional Encoder            Transformer--BiLSTM.   
  klasifikasi       Representations from Transformers (BERT)       Pastikan metadata      
  catatan klinis.   Model* (2024).                                 penulis dan jurnal     
                    <https://doi.org/10.1111/coin.12692>           dari DOI sebelum       
                                                                   sitasi.                

  Perbandingan      Metzner dkk. (2024), *Attention Mechanisms in  Pendukung konsep       M/A
  mekanisme         Clinical Text Classification: A Comparative    attention pada         
  attention pada    Evaluation*, *IEEE Journal of Biomedical and   clinical text          
  klasifikasi teks  Health Informatics*, 28(4), 2247--2258.        classification.        
  klinis.           <https://doi.org/10.1109/JBHI.2024.3355951>                           

  BiLSTM dengan     Kolukula dkk. (2024), *Processing of Clinical  Pendukung konsep       M/A
  feedback          Notes for Efficient Diagnosis with Feedback    BiLSTM-attention pada  
  attention untuk   Attention-Based BiLSTM*, *Medical & Biological catatan klinis; bukan  
  pemrosesan        Engineering & Computing*, 62(10), 3193--3208.  bukti langsung untuk   
  catatan klinis.   <https://doi.org/10.1007/s11517-024-03126-8>   konfigurasi notebook.  
  ---------------------------------------------------------------------------------------------------------

### Argumen metode

E6 menggunakan contextual token embedding dari encoder yang dibekukan,
lalu mempelajari urutan token dengan BiLSTM dan merangkum informasi
melalui attention. E7 menggunakan pendekatan hybrid serupa tetapi
encoder ikut di-fine-tune. Desain ini menguji apakah sequence learning
memberi informasi tambahan dibanding pooled embedding, serta apakah
adaptasi encoder memberi manfaat tambahan.

## 5. Classifier: Logistic Regression dan MLP

  --------------------------------------------------------------------------------------------------------------------------------------------
  Metode kita       Paper dasar                                                                            Hubungan          Cek
  ----------------- -------------------------------------------------------------------------------------- ----------------- -----------------
  Logistic          Yang dkk. (2021), *Transformers-sklearn*.                                              Pendukung         A
  Regression        [https://doi.org/10.1186/s12911-021-01459-0](https://doi.org/10.1186/s12911-01459-0)   penggunaan        
  sebagai baseline                                                                                         baseline          
  linear pada                                                                                              classifier pada   
  frozen embedding.                                                                                        medical NLP;      
                                                                                                           bukan bukti       
                                                                                                           langsung bahwa LR 
                                                                                                           terbaik.          

  MLP sebagai       Gu dkk. (2021) dan Tinn dkk. (2023).                                                   Pendukung konteks A/T
  classifier                                                                                               pemanfaatan       
  non-linear pada                                                                                          representasi      
  frozen embedding.                                                                                        pretrained dan    
                                                                                                           pembelajaran      
                                                                                                           downstream.       
                                                                                                           Perbandingan      
                                                                                                           LR--MLP pada      
                                                                                                           embedding proyek  
                                                                                                           harus ditentukan  
                                                                                                           dari eksperimen   
                                                                                                           sendiri.          
  --------------------------------------------------------------------------------------------------------------------------------------------

### Argumen metode

E1 dan E2 menggunakan representasi BiomedBERT yang sama, tetapi
classifier berbeda. Perbandingan ini membantu mengisolasi pengaruh
classifier linear (Logistic Regression) dan classifier neural non-linear
(MLP) terhadap pemanfaatan embedding.

## 6. Ketidakseimbangan kelas dan evaluasi

  ------------------------------------------------------------------------------------------------------
  Metode kita       Paper dasar                                      Hubungan          Cek
  ----------------- ------------------------------------------------ ----------------- -----------------
  Class weighting   Blanchard dkk. (2022), *A Keyword-Enhanced       Pendukung konsep  A/T
  dan evaluasi      Approach to Handle Class Imbalance in Clinical   class imbalance   
  kelas minoritas   Text Classification*, *IEEE Journal of           dan evaluasi per  
  pada clinical     Biomedical and Health Informatics*, 26(6),       kelas. Periksa    
  text              2796--2803.                                      apakah metode     
  classification.   <https://doi.org/10.1109/JBHI.2022.3141976>      class weighting   
                                                                     yang diklaim      
                                                                     memang diuji      
                                                                     dalam paper.      

  Konteks metode    Murphy dkk. (2023), *Adverse Drug Event          Review untuk      A
  supervised NLP    Detection Using Natural Language Processing: A   konteks bidang    
  untuk deteksi     Scoping Review of Supervised Learning Methods*,  dan tantangan     
  adverse drug      *PLOS ONE*, 18(1), e0279842.                     evaluasi; bukan   
  events.           <https://doi.org/10.1371/journal.pone.0279842>   penelitian        
                                                                     primer.           
  ------------------------------------------------------------------------------------------------------

### Argumen evaluasi

Macro-F1 menghitung rata-rata F1 setiap kelas dengan bobot yang sama.
Metrik ini relevan ketika distribusi kelas tidak seimbang karena kelas
minoritas tetap berkontribusi setara pada skor agregat. Laporkan juga
precision, recall, dan F1 per kelas, confusion matrix, serta accuracy
sebagai metrik pelengkap.

## 7. Cleaning, duplikasi, dan pencegahan data leakage

  -------------------------------------------------------------------------------------------------------
  Metode kita       Paper dasar                                       Hubungan          Cek
  ----------------- ------------------------------------------------- ----------------- -----------------
  Menghindari       Kapoor & Narayanan (2023), *Patterns*,            Pendukung konsep  M/A
  penggunaan fitur  <https://doi.org/10.1016/j.patter.2023.100804>    data leakage.     
  yang tidak                                                          Pastikan metadata 
  tersedia pada                                                       judul/penulis     
  saat prediksi                                                       dari DOI sebelum  
  atau yang                                                           sitasi.           
  membocorkan                                                                           
  target.                                                                               

  Mengendalikan     Lee dkk. (2022), ACL,                             Pendukung konsep  A
  duplikasi dan     <https://doi.org/10.18653/v1/2022.acl-long.577>   dampak duplikasi  
  kemiripan teks                                                      pada evaluasi;    
  agar evaluasi                                                       metode deteksi di 
  tidak terlalu                                                       proyek dapat      
  optimistis.                                                         berbeda.          

  Memahami          Liu dkk. (2022), *"Note Bloat" Impacts Deep       Pendukung konsep  A/T
  redundansi atau   Learning-Based NLP Models for Clinical Prediction redundansi teks;  
  pengulangan       Tasks*, *Journal of Biomedical Informatics*, 133, bukan instruksi   
  konten dalam      104149.                                           untuk memakai     
  catatan klinis.   <https://doi.org/10.1016/j.jbi.2022.104149>       threshold         
                                                                      kemiripan         
                                                                      tertentu.         
  -------------------------------------------------------------------------------------------------------

### Argumen metode

Pemeriksaan duplikasi dan pemisahan grup kemiripan bertujuan mengurangi
kemungkinan narasi identik atau sangat mirip tersebar pada train,
validation, dan test. Threshold kemiripan yang digunakan dalam proyek
merupakan aturan operasional yang harus dijelaskan sebagai keputusan
berbasis data proyek, bukan angka universal yang ditetapkan paper.

## 8. Pemetaan paper terhadap eksperimen E1--E7

  --------------------------------------------------------------------------------
  Eksperimen        Konfigurasi       Rujukan utama     Argumen yang didukung
  ----------------- ----------------- ----------------- --------------------------
  E1                BiomedBERT        Gu dkk. (2021);   Representasi biomedical
                    Frozen + Logistic Yang dkk. (2021)  pretrained dan baseline
                    Regression                          linear.

  E2                BiomedBERT        Gu dkk. (2021);   Pemanfaatan embedding
                    Frozen + MLP      Tinn dkk. (2023)  dengan classifier
                                                        non-linear.

  E3                BioBERT Frozen +  Gu dkk. (2021)    Pengaruh domain
                    MLP                                 pretraining biomedical.

  E4                ClinicalBERT      Luschi dkk.       Representasi clinical
                    Frozen + MLP      (2023); Gu dkk.   language model dan
                                      (2021)            aplikasi pada MAUDE.

  E5                SBioBERT Sentence Zhao dkk. (2021); Representasi
                    Transformer + MLP Wang dkk. (2022); sentence/document-level.
                                      Deka dkk. (2021)  

  E6                BiomedBERT        Alfattni dkk.     Kontribusi sequence
                    Frozen + BiLSTM + (2021); paper     learning dan attention di
                    Attention         hybrid clinical   atas embedding beku.
                                      BERT--BiLSTM      
                                      (2024)            

  E7                BiomedBERT        Tinn dkk. (2023); Adaptasi encoder terhadap
                    Fine-tuned +      paper hybrid      tugas dan kombinasi
                    BiLSTM +          clinical          sequence learning.
                    Attention         BERT--BiLSTM      
                                      (2024)            
  --------------------------------------------------------------------------------

## 9. Research gap

Penelitian terdahulu telah menunjukkan bahwa NLP dan pretrained
clinical/biomedical language models dapat digunakan untuk menganalisis
laporan adverse events, termasuk laporan FDA MAUDE. Penelitian khusus
MRI safety juga telah menggunakan pendekatan analisis semi-otomatis.
Namun, masih terdapat ruang untuk mengevaluasi beberapa strategi
representasi teks secara komparatif pada klasifikasi kategori laporan
insiden MRI.

Penelitian ini membandingkan frozen biomedical embedding dengan
classifier linear dan non-linear, sentence-level embedding, contextual
token embedding yang diproses dengan BiLSTM-attention, serta konfigurasi
fine-tuned hybrid. Evaluasi menggunakan macro-F1 dan metrik per kelas
untuk memperhatikan distribusi kelas yang tidak seimbang. Pengendalian
kemiripan narasi dan pemisahan grup digunakan untuk mengurangi risiko
kebocoran data.

## 10. Batasan interpretasi

1.  Model memprediksi kategori laporan berdasarkan narasi dan label yang
    tersedia; model tidak menetapkan hubungan sebab-akibat antara
    perangkat MRI dan outcome pasien.
2.  Hasil pada dataset MAUDE tidak otomatis dapat digeneralisasi ke
    seluruh rumah sakit, perangkat, populasi, atau sistem pelaporan.
3.  Perbandingan E1--E7 hanya adil jika preprocessing, split, evaluasi,
    dan anggaran tuning dijelaskan secara transparan.
4.  Jika E6 dan E7 memiliki ukuran BiLSTM, dropout, atau konfigurasi
    training yang berbeda, perbedaan hasil tidak boleh diatribusikan
    hanya kepada frozen versus fine-tuning.
5.  Jika batas token E5 berbeda dari encoder lain, truncation harus
    dilaporkan sebagai keterbatasan perbandingan.
6.  Test set sebaiknya hanya digunakan untuk evaluasi final setelah
    pemilihan model berdasarkan validation selesai.

## 11. Daftar referensi ringkas

1.  Lee dkk. (2026). *A semi-automated natural language processing-based
    analytical pipeline for identifying structural shifts in MRI safety
    incidents: an analysis of FDA MAUDE reports (2018--2024).*
    https://doi.org/10.1186/s40543-026-00559-8
2.  Luschi, A., Nesi, P., & Iadanza, E. (2023). *Evidence-based clinical
    engineering: Health information technology adverse events
    identification and classification with natural language processing.*
    https://doi.org/10.1016/j.heliyon.2023.e21723
3.  Wang dkk. (2024). *Automating the Identification of Safety Events
    Involving Machine Learning-Enabled Medical Devices.*
    https://doi.org/10.3233/SHTI231036
4.  Wunnava dkk. (2024). *Development of a Benchmark Corpus for Medical
    Device Adverse Event Detection.* Proceedings of CL4Health.
5.  Gu dkk. (2021). *Domain-Specific Language Model Pretraining for
    Biomedical Natural Language Processing.*
    https://doi.org/10.1145/3458754
6.  Tinn dkk. (2023). *Fine-tuning Large Neural Language Models for
    Biomedical Natural Language Processing.*
    https://doi.org/10.1016/j.patter.2023.100729
7.  Yang dkk. (2021). *Transformers-sklearn: A Toolkit for Medical
    Language Understanding with Transformer-Based Models.*
    https://doi.org/10.1186/s12911-021-01459-0
8.  Zhao dkk. (2021). *Sentence Representation with Manifold Learning
    for Biomedical Texts.* https://doi.org/10.1016/j.knosys.2021.106869
9.  Wang dkk. (2022). *Manifold Biomedical Text Sentence Embedding.*
    https://doi.org/10.1016/j.neucom.2022.04.009
10. Deka, P., Jurek-Loughrey, A., & Deepak (2021). *Unsupervised Keyword
    Combination Query Generation from Online Health Related Content for
    Evidence-Based Fact Checking.*
    https://doi.org/10.1145/3487664.3487701
11. Alfattni dkk. (2021). *Attention-Based Bidirectional Long Short-Term
    Memory Networks for Extracting Temporal Relationships from Clinical
    Discharge Summaries.* https://doi.org/10.1016/j.jbi.2021.103915
12. *Contextual Classification of Clinical Records with Bidirectional
    Long Short-Term Memory (Bi-LSTM) and Bidirectional Encoder
    Representations from Transformers (BERT) Model* (2024).
    https://doi.org/10.1111/coin.12692
13. Metzner dkk. (2024). *Attention Mechanisms in Clinical Text
    Classification: A Comparative Evaluation.*
    https://doi.org/10.1109/JBHI.2024.3355951
14. Kolukula dkk. (2024). *Processing of Clinical Notes for Efficient
    Diagnosis with Feedback Attention-Based BiLSTM.*
    https://doi.org/10.1007/s11517-024-03126-8
15. Blanchard dkk. (2022). *A Keyword-Enhanced Approach to Handle Class
    Imbalance in Clinical Text Classification.*
    https://doi.org/10.1109/JBHI.2022.3141976
16. Murphy dkk. (2023). *Adverse Drug Event Detection Using Natural
    Language Processing: A Scoping Review of Supervised Learning
    Methods.* https://doi.org/10.1371/journal.pone.0279842
17. Kapoor & Narayanan (2023). *Patterns* (rujukan data leakage;
    verifikasi metadata judul/penulis).
    https://doi.org/10.1016/j.patter.2023.100804
18. Liu dkk. (2022). *"Note Bloat" Impacts Deep Learning-Based NLP
    Models for Clinical Prediction Tasks.*
    https://doi.org/10.1016/j.jbi.2022.104149

------------------------------------------------------------------------

**Catatan akhir:** dokumen ini merupakan peta literatur dan dasar
argumentasi metode, bukan pengganti pembacaan paper asli. Periksa
kembali setiap metadata dan klaim sebelum memasukkannya ke daftar
pustaka laporan akhir.
