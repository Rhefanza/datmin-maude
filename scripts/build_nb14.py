"""Generator notebook 14: semua kombinasi embedding × classifier dalam satu kernel (permintaan pengguna 3 Des 2026).

    python scripts/build_nb14.py   -> notebooks/14_grid_embedding_classifier.ipynb (TANPA keluaran; menolak menimpa notebook berkeluaran, kecuali --paksa)

Data: data/processed/data_nb13.csv (partisi nb10 + text_clean; dibuat scripts/build_nb13.py).
Run penuh (GPU Kaggle, dataset privat, perlu izin pengguna): python kaggle/run_kaggle_nb14.py --username mdevian -> outputs/nb14/
Tidak ada mode uji kilat (larangan pengguna).

Embedding: TF-IDF kata, BoW, TF-IDF karakter (vektor per laporan); BiomedBERT beku dan BART beku (vektor per token + mean pooling).
Classifier: NB, LR, SVM linear, RF (semua embedding); BiLSTM dan hybrid (hanya embedding per token).
Pembanding sistem utuh: BART fine-tune notebook 10 (fold identik).
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
assert (ROOT / "data/processed/data_nb13.csv").exists(), "jalankan dulu: python scripts/build_nb13.py"
CELLS = []
def md(s): CELLS.append(("md", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))


md(r'''
# 14 · Semua kombinasi embedding × classifier

Satu kernel, satu lingkungan, satu partisi. Setiap **kolom** = satu embedding yang sama untuk semua classifier (syarat asprak); setiap **baris** = satu classifier yang sama untuk semua embedding.

| Classifier ↓ / Embedding → | TF-IDF kata | BoW | TF-IDF karakter | BiomedBERT beku | BART beku |
|---|---|---|---|---|---|
| NB | ComplementNB | ComplementNB | ComplementNB | Gaussian NB | Gaussian NB |
| LR | ✓ | ✓ | ✓ | ✓ (mean pooling) | ✓ (mean pooling) |
| SVM linear | ✓ | ✓ | ✓ | ✓ (mean pooling) | ✓ (mean pooling) |
| RF | ✓ | ✓ | ✓ | ✓ (mean pooling) | ✓ (mean pooling) |
| BiLSTM | tidak berlaku | tidak berlaku | tidak berlaku | ✓ (per token) | ✓ (per token) |
| Hybrid: BiLSTM + attention + token awal | tidak berlaku | tidak berlaku | tidak berlaku | ✓ ([CLS]) | ✓ (`<s>`) |

**Pembanding sistem utuh:** BART fine-tune notebook 10 (embedding ikut dilatih, fold identik, prediksi dipakai ulang).

**Kenapa ada sel "tidak berlaku":** TF-IDF, BoW, dan TF-IDF karakter memberi satu vektor per laporan, bukan urutan vektor per kata, jadi BiLSTM tidak punya urutan untuk dibaca.

**NB:** ComplementNB untuk vektor hitungan/TF-IDF (nilai tidak negatif). Untuk embedding transformer dipakai Gaussian NB, karena nilainya bisa negatif.

**Protokol (sama dengan notebook 13)**
- Test = 534 laporan test notebook 08; dev = 3.070 laporan, 5 fold per grup (beku di CSV).
- Semua sel di-tuning dengan aturan sama: 3 fold grup di dalam data latih tiap fold luar, skor macro-F1. Untuk test, setelan dipilih ulang di dev lalu dilatih di seluruh dev.
- Neural: epoch 1–10, dipilih dari rata-rata macro-F1 fold dalam (seri = epoch lebih awal).
- Bobot kelas, tanpa augmentasi (keputusan 0b). Vektorisasi teks di-fit di dalam data latih.
- Pemilihan memakai CV; test hanya laporan.

**Membaca tabel:** dengan ±26 sel, beberapa sel pasti tampak unggul karena kebetulan. Uji formal hanya untuk kontras yang ditetapkan sebelum run (bagian 7); sel lain deskriptif.
''')

md("## 1. Setup dan data")
code(r'''
import os, re, gc, json, time, glob, random, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch, torch.nn as nn, sklearn, transformers
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB, GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from transformers import AutoModel, AutoTokenizer
from IPython.display import display
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

SEED, KELAS = 42, ["Injury", "Malfunction", "Death", "Other"]
LAB = {k: i for i, k in enumerate(KELAS)}
HF = {"BiomedBERT beku": ("microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext", False),
      "BART beku": ("facebook/bart-large-mnli", True)}          # (model, pakai encoder saja)
MAXLEN, EPOCH_MAKS = 256, 10
EMB_TEKS = ["TF-IDF kata", "BoW", "TF-IDF karakter"]; EMB_TR = list(HF); EMB_SEMUA = EMB_TEKS + EMB_TR
KLF_URUT = ["NB", "LR", "SVM linear", "RF", "BiLSTM", "Hybrid"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
assert dev == "cuda", "Notebook ini dijalankan di Kaggle GPU (python kaggle/run_kaggle_nb14.py)"

def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
OUT = Path("/kaggle/working") if KAGGLE else Path("../outputs/nb14")
TAB, FIG, PRED = OUT / "tables", OUT / "figures", OUT / "predictions"
for p in (TAB, FIG, PRED): p.mkdir(parents=True, exist_ok=True)
def cari(nama):
    c = glob.glob(f"/kaggle/input/**/{nama}", recursive=True) if KAGGLE else [str(p) for p in Path("..").glob(f"**/{nama}")]
    assert c, f"{nama} tidak ditemukan"
    return c[0]

df = pd.read_csv(cari("data_nb13.csv"), dtype={"mdr_report_key": str})
assert df.groupby("grup").split.nunique().max() == 1 and df[df.split == "dev"].groupby("grup").fold.nunique().max() == 1
y, F, G = df.label.map(LAB).values, df.fold.values, df.grup.values
DEV, TES = np.where(df.split == "dev")[0], np.where(df.split == "test")[0]
assert len(DEV) == 3070 and len(TES) == 534
FOLDS = range(5); yd, Fd = y[DEV], F[DEV]
print(dev, torch.cuda.get_device_name(0), "| dev", len(DEV), "| test", len(TES))
WAKTU, GERBANG = {}, {}

def f1_kelas(yt, yp):
    cm = np.bincount(yt * 4 + yp, minlength=16).reshape(4, 4); tp = np.diag(cm); d = cm.sum(0) + cm.sum(1)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)
mf = lambda yt, yp: f1_kelas(yt, yp).mean()
mf3 = lambda yt, yp: f1_kelas(yt, yp)[[0, 1, 3]].mean()
cvm = lambda p: float(np.mean([mf(yd[Fd == f], p[Fd == f]) for f in FOLDS]))

def lipat_dalam(tr):
    return list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(tr, y[tr], G[tr]))

def bar_labels(ax, fmt="{:.3f}"):
    for c in ax.containers:
        if hasattr(c, "datavalues"):
            ax.bar_label(c, labels=[fmt.format(v) for v in c.datavalues], fontsize=7, padding=2)

OOF, TEST, INFO = {}, {}, {}      # nama sel -> label prediksi (dev OOF / test); INFO -> embedding, classifier
''')

md(r'''
## 2. Ekstraksi BiomedBERT beku dan BART beku

Teks `text_tf`, maksimal 256 token, mode `eval`, forward fp32. Untuk BART dipakai keluaran **encoder**. Keluaran per token disimpan fp16 (untuk BiLSTM/hybrid) beserta panjang token nyata; mean pooling atas token nyata (untuk ML) dihitung dari forward yang sama.

**Gerbang (berhenti bila gagal):** mask berbentuk awalan (padding kanan) dan cosine per laporan antara pooling dari token fp16 dan fp32 ≥ 0,999.
''')
code(r'''
def ekstrak(nama):
    hf, enc_saja = HF[nama]; t0 = time.time(); set_seed()
    tok = AutoTokenizer.from_pretrained(hf); m = AutoModel.from_pretrained(hf)
    m = (m.get_encoder() if enc_saja else m).to(dev).eval()
    teks = df.text_tf.tolist(); N = len(teks); Hd = m.config.d_model if enc_saja else m.config.hidden_size
    Ht = np.zeros((N, MAXLEN, Hd), np.float16); Ln = np.zeros(N, np.int64)
    P32, P16 = np.zeros((N, Hd), np.float32), np.zeros((N, Hd), np.float32)
    urut = np.argsort([len(t) for t in teks])
    with torch.inference_mode():
        for i in range(0, N, 32):
            b = urut[i:i + 32]
            x = tok([teks[j] for j in b], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
            mk = x["attention_mask"]; L = mk.sum(1)
            assert (mk == (torch.arange(mk.shape[1], device=dev)[None] < L[:, None]).long()).all(), "mask bukan awalan"
            h = m(input_ids=x["input_ids"], attention_mask=mk).last_hidden_state.float()
            k = mk.unsqueeze(-1).float(); h16 = h.half()
            P32[b] = ((h * k).sum(1) / k.sum(1)).cpu().numpy(); P16[b] = ((h16.float() * k).sum(1) / k.sum(1)).cpu().numpy()
            h16 = h16.cpu().numpy(); Lc = L.cpu().numpy()
            for r, j in enumerate(b):
                Ht[j, :Lc[r]] = h16[r, :Lc[r]]; Ln[j] = Lc[r]
    del m; gc.collect(); torch.cuda.empty_cache()
    assert np.isfinite(P32).all() and np.isfinite(Ht).all() and (Ln > 0).all()
    cos = (P32 * P16).sum(1) / (np.linalg.norm(P32, axis=1) * np.linalg.norm(P16, axis=1))
    WAKTU[f"ekstraksi {nama}"] = time.time() - t0
    GERBANG[f"cosine_min {nama}"] = float(cos.min())
    print(f"{nama}: {WAKTU[f'ekstraksi {nama}']:.0f} dtk | dim {Hd} | tensor {Ht.nbytes / 2**30:.2f} GiB | median token {np.median(Ln):.0f} | cosine min {cos.min():.6f}", flush=True)
    assert cos.min() >= 0.999, f"Gerbang cosine gagal untuk {nama}"
    return Ht, Ln, P32

TOKEN, PANJANG, POOL = {}, {}, {}
for nama in EMB_TR:
    TOKEN[nama], PANJANG[nama], POOL[nama] = ekstrak(nama)
np.savez_compressed(OUT / "pooling.npz", **{re.sub(r"\W+", "_", k): v for k, v in POOL.items()}, id=df.mdr_report_key.values.astype(str))
''')

md(r'''
## 3. Classifier ML untuk kelima embedding

| Classifier | Embedding teks (TF-IDF kata, BoW, TF-IDF karakter) | Embedding transformer (mean pooling, dibakukan z-score) |
|---|---|---|
| NB | ComplementNB, `alpha` ∈ {0,1; 0,3; 1}, bobot sampel seimbang | Gaussian NB, `var_smoothing` ∈ {1e-9; 1e-6; 1e-3; 1e-1}, bobot sampel seimbang |
| LR (bobot kelas) | `C` ∈ {1; 10; 100} | `C` ∈ {0,001; 0,01; 0,1; 1} |
| SVM linear (bobot kelas) | `C` ∈ {0,1; 0,5; 1} | `C` ∈ {0,0001; 0,001; 0,01; 0,1} |
| RF (bobot kelas) | 300 pohon, `min_samples_leaf` ∈ {1; 2; 5} | 400 pohon, `min_samples_leaf` ∈ {1; 3; 8} |

Grid embedding teks = notebook 13; grid embedding transformer = notebook 12. Teks ML: `text_clean`. Vektorisasi kata: unigram + bigram, `min_df=2`, `max_df=0,9`, stop word bahasa Inggris (TF-IDF dengan `sublinear_tf`, BoW hitungan mentah). Karakter: `char_wb` 3–5, maks 200.000 fitur.
''')
code(r'''
VEK = {
    "TF-IDF kata": lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, stop_words="english"),
    "BoW": lambda: CountVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, stop_words="english"),
    "TF-IDF karakter": lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=200000),
}
KLF_TEKS = {
    "NB": (lambda: ComplementNB(), {"alpha": [0.1, 0.3, 1.0]}),
    "LR": (lambda: LogisticRegression(class_weight="balanced", max_iter=3000), {"C": [1.0, 10.0, 100.0]}),
    "SVM linear": (lambda: LinearSVC(class_weight="balanced", max_iter=20000, random_state=SEED), {"C": [0.1, 0.5, 1.0]}),
    "RF": (lambda: RandomForestClassifier(300, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1), {"min_samples_leaf": [1, 2, 5]}),
}
KLF_TR = {
    "NB": (lambda: GaussianNB(), {"var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]}),
    "LR": (lambda: LogisticRegression(class_weight="balanced", max_iter=3000), {"C": [0.001, 0.01, 0.1, 1.0]}),
    "SVM linear": (lambda: LinearSVC(class_weight="balanced", max_iter=20000, random_state=SEED), {"C": [0.0001, 0.001, 0.01, 0.1]}),
    "RF": (lambda: RandomForestClassifier(400, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1), {"min_samples_leaf": [1, 3, 8]}),
}
X_TEKS = df.text_clean.values
HP = []
def latih_ml(emb, klf, tr, te, ke):
    if emb in EMB_TEKS:
        buat, grid = KLF_TEKS[klf]; pipa = Pipeline([("pra", VEK[emb]()), ("klf", buat())]); X = X_TEKS
    else:
        buat, grid = KLF_TR[klf]; pipa = Pipeline([("pra", StandardScaler()), ("klf", buat())]); X = POOL[emb]
    kw = {"klf__sample_weight": compute_sample_weight("balanced", y[tr])} if klf == "NB" else {}
    gs = GridSearchCV(pipa, {f"klf__{k}": v for k, v in grid.items()}, scoring="f1_macro", cv=lipat_dalam(tr)).fit(X[tr], y[tr], **kw)
    HP.append({"embedding": emb, "classifier": klf, "data": ke, **{k.split("__")[1]: v for k, v in gs.best_params_.items()}})
    return gs.predict(X[te])

for emb in EMB_SEMUA:
    for klf in ["NB", "LR", "SVM linear", "RF"]:
        nama = f"{emb} + {klf}"; t0 = time.time(); p = np.full(len(df), -1)
        for f in FOLDS:
            tr, te = DEV[Fd != f], DEV[Fd == f]
            p[te] = latih_ml(emb, klf, tr, te, f"fold {f}")
        OOF[nama], TEST[nama] = p[DEV], latih_ml(emb, klf, DEV, TES, "dev penuh")
        INFO[nama] = {"embedding": emb, "classifier": klf}; WAKTU[nama] = time.time() - t0
        print(f"{nama}: CV {cvm(OOF[nama]):.3f} | {WAKTU[nama]:.0f} dtk", flush=True)
pd.DataFrame(HP).to_csv(TAB / "02_hiperparameter_ml.csv", index=False)
# Reproduksi (diagnostik, tidak menghentikan): sel yang sama di notebook 13 / 10, lingkungan Kaggle yang sama
ACUAN = {"TF-IDF kata + LR": 0.6795, "BoW + SVM linear": 0.6444, "TF-IDF karakter + SVM linear": 0.6725, "BiomedBERT beku + LR": 0.6846, "BART beku + LR": 0.672}
for k, v in ACUAN.items():
    GERBANG[f"reproduksi {k}"] = round(cvm(OOF[k]) - v, 4)
print({k: v for k, v in GERBANG.items() if k.startswith("reproduksi")})
''')

md(r'''
## 4. BiLSTM dan hybrid untuk BiomedBERT beku dan BART beku

Kepala sama dengan notebook 13: BiLSTM 128 unit per arah dengan *packing*, dropout 0,3. Hybrid menggabungkan attention pooling dengan token pertama encoder ([CLS] untuk BiomedBERT, `<s>` untuk BART). AdamW lr 0,001 (*weight decay* 0,01, lr tetap), batch 32, *cross-entropy* berbobot kelas, *gradient clipping* 1,0, seed 42. Epoch 1–10 dinilai di setiap fold dalam; model lalu dilatih ulang dari awal dengan epoch terpilih.
''')
code(r'''
def lstm_packed(lstm, x, L):
    o, _ = lstm(pack_padded_sequence(x, L.cpu(), batch_first=True, enforce_sorted=False))
    return pad_packed_sequence(o, batch_first=True, total_length=x.shape[1])[0]

def mask_dari(L, T):
    return (torch.arange(T, device=dev)[None] < L.to(dev)[:, None]).unsqueeze(-1)

class KepalaBiLSTM(nn.Module):
    def __init__(self, H, hid=128, drop=0.3):
        super().__init__()
        self.lstm = nn.LSTM(H, hid, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(drop); self.out = nn.Linear(4 * hid, 4)
    def forward(self, x, L):
        l = lstm_packed(self.lstm, self.drop(x), L); m = mask_dari(L, x.shape[1])
        mx = l.masked_fill(~m, -1e4).max(1).values; mean = (l * m).sum(1) / m.sum(1)
        return self.out(self.drop(torch.cat([mx, mean], 1)))

class KepalaHybrid(nn.Module):
    def __init__(self, H, hid=128, drop=0.3):
        super().__init__()
        self.lstm = nn.LSTM(H, hid, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hid, 1); self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.Linear(H + 2 * hid, 512), nn.GELU(), nn.Dropout(drop), nn.Linear(512, 4))
    def forward(self, x, L):
        l = lstm_packed(self.lstm, self.drop(x), L); m = mask_dari(L, x.shape[1])
        a = torch.softmax(self.att(l).squeeze(-1).masked_fill(~m.squeeze(-1), -1e4), -1).unsqueeze(-1)
        return self.head(self.drop(torch.cat([x[:, 0], (l * a).sum(1)], 1)))

YT = torch.tensor(y, device=dev)
def ambil(b):
    bt = torch.as_tensor(b, device=dev); L = LENT[torch.as_tensor(b)]
    return HG[bt, :int(L.max())].float(), L, bt

def prediksi_neural(model, idx, bs=128):
    model.eval(); P = np.zeros((len(idx), 4), np.float32); urut = np.argsort(LEN[idx])
    with torch.inference_mode():
        for i in range(0, len(idx), bs):
            j = urut[i:i + bs]; x, L, _ = ambil(idx[j])
            P[j] = torch.softmax(model(x, L), -1).cpu().numpy()
    return P

def latih_neural(Kelas, tr, evals, epochs, bs=32):
    set_seed(); model = Kelas(HG.shape[-1]).to(dev); rng = np.random.default_rng(SEED)
    cnt = np.bincount(y[tr], minlength=4)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(len(tr) / (4 * np.maximum(cnt, 1)), dtype=torch.float, device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01); hasil = []
    for ep in range(epochs):
        model.train(); acak = rng.permutation(tr)
        for i in range(0, len(acak), bs):
            x, L, bt = ambil(acak[i:i + bs])
            loss = lossf(model(x, L), YT[bt])
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        hasil.append([prediksi_neural(model, e) for e in evals])
    del model, opt; torch.cuda.empty_cache()
    return hasil

EPOCH = []
def pilih_latih_neural(nama, Kelas, tr, te, ke):
    kurva = np.zeros((3, EPOCH_MAKS))
    for k, (a, b) in enumerate(lipat_dalam(tr)):
        h = latih_neural(Kelas, tr[a], [tr[b]], EPOCH_MAKS)
        kurva[k] = [mf(y[tr[b]], h[e][0].argmax(1)) for e in range(EPOCH_MAKS)]
    rata = kurva.mean(0); ep = int(np.argmax(rata)) + 1
    for e in range(EPOCH_MAKS):
        EPOCH.append({"model": nama, "data": ke, "epoch": e + 1, "f1_dalam_rata": rata[e], "terpilih": e + 1 == ep})
    print(f"   {nama} {ke}: epoch terpilih {ep} (F1 dalam {rata[ep - 1]:.3f})", flush=True)
    return latih_neural(Kelas, tr, [te], ep)[-1][0], ep

NEURAL = {"BiLSTM": KepalaBiLSTM, "Hybrid": KepalaHybrid}
for emb in EMB_TR:
    HG = torch.from_numpy(TOKEN[emb]).to(dev); LEN = PANJANG[emb]; LENT = torch.from_numpy(LEN)
    for klf, Kelas in NEURAL.items():
        nama = f"{emb} + {klf}"; t0 = time.time(); P = np.zeros((len(df), 4), np.float32)
        for f in FOLDS:
            tr, te = DEV[Fd != f], DEV[Fd == f]
            P[te], _ = pilih_latih_neural(nama, Kelas, tr, te, f"fold {f}")
        Pt, _ = pilih_latih_neural(nama, Kelas, DEV, TES, "dev penuh")
        OOF[nama], TEST[nama] = P[DEV].argmax(1), Pt.argmax(1)
        INFO[nama] = {"embedding": emb, "classifier": klf}; WAKTU[nama] = time.time() - t0
        print(f"{nama}: CV {cvm(OOF[nama]):.3f} | {WAKTU[nama] / 60:.1f} mnt", flush=True)
    del HG; torch.cuda.empty_cache()
pd.DataFrame(EPOCH).to_csv(TAB / "03_epoch_neural.csv", index=False)
GERBANG["reproduksi BiomedBERT beku + BiLSTM"] = round(cvm(OOF["BiomedBERT beku + BiLSTM"]) - 0.7043, 4)
GERBANG["reproduksi BiomedBERT beku + Hybrid"] = round(cvm(OOF["BiomedBERT beku + Hybrid"]) - 0.7481, 4)
''')

md(r'''
## 5. Pembanding sistem utuh: BART fine-tune notebook 10

Fold dan test identik; prediksi dipakai ulang. Embedding BART ikut berubah saat dilatih, jadi baris ini bukan bagian dari tabel "embedding sama". Bandingkan dengan kolom **BART beku**: selisihnya menunjukkan sumbangan fine-tuning untuk encoder yang sama.
''')
code(r'''
ib = pd.Series(np.arange(len(df)), index=df.mdr_report_key.values); BART_FT = "BART fine-tune (notebook 10)"
for bagian, idx, S in (("oof", DEV, OOF), ("test", TES, TEST)):
    b = pd.read_csv(cari(f"{bagian}_BART_fine_tune.csv"), dtype={"mdr_report_key": str})
    assert len(b) == len(idx) and set(b.mdr_report_key) == set(df.mdr_report_key.values[idx])
    pos = ib[b.mdr_report_key].values; assert (y[pos] == b.y_true.map(LAB).values).all() and (F[pos] == b.fold.values).all()
    s = np.full(len(df), -1); s[pos] = b.y_pred.map(LAB).values; S[BART_FT] = s[idx]
INFO[BART_FT] = {"embedding": "BART (fine-tune)", "classifier": "kepala 4 kelas"}
print("BART fine-tune CV:", round(cvm(OOF[BART_FT]), 3))
''')

md(r'''
## 6. Tabel dan matriks hasil

`cv_macro_f1` = rata-rata ± simpangan baku macro-F1 5 fold luar (dasar pemilihan). F1 per kelas dan TP/FP/FN Death dari seluruh prediksi out-of-fold (30 Death dev). Matriks: baris = classifier, kolom = embedding.
''')
code(r'''
hp = pd.DataFrame(HP); ep_df = pd.DataFrame(EPOCH)
def setelan(nama):
    i = INFO[nama]
    if nama == BART_FT: return "3 epoch tetap (notebook 10)"
    if i["classifier"] in NEURAL:
        s = ep_df[(ep_df.model == nama) & ep_df.terpilih]
        return "epoch: " + ", ".join(f"{v}×{n}" for v, n in s.epoch.value_counts().items())
    s = hp[(hp.embedding == i["embedding"]) & (hp.classifier == i["classifier"])].drop(columns=["embedding", "classifier"])
    k = [c for c in s.columns if c != "data" and s[c].notna().any()][0]
    return f"{k}: " + ", ".join(f"{v}×{n}" for v, n in s[k].value_counts().items())

baris = []
for nama, p in OOF.items():
    s = [mf(yd[Fd == f], p[Fd == f]) for f in FOLDS]; fc, ft = f1_kelas(yd, p), f1_kelas(y[TES], TEST[nama])
    baris.append({"model": nama, **INFO[nama], "setelan": setelan(nama), "cv_macro_f1": np.mean(s), "cv_std": np.std(s, ddof=1),
                  **{f"cv_f1_{k}": fc[i] for i, k in enumerate(KELAS)},
                  "death_TP": int(((p == 2) & (yd == 2)).sum()), "death_FP": int(((p == 2) & (yd != 2)).sum()),
                  "death_FN": int(((p != 2) & (yd == 2)).sum()), "test_macro_f1": mf(y[TES], TEST[nama]), "test_f1_Death": ft[2],
                  "detik": WAKTU.get(nama, np.nan)})
    for bagian, idx, pr in (("oof", DEV, p), ("test", TES, TEST[nama])):
        pd.DataFrame({"mdr_report_key": df.mdr_report_key.values[idx], "y_true": df.label.values[idx],
                      "y_pred": [KELAS[i] for i in pr], "fold": F[idx]}).to_csv(
            PRED / f"{bagian}_{re.sub(r'[^A-Za-z0-9]+', '_', nama).strip('_')}.csv", index=False)
T = pd.DataFrame(baris).sort_values("cv_macro_f1", ascending=False).reset_index(drop=True)
T.to_csv(TAB / "04_perbandingan.csv", index=False); display(T.round(3))

grid = T[T.model != BART_FT]
for kol, nama_file in (("cv_macro_f1", "05_matriks_cv.csv"), ("test_macro_f1", "05_matriks_test.csv"), ("death_TP", "05_matriks_death.csv")):
    M = grid.pivot(index="classifier", columns="embedding", values=kol).reindex(index=KLF_URUT, columns=EMB_SEMUA)
    M.to_csv(TAB / nama_file)
MC = pd.read_csv(TAB / "05_matriks_cv.csv", index_col=0); display(MC.round(3))

# Gambar 1: matriks CV (sel kosong = tidak berlaku)
def gambar_matriks(MC, f_bart, path):
    A = MC.values.astype(float); fig, ax = plt.subplots(figsize=(9, 5.5))
    im = ax.imshow(np.ma.masked_invalid(A), cmap="YlGnBu", vmin=np.nanmin(A) - 0.02, vmax=np.nanmax(A), aspect="auto")
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            ax.text(j, i, "–" if np.isnan(A[i, j]) else f"{A[i, j]:.3f}", ha="center", va="center", fontsize=10,
                    color="gray" if np.isnan(A[i, j]) else ("white" if A[i, j] > np.nanmean(A) + 0.04 else "black"))
    ax.set_xticks(range(A.shape[1]), MC.columns, rotation=20, ha="right"); ax.set_yticks(range(A.shape[0]), MC.index)
    ax.set_xlabel("Embedding (sama di tiap kolom)"); ax.set_ylabel("Classifier")
    ax.set_title(f"Macro-F1 CV 5 fold: classifier × embedding\npembanding BART fine-tune = {f_bart:.3f}; – = tidak berlaku")
    plt.colorbar(im, ax=ax, fraction=0.04); plt.tight_layout(); plt.savefig(path, dpi=150); plt.show()
gambar_matriks(MC, cvm(OOF[BART_FT]), FIG / "05_matriks_cv.png")

# Gambar 2: per embedding (embedding sama, classifier beda), batang berangka
fig, axs = plt.subplots(1, len(EMB_SEMUA), figsize=(4 * len(EMB_SEMUA), 4.5), sharey=True)
for ax, emb in zip(axs, EMB_SEMUA):
    s = MC[emb].dropna(); ax.bar(range(len(s)), s.values, color=plt.cm.tab10.colors[:len(s)])
    bar_labels(ax); ax.set_xticks(range(len(s)), s.index, rotation=30, ha="right"); ax.set_title(emb, fontsize=10); ax.set_ylim(0, 0.95)
axs[0].set_ylabel("Macro-F1 CV 5 fold"); fig.suptitle("Embedding sama, classifier berbeda (tiap panel = satu embedding)")
plt.tight_layout(); plt.savefig(FIG / "06_per_embedding.png", dpi=150); plt.show()
''')

md(r'''
## 7. Kontras yang ditetapkan sebelum run

| Kontras | Kandidat − pembanding | Yang berbeda |
|---|---|---|
| K1a | BiomedBERT beku: Hybrid − BiLSTM | kepala (embedding sama) |
| K1b | BART beku: Hybrid − BiLSTM | kepala (embedding sama) |
| K2a | BiLSTM: BiomedBERT beku − BART beku | embedding (classifier sama) |
| K2b | Hybrid: BiomedBERT beku − BART beku | embedding (classifier sama) |
| K3 | BART fine-tune − neural beku terbaik | fine-tuning (sistem utuh; "terbaik" dipilih dengan CV, jadi deskriptif) |

Untuk setiap kontras: Δ rata-rata macro-F1 5 fold, fold searah, CI95 bootstrap grup berpasangan (4.000 kali), p dua sisi uji tukar prediksi per grup (9.999 kali), Holm atas lima kontras. **Beda nyata** bila |Δ| ≥ 0,020, minimal 4/5 fold searah, CI95 tidak memuat 0, p Holm < 0,05, dan Δ macro-F1 tiga kelas selain Death searah (≥ 0 untuk arah yang menang). Kolom `lebih_baik` menyebut sisi yang menang, atau "tidak beda nyata".
''')
code(r'''
GRUP = []
for f in FOLDS:
    i = np.where(Fd == f)[0]; urut = i[np.argsort(G[DEV][i], kind="stable")]
    _, mulai, ukuran = np.unique(G[DEV][urut], return_index=True, return_counts=True); GRUP.append((urut, mulai, ukuran))
GID = np.unique(G[DEV], return_inverse=True)[1]

def delta(pa, pb):
    return np.mean([mf(yd[Fd == f], pb[Fd == f]) - mf(yd[Fd == f], pa[Fd == f]) for f in FOLDS])

def boot(pa, pb, n=4000, seed=SEED):
    rng = np.random.default_rng(seed); out = np.zeros(n)
    for urut, mulai, ukuran in GRUP:
        for r in range(n):
            g = rng.integers(0, len(mulai), len(mulai)); s = ukuran[g]
            i = urut[np.repeat(mulai[g], s) + np.arange(s.sum()) - np.repeat(np.cumsum(s) - s, s)]
            out[r] += (mf(yd[i], pb[i]) - mf(yd[i], pa[i])) / 5
    return out

def tukar(pa, pb, n=9999, seed=SEED):
    rng = np.random.default_rng(seed); d0 = abs(delta(pa, pb)); lebih = 0
    for _ in range(n):
        m = (rng.random(GID.max() + 1) < 0.5)[GID]
        lebih += abs(delta(np.where(m, pb, pa), np.where(m, pa, pb))) >= d0 - 1e-12
    return (lebih + 1) / (n + 1)

cek = OOF[T.model[0]]; assert (boot(cek, cek, n=20) == 0).all()
cv = T.set_index("model").cv_macro_f1
nn_best = cv[[m for m in OOF if INFO[m]["classifier"] in NEURAL]].idxmax()
KONTRAS = [("K1a", "BiomedBERT beku + BiLSTM", "BiomedBERT beku + Hybrid"), ("K1b", "BART beku + BiLSTM", "BART beku + Hybrid"),
           ("K2a", "BART beku + BiLSTM", "BiomedBERT beku + BiLSTM"), ("K2b", "BART beku + Hybrid", "BiomedBERT beku + Hybrid"),
           ("K3", nn_best, BART_FT)]
U = []
for kode, a, b in KONTRAS:
    pa, pb = OOF[a], OOF[b]
    fa = [mf(yd[Fd == f], pa[Fd == f]) for f in FOLDS]; fb = [mf(yd[Fd == f], pb[Fd == f]) for f in FOLDS]
    d = delta(pa, pb); bs = boot(pa, pb); lo, hi = np.percentile(bs, [2.5, 97.5])
    U.append({"kontras": kode, "pembanding": a, "kandidat": b, "cv_pembanding": np.mean(fa), "cv_kandidat": np.mean(fb), "delta": d,
              "fold_searah": int(sum((x > w) if d > 0 else (x < w) for w, x in zip(fa, fb))), "ci_bawah": lo, "ci_atas": hi,
              "p_tukar": tukar(pa, pb), "delta_f1_3kelas": np.mean([mf3(yd[Fd == f], pb[Fd == f]) - mf3(yd[Fd == f], pa[Fd == f]) for f in FOLDS]),
              "death_TP_pembanding": int(((pa == 2) & (yd == 2)).sum()), "death_TP_kandidat": int(((pb == 2) & (yd == 2)).sum())})
    print(f"{kode} selesai", flush=True)
U = pd.DataFrame(U).sort_values("p_tukar").reset_index(drop=True)
U["p_holm"] = np.minimum(1, np.maximum.accumulate(U.p_tukar * (len(U) - np.arange(len(U)))))
nyata = (U.delta.abs() >= 0.020) & (U.fold_searah >= 4) & ((U.ci_bawah > 0) | (U.ci_atas < 0)) & (U.p_holm < 0.05) & (np.sign(U.delta_f1_3kelas) * np.sign(U.delta) >= 0)
U["lebih_baik"] = np.where(nyata, np.where(U.delta > 0, U.kandidat, U.pembanding), "tidak beda nyata")
U = U.sort_values("kontras").reset_index(drop=True); U.to_csv(TAB / "07_kontras.csv", index=False); display(U.round(4))
''')

md("## 8. Confusion matrix sel terbaik tiap embedding (dev, out-of-fold)")
code(r'''
terbaik = [T[T.embedding == e].iloc[0].model for e in EMB_SEMUA] + [BART_FT]
fig, axs = plt.subplots(1, len(terbaik), figsize=(4 * len(terbaik), 4.2))
for ax, nama in zip(axs, terbaik):
    cm = confusion_matrix(yd, OOF[nama], labels=range(4)); ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4): ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > .5 * cm[i].sum() else "black")
    ax.set_xticks(range(4), KELAS, rotation=30, fontsize=8); ax.set_yticks(range(4), KELAS, fontsize=8); ax.set_title(nama, fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "08_confusion_terbaik.png", dpi=150); plt.show()
''')

md("## 9. Ringkasan (dihitung otomatis)")
code(r'''
r = [f"- Sel terbaik keseluruhan (CV): {T[T.model != BART_FT].iloc[0].model} {T[T.model != BART_FT].iloc[0].cv_macro_f1:.3f}; BART fine-tune {cvm(OOF[BART_FT]):.3f}."]
for emb in EMB_SEMUA:
    s = MC[emb].dropna().sort_values(ascending=False)
    r.append(f"- Kolom {emb}: " + "; ".join(f"{k} {v:.3f}" for k, v in s.items()) + ".")
for klf in KLF_URUT:
    s = MC.loc[klf].dropna().sort_values(ascending=False)
    r.append(f"- Baris {klf}: terbaik {s.index[0]} {s.iloc[0]:.3f}, terendah {s.index[-1]} {s.iloc[-1]:.3f}.")
for _, u in U.iterrows():
    r.append(f"- {u.kontras} {u.kandidat} − {u.pembanding}: Δ {u.delta:+.3f}, {u.fold_searah}/5 fold searah, CI95 [{u.ci_bawah:+.3f}; {u.ci_atas:+.3f}], "
             f"p Holm {u.p_holm:.3f} → {u.lebih_baik}.")
r.append("- Reproduksi terhadap notebook 13/10 (selisih CV): " + ", ".join(f"{k[11:]} {v:+.4f}" for k, v in GERBANG.items() if k.startswith("reproduksi")) + ".")
teks = "\n".join(r); print(teks); (TAB / "09_ringkasan.txt").write_text(teks, encoding="utf-8")
json.dump({"gerbang": GERBANG, "detik": WAKTU, "encoder": {k: v[0] for k, v in HF.items()}, "maxlen": MAXLEN, "epoch_maks": EPOCH_MAKS,
           "gpu": torch.cuda.get_device_name(0), "versi": {"torch": torch.__version__, "transformers": transformers.__version__,
           "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}},
          open(OUT / "run_info.json", "w"), indent=2, default=str)
''')

nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in CELLS]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks/14_grid_embedding_classifier.ipynb"
if out.exists() and "--paksa" not in sys.argv and any(c.get("outputs") for c in nbf.read(out, 4).cells):
    sys.exit("notebook sudah berkeluaran; cadangkan dulu lalu pakai --paksa")
nbf.write(nb, out)
print("ditulis:", out, "|", len(nb.cells), "sel")
