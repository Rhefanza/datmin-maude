"""Generator notebook 13: embedding sama per keluarga (masukan asprak, keputusan pengguna 3 Des 2026).

    python scripts/build_nb13.py
      -> data/processed/data_nb13.csv                 (partisi nb10 apa adanya + kolom text_clean untuk ML)
      -> notebooks/13_embedding_per_keluarga.ipynb    (TANPA keluaran; menolak menimpa notebook berkeluaran, kecuali --paksa)

Run penuh (GPU Kaggle, dataset privat, perlu izin pengguna): python kaggle/run_kaggle_nb13.py --username mdevian -> outputs/nb13/
Tidak ada mode uji kilat (larangan pengguna).

Keluarga dan embedding-nya:
  ML klasik        : TF-IDF kata dan BoW (sama untuk ComplementNB, LR, SVM linear, RF); TF-IDF karakter + SVM = pembanding representasi
  DL dan hybrid    : satu BiomedBERT beku per token (BiLSTM; BiLSTM + attention + [CLS])
  BART fine-tune   : embedding BART sendiri; prediksi OOF/test notebook 10 dipakai ulang (fold identik)
"""
import sys
from pathlib import Path

import nbformat as nbf
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# ---------- data: partisi nb10 + text_clean ----------
d10 = pd.read_csv(ROOT / "data/processed/data_nb10.csv", dtype={"mdr_report_key": str})
eks = pd.read_csv(ROOT / "data/processed/data_eksperimen.csv", dtype={"mdr_report_key": str})
assert (eks.mdr_report_key.values == d10.mdr_report_key.values).all()
assert (eks.text_tf.values == d10.text_tf.values).all() and (eks.label.values == d10.label.values).all()
d13 = d10.copy()
d13["text_clean"] = eks.text_clean.values
assert d13.text_clean.notna().all() and d13.text_tf.notna().all()
assert (d13.split == "test").sum() == 534 and (d13.split == "dev").sum() == 3070
assert d13.groupby("grup").split.nunique().max() == 1
assert d13[d13.split == "dev"].groupby("grup").fold.nunique().max() == 1
d13.to_csv(ROOT / "data/processed/data_nb13.csv", index=False, encoding="utf-8")
print("data_nb13.csv:", d13.shape)

CELLS = []
def md(s): CELLS.append(("md", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))


md(r'''
# 13 · Perbandingan model dengan embedding sama per keluarga

**Latar.** Asisten praktikum meminta agar perbandingan model memakai embedding yang sama, dengan classifier yang berbeda. Di sini embedding dikunci **di dalam tiap keluarga**, sehingga selisih skor di dalam satu keluarga hanya berasal dari classifier.

| Keluarga | Embedding (sama untuk semua classifier di keluarga itu) | Classifier |
|---|---|---|
| ML klasik | TF-IDF kata | ComplementNB, Logistic Regression, SVM linear, Random Forest |
| ML klasik | BoW (hitungan kata) | ComplementNB, Logistic Regression, SVM linear, Random Forest |
| Pembanding representasi | TF-IDF karakter | SVM linear |
| DL | BiomedBERT beku (vektor per token) | BiLSTM + max/mean pooling |
| DL hybrid | BiomedBERT beku (tensor yang **sama** dengan DL) | BiLSTM + attention pooling + [CLS] |
| Pembanding sistem utuh | BART (embedding sendiri, di-fine-tune) | kepala 4 kelas (prediksi notebook 10) |

**Rancangan**
- **Partisi notebook 10:** test = 534 laporan test notebook 08; dev = 3.070 laporan, 5 fold per grup kemiripan (beku di CSV). BART fine-tune notebook 10 memakai fold yang sama, jadi prediksinya bisa dipakai ulang tanpa dilatih lagi.
- **Semua model di-tuning dengan aturan yang sama:** setelan dipilih dengan 3 fold grup **di dalam** data latih tiap fold luar, dengan skor macro-F1. Untuk test, setelan dipilih ulang di seluruh dev, lalu model dilatih di seluruh dev.
- **Epoch neural maksimal 10, bukan 10 tetap.** Epoch dipilih dari rata-rata macro-F1 3 fold dalam (seri = epoch lebih awal). Notebook 11 menunjukkan BART 10 epoch tidak lebih baik dari 3 epoch karena model mulai menghafal.
- **Ketidakseimbangan:** bobot kelas, tanpa augmentasi (keputusan 0b).
- **Vektorisasi ML di-fit hanya pada data latih** (di dalam pipeline), jadi kosakata fold uji tidak bocor.
- **BiomedBERT beku tidak melihat label**, jadi ekstraksi sekali untuk semua laporan tidak membocorkan apa pun.
- **Klaim yang sah:** classifier mana yang terbaik **di dalam** keluarga. Perbandingan antar-keluarga adalah perbandingan sistem utuh, karena embedding-nya berbeda.
- Skor test sudah pernah dilihat di notebook 08 dan 10, jadi hanya laporan, bukan dasar memilih.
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
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from transformers import AutoModel, AutoTokenizer
from IPython.display import display
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

SEED, KELAS = 42, ["Injury", "Malfunction", "Death", "Other"]
LAB = {k: i for i, k in enumerate(KELAS)}
HF_BIOMED = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
MAXLEN, EPOCH_MAKS = 256, 10
dev = "cuda" if torch.cuda.is_available() else "cpu"
assert dev == "cuda", "Notebook ini dijalankan di Kaggle GPU (python kaggle/run_kaggle_nb13.py)"

def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
OUT = Path("/kaggle/working") if KAGGLE else Path("../outputs/nb13")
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
FOLDS = range(5)
print(dev, torch.cuda.get_device_name(0), "| dev", len(DEV), "| test", len(TES))
display(pd.crosstab(df.split + df.fold.map(lambda f: "" if f < 0 else f" fold {f}"), df.label)[KELAS])
WAKTU = {}

def f1_kelas(yt, yp):
    cm = np.bincount(yt * 4 + yp, minlength=16).reshape(4, 4); tp = np.diag(cm); d = cm.sum(0) + cm.sum(1)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)
mf = lambda yt, yp: f1_kelas(yt, yp).mean()
mf3 = lambda yt, yp: f1_kelas(yt, yp)[[0, 1, 3]].mean()

def lipat_dalam(tr):
    return list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(tr, y[tr], G[tr]))

def bar_labels(ax, fmt="{:.3f}"):
    for c in ax.containers:
        if hasattr(c, "datavalues"):
            ax.bar_label(c, labels=[fmt.format(v) for v in c.datavalues], fontsize=8, padding=2)

OOF, TEST, INFO = {}, {}, {}      # nama model -> label prediksi (dev OOF / test); INFO -> keluarga, embedding, classifier
''')

md(r'''
## 2. Ekstraksi BiomedBERT beku (sekali, dipakai DL dan hybrid)

Teks `text_tf`, maksimal 256 token, mode `eval`, forward dalam fp32. Keluaran per token disimpan fp16 bersama panjang token nyata. Padding tidak ikut disimpan sebagai token: setiap laporan hanya mengisi posisi `0 … panjang-1`.

**Gerbang sebelum training** (berhenti bila gagal):
1. Mask token berbentuk awalan berturut-turut (padding kanan), jadi panjang = jumlah mask.
2. Cosine per laporan antara mean pooling dari token fp16 dan dari token fp32 forward yang sama ≥ 0,999.
3. LR di atas mean pooling (grid notebook 12) memberi macro-F1 CV 0,646–0,686. Acuan notebook 12: 0,666 (toleransi 0,02 karena versi sklearn bisa menggeser hasil, lihat README).
''')
code(r'''
t0 = time.time(); set_seed()
tok = AutoTokenizer.from_pretrained(HF_BIOMED); enc_model = AutoModel.from_pretrained(HF_BIOMED).to(dev).eval()
REVISI = getattr(enc_model.config, "_commit_hash", None)
teks = df.text_tf.tolist(); N, H = len(teks), enc_model.config.hidden_size
HTOK = np.zeros((N, MAXLEN, H), np.float16); LEN = np.zeros(N, np.int64)
POOL32, POOL16 = np.zeros((N, H), np.float32), np.zeros((N, H), np.float32)
urut = np.argsort([len(t) for t in teks])
with torch.inference_mode():
    for i in range(0, N, 32):
        b = urut[i:i + 32]
        x = tok([teks[j] for j in b], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
        m = x["attention_mask"]; L = m.sum(1)
        assert (m == (torch.arange(m.shape[1], device=dev)[None] < L[:, None]).long()).all(), "mask bukan awalan"
        h = enc_model(input_ids=x["input_ids"], attention_mask=m).last_hidden_state.float()
        k = m.unsqueeze(-1).float(); h16 = h.half()
        POOL32[b] = ((h * k).sum(1) / k.sum(1)).cpu().numpy()
        POOL16[b] = ((h16.float() * k).sum(1) / k.sum(1)).cpu().numpy()
        h16 = h16.cpu().numpy(); Lc = L.cpu().numpy()
        for r, j in enumerate(b):
            HTOK[j, :Lc[r]] = h16[r, :Lc[r]]; LEN[j] = Lc[r]
del enc_model; gc.collect(); torch.cuda.empty_cache()
WAKTU["ekstraksi BiomedBERT"] = time.time() - t0
assert np.isfinite(POOL32).all() and np.isfinite(HTOK).all() and (LEN > 0).all()
cos = (POOL32 * POOL16).sum(1) / (np.linalg.norm(POOL32, axis=1) * np.linalg.norm(POOL16, axis=1))
print(f"ekstraksi {WAKTU['ekstraksi BiomedBERT']:.0f} dtk | tensor {HTOK.nbytes / 2**30:.2f} GiB | median token {np.median(LEN):.0f} | "
      f"≤256: {(LEN < MAXLEN).mean():.1%} | cosine fp16 vs fp32 min {cos.min():.6f} | revisi {REVISI}")
np.savez_compressed(OUT / "pooling_biomedbert.npz", pool=POOL32, len=LEN, id=df.mdr_report_key.values.astype(str))
''')
code(r'''
# Gerbang 3: LR pada mean pooling, protokol notebook 12
GERBANG = {"cosine_min": float(cos.min()), "cosine_lolos": bool(cos.min() >= 0.999), "revisi_encoder": REVISI}
lama = glob.glob("/kaggle/input/**/emb_BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext.npy", recursive=True) if KAGGLE else \
       ["../outputs/cache/emb_BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext.npy"]
if lama and Path(lama[0]).exists():      # diagnostik saja: cache notebook 04 (urutan sama dengan data_eksperimen.csv)
    E0 = np.load(lama[0]); c0 = (E0 * POOL32).sum(1) / (np.linalg.norm(E0, axis=1) * np.linalg.norm(POOL32, axis=1))
    GERBANG.update({"cosine_cache_lama_min": float(c0.min()), "cosine_cache_lama_median": float(np.median(c0))})
lr_gerbang = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
p = np.full(len(df), -1)
for f in FOLDS:
    tr, te = DEV[F[DEV] != f], DEV[F[DEV] == f]
    gs = GridSearchCV(lr_gerbang, {"logisticregression__C": [0.001, 0.01, 0.1, 1.0]}, scoring="f1_macro", cv=lipat_dalam(tr)).fit(POOL32[tr], y[tr])
    p[te] = gs.predict(POOL32[te])
GERBANG["lr_pooling_cv"] = float(np.mean([mf(y[DEV][F[DEV] == f], p[DEV][F[DEV] == f]) for f in FOLDS]))
GERBANG["lr_lolos"] = bool(0.646 <= GERBANG["lr_pooling_cv"] <= 0.686)
pd.DataFrame([GERBANG]).to_csv(TAB / "01_gerbang.csv", index=False); print(GERBANG)
assert GERBANG["cosine_lolos"], "Gerbang cosine gagal: berhenti dan selidiki"
assert GERBANG["lr_lolos"], "Gerbang LR gagal (di luar 0,646–0,686): berhenti dan selidiki"
''')

md(r'''
## 3. ML klasik: TF-IDF kata dan BoW (embedding sama untuk empat classifier)

Teks `text_clean` (sama dengan notebook 03 dan 08). Pengaturan vektorisasi kata sama dengan `vek_kata` notebook 08: unigram + bigram, `min_df=2`, `max_df=0,9`, stop word bahasa Inggris. TF-IDF memakai `sublinear_tf`; BoW memakai hitungan kata mentah. TF-IDF karakter (`char_wb`, 3–5) hanya dipasangkan dengan SVM sebagai pembanding representasi.

| Classifier | Grid (dipilih dengan 3 fold grup di dalam data latih) |
|---|---|
| ComplementNB (bobot sampel seimbang) | `alpha` ∈ {0,1; 0,3; 1} |
| Logistic Regression (bobot kelas) | `C` ∈ {1; 10; 100} |
| SVM linear (bobot kelas) | `C` ∈ {0,1; 0,5; 1} |
| Random Forest 300 pohon (bobot kelas) | `min_samples_leaf` ∈ {1; 2; 5} |
''')
code(r'''
VEK = {
    "TF-IDF kata": lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, stop_words="english"),
    "BoW": lambda: CountVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, stop_words="english"),
    "TF-IDF karakter": lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=200000),
}
KLF = {
    "ComplementNB": (lambda: ComplementNB(), {"alpha": [0.1, 0.3, 1.0]}),
    "Logistic Regression": (lambda: LogisticRegression(class_weight="balanced", max_iter=3000), {"C": [1.0, 10.0, 100.0]}),
    "SVM linear": (lambda: LinearSVC(class_weight="balanced", max_iter=20000, random_state=SEED), {"C": [0.1, 0.5, 1.0]}),
    "Random Forest": (lambda: RandomForestClassifier(300, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
                      {"min_samples_leaf": [1, 2, 5]}),
}
PASANGAN = [(v, k) for v in ("TF-IDF kata", "BoW") for k in KLF] + [("TF-IDF karakter", "SVM linear")]
X_TEKS = df.text_clean.values
HP = []
def latih_ml(vek, klf, tr, te, ke):
    buat, grid = KLF[klf]
    pipa = Pipeline([("vek", VEK[vek]()), ("klf", buat())])
    kw = {"klf__sample_weight": compute_sample_weight("balanced", y[tr])} if klf == "ComplementNB" else {}
    gs = GridSearchCV(pipa, {f"klf__{k}": v for k, v in grid.items()}, scoring="f1_macro", cv=lipat_dalam(tr)).fit(X_TEKS[tr], y[tr], **kw)
    HP.append({"embedding": vek, "classifier": klf, "data": ke, **{k.split("__")[1]: v for k, v in gs.best_params_.items()}})
    return gs.predict(X_TEKS[te])

for vek, klf in PASANGAN:
    nama = f"{vek} + {klf}"; t0 = time.time(); p = np.full(len(df), -1)
    for f in FOLDS:
        tr, te = DEV[F[DEV] != f], DEV[F[DEV] == f]
        p[te] = latih_ml(vek, klf, tr, te, f"fold {f}")
    OOF[nama], TEST[nama] = p[DEV], latih_ml(vek, klf, DEV, TES, "dev penuh")
    INFO[nama] = {"keluarga": "Pembanding representasi" if vek == "TF-IDF karakter" else "ML klasik", "embedding": vek, "classifier": klf}
    WAKTU[nama] = time.time() - t0
    print(f"{nama}: CV {np.mean([mf(y[DEV][F[DEV] == f], OOF[nama][F[DEV] == f]) for f in FOLDS]):.3f} | {WAKTU[nama]:.0f} dtk", flush=True)
pd.DataFrame(HP).to_csv(TAB / "02_hiperparameter_ml.csv", index=False)
''')

md(r'''
## 4. DL dan hybrid di atas BiomedBERT beku yang sama

Kedua kepala membaca **tensor yang sama** dari bagian 2. BiLSTM 128 unit per arah dengan *packing* (padding tidak dibaca), dropout 0,3.

```
DL     : token BiomedBERT ─► BiLSTM ─► max pooling + mean pooling ─► Dropout ─► Linear(4)
Hybrid : token BiomedBERT ─► BiLSTM ─► attention pooling ─┐
         [CLS] BiomedBERT ────────────────────────────────┴► concat ─► Dropout ─► Linear(512)+GELU ─► Dropout ─► Linear(4)
```

Latihan: AdamW (lr 0,001, *weight decay* 0,01, lr tetap), batch 32, *cross-entropy* berbobot kelas, *gradient clipping* 1,0, seed 42. Epoch 1–10 dinilai di setiap fold dalam; epoch terpilih = rata-rata macro-F1 tertinggi. Model lalu dilatih ulang dari awal di seluruh data latih fold luar dengan epoch itu.
''')
code(r'''
HG = torch.from_numpy(HTOK).to(dev); LENT = torch.from_numpy(LEN); YT = torch.tensor(y, device=dev)

def lstm_packed(lstm, x, L):
    o, _ = lstm(pack_padded_sequence(x, L.cpu(), batch_first=True, enforce_sorted=False))
    return pad_packed_sequence(o, batch_first=True, total_length=x.shape[1])[0]

def mask_dari(L, T):
    return (torch.arange(T, device=dev)[None] < L.to(dev)[:, None]).unsqueeze(-1)

class KepalaBiLSTM(nn.Module):
    def __init__(self, H=768, hid=128, drop=0.3):
        super().__init__()
        self.lstm = nn.LSTM(H, hid, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(drop); self.out = nn.Linear(4 * hid, 4)
    def forward(self, x, L):
        l = lstm_packed(self.lstm, self.drop(x), L); m = mask_dari(L, x.shape[1])
        mx = l.masked_fill(~m, -1e4).max(1).values; mean = (l * m).sum(1) / m.sum(1)
        return self.out(self.drop(torch.cat([mx, mean], 1)))

class KepalaHybrid(nn.Module):
    def __init__(self, H=768, hid=128, drop=0.3):
        super().__init__()
        self.lstm = nn.LSTM(H, hid, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hid, 1); self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.Linear(H + 2 * hid, 512), nn.GELU(), nn.Dropout(drop), nn.Linear(512, 4))
    def forward(self, x, L):
        l = lstm_packed(self.lstm, self.drop(x), L); m = mask_dari(L, x.shape[1])
        a = torch.softmax(self.att(l).squeeze(-1).masked_fill(~m.squeeze(-1), -1e4), -1).unsqueeze(-1)
        return self.head(self.drop(torch.cat([x[:, 0], (l * a).sum(1)], 1)))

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
    """Satu lintasan; mengembalikan probabilitas tiap himpunan evals di akhir setiap epoch."""
    set_seed(); model = Kelas(H).to(dev); rng = np.random.default_rng(SEED)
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
    rata = kurva.mean(0); ep = int(np.argmax(rata)) + 1        # argmax = epoch paling awal bila seri
    for e in range(EPOCH_MAKS):
        EPOCH.append({"model": nama, "data": ke, "epoch": e + 1, "f1_dalam_rata": rata[e], "terpilih": e + 1 == ep})
    print(f"   {nama} {ke}: epoch terpilih {ep} (F1 dalam {rata[ep - 1]:.3f})", flush=True)
    return latih_neural(Kelas, tr, [te], ep)[-1][0], ep

NEURAL = {"BiLSTM": ("DL", KepalaBiLSTM), "BiLSTM + attention + [CLS]": ("DL hybrid", KepalaHybrid)}
PROBA = {}
for klf, (kel, Kelas) in NEURAL.items():
    nama = f"BiomedBERT beku + {klf}"; t0 = time.time(); P = np.zeros((len(df), 4), np.float32)
    for f in FOLDS:
        tr, te = DEV[F[DEV] != f], DEV[F[DEV] == f]
        P[te], _ = pilih_latih_neural(nama, Kelas, tr, te, f"fold {f}")
    Pt, _ = pilih_latih_neural(nama, Kelas, DEV, TES, "dev penuh")
    OOF[nama], TEST[nama], PROBA[nama] = P[DEV].argmax(1), Pt.argmax(1), (P[DEV], Pt)
    INFO[nama] = {"keluarga": kel, "embedding": "BiomedBERT beku", "classifier": klf}
    WAKTU[nama] = time.time() - t0
    print(f"{nama}: CV {np.mean([mf(y[DEV][F[DEV] == f], OOF[nama][F[DEV] == f]) for f in FOLDS]):.3f} | {WAKTU[nama] / 60:.1f} mnt", flush=True)
pd.DataFrame(EPOCH).to_csv(TAB / "03_epoch_neural.csv", index=False)
del HG; torch.cuda.empty_cache()
''')

md(r'''
## 5. Pembanding sistem utuh: BART fine-tune notebook 10

BART-large-MNLI di-fine-tune dengan embedding BART sendiri (bobot kelas, tanpa augmentasi, 3 epoch tetap), pada fold dan test yang **identik**. Prediksinya dipakai ulang; tidak dilatih lagi. BART tidak termasuk keluarga mana pun di atas karena embedding-nya ikut berubah saat dilatih.
''')
code(r'''
ib = pd.Series(np.arange(len(df)), index=df.mdr_report_key.values)
for bagian, idx, S in (("oof", DEV, OOF), ("test", TES, TEST)):
    b = pd.read_csv(cari(f"{bagian}_BART_fine_tune.csv"), dtype={"mdr_report_key": str})
    assert len(b) == len(idx) and set(b.mdr_report_key) == set(df.mdr_report_key.values[idx])
    pos = ib[b.mdr_report_key].values; assert (y[pos] == b.y_true.map(LAB).values).all() and (F[pos] == b.fold.values).all()
    s = np.full(len(df), -1); s[pos] = b.y_pred.map(LAB).values; S["BART fine-tune (notebook 10)"] = s[idx]
INFO["BART fine-tune (notebook 10)"] = {"keluarga": "Pembanding sistem utuh", "embedding": "BART (fine-tune)", "classifier": "kepala 4 kelas"}
print("BART CV:", round(np.mean([mf(y[DEV][F[DEV] == f], OOF['BART fine-tune (notebook 10)'][F[DEV] == f]) for f in FOLDS]), 3))
''')

md(r'''
## 6. Tabel perbandingan

`cv_macro_f1` = rata-rata ± simpangan baku macro-F1 5 fold luar (dasar pemilihan). F1 per kelas dan TP/FP/FN Death dihitung dari seluruh prediksi out-of-fold gabungan (30 Death dev). `setelan` = setelan terpilih di 5 fold luar dan di dev penuh. Peringkat hanya bermakna **di dalam** keluarga.
''')
code(r'''
hp = pd.DataFrame(HP); ep_df = pd.DataFrame(EPOCH)
def setelan(nama):
    i = INFO[nama]
    if i["keluarga"] in ("ML klasik", "Pembanding representasi"):
        s = hp[(hp.embedding == i["embedding"]) & (hp.classifier == i["classifier"])].drop(columns=["embedding", "classifier"])
        k = [c for c in s.columns if c != "data" and s[c].notna().any()][0]
        return f"{k}: " + ", ".join(f"{v}×{n}" for v, n in s[k].value_counts().items())
    if nama in PROBA:
        s = ep_df[(ep_df.model == nama) & ep_df.terpilih]
        return "epoch: " + ", ".join(f"{v}×{n}" for v, n in s.epoch.value_counts().items())
    return "3 epoch tetap (notebook 10)"

URUT_KEL = ["ML klasik", "Pembanding representasi", "DL", "DL hybrid", "Pembanding sistem utuh"]
yd, Fd = y[DEV], F[DEV]; baris = []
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
T = pd.DataFrame(baris)
T["_k"] = T.keluarga.map(URUT_KEL.index)
T = T.sort_values(["_k", "embedding", "cv_macro_f1"], ascending=[True, True, False]).drop(columns="_k").reset_index(drop=True)
T.to_csv(TAB / "04_perbandingan.csv", index=False); display(T.round(3))

# Grafik 1: ML klasik, embedding sama per kolom warna
pv = T[T.keluarga == "ML klasik"].pivot(index="classifier", columns="embedding", values="cv_macro_f1").loc[list(KLF)][["TF-IDF kata", "BoW"]]
ax = pv.plot.bar(figsize=(9, 4.5), rot=0); bar_labels(ax); ax.set_ylim(0, max(0.9, pv.values.max() + 0.08))
ax.set_ylabel("Macro-F1 CV 5 fold"); ax.set_xlabel(""); ax.set_title("ML klasik: classifier berbeda, embedding sama (TF-IDF kata / BoW)")
plt.tight_layout(); plt.savefig(FIG / "04a_ml_klasik.png", dpi=150); plt.show()

# Grafik 2: semua model, dikelompokkan per keluarga
fig, ax = plt.subplots(figsize=(10, 0.45 * len(T) + 1.5)); warna = dict(zip(URUT_KEL, plt.cm.tab10.colors))
yy = np.arange(len(T))[::-1]
for kel in URUT_KEL:
    s = T.keluarga == kel
    if s.any(): ax.barh(yy[s.values], T.cv_macro_f1[s], xerr=T.cv_std[s], color=warna[kel], label=kel, capsize=2)
bar_labels(ax); ax.set_yticks(yy, T.model, fontsize=8); ax.set_xlabel("Macro-F1 CV 5 fold (± sd)"); ax.set_xlim(0, 1)
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1)); ax.set_title("Semua model (peringkat hanya bermakna di dalam keluarga)")
plt.tight_layout(); plt.savefig(FIG / "04b_semua_model.png", dpi=150); plt.show()
''')

md(r'''
## 7. Kontras yang ditetapkan sebelum run

| Kontras | Jenis | Yang berbeda |
|---|---|---|
| K1: hybrid − BiLSTM | **embedding sama** (BiomedBERT beku) | hanya kepala |
| K2: neural terbaik − ML klasik terbaik | sistem utuh | embedding dan classifier |
| K3: BART fine-tune − model terbaik lainnya | sistem utuh | embedding dan classifier |

"Terbaik" dipilih dengan CV di data yang sama, jadi p untuk K2 dan K3 bersifat deskriptif. Untuk setiap kontras: Δ rata-rata macro-F1 5 fold, jumlah fold naik, CI95 bootstrap grup berpasangan (4.000 kali, di dalam fold), p dua sisi dari uji pertukaran prediksi per grup (9.999 kali), dan koreksi Holm atas tiga kontras.

**Aturan "naik nyata" (dikunci sebelum run):** Δ ≥ +0,020, minimal 4/5 fold naik, batas bawah CI95 > 0, p Holm < 0,05, dan Δ macro-F1 tiga kelas selain Death ≥ 0. Bila tidak terpenuhi, ditulis "bukti belum memenuhi ambang kenaikan". Satu Death tambahan yang tertebak benar saja sudah menggeser macro-F1 sekitar +0,003–0,0065, jadi syarat tiga kelas lain mencegah kenaikan yang hanya berasal dari Death.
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
        t = rng.random(GID.max() + 1) < 0.5; m = t[GID]
        lebih += abs(delta(np.where(m, pb, pa), np.where(m, pa, pb))) >= d0 - 1e-12
    return (lebih + 1) / (n + 1)

cek = OOF[T.model[0]]; assert (boot(cek, cek, n=20) == 0).all()
cv = T.set_index("model").cv_macro_f1
ml_best = cv[T.set_index("model").keluarga == "ML klasik"].idxmax()
nn_best = cv[[m for m in PROBA]].idxmax()
BART = "BART fine-tune (notebook 10)"; lain_best = cv.drop(BART).idxmax()
KONTRAS = [("K1", "embedding sama", "BiomedBERT beku + BiLSTM", "BiomedBERT beku + BiLSTM + attention + [CLS]"),
           ("K2", "sistem utuh", ml_best, nn_best), ("K3", "sistem utuh", lain_best, BART)]
U = []
for kode, jenis, a, b in KONTRAS:
    pa, pb = OOF[a], OOF[b]
    fa = [mf(yd[Fd == f], pa[Fd == f]) for f in FOLDS]; fb = [mf(yd[Fd == f], pb[Fd == f]) for f in FOLDS]
    bs = boot(pa, pb); lo, hi = np.percentile(bs, [2.5, 97.5])
    U.append({"kontras": kode, "jenis": jenis, "pembanding": a, "kandidat": b, "cv_pembanding": np.mean(fa), "cv_kandidat": np.mean(fb),
              "delta": delta(pa, pb), "fold_naik": int(sum(x > w for w, x in zip(fa, fb))), "ci_bawah": lo, "ci_atas": hi,
              "p_tukar": tukar(pa, pb), "delta_f1_3kelas": np.mean([mf3(yd[Fd == f], pb[Fd == f]) - mf3(yd[Fd == f], pa[Fd == f]) for f in FOLDS]),
              "death_TP_pembanding": int(((pa == 2) & (yd == 2)).sum()), "death_TP_kandidat": int(((pb == 2) & (yd == 2)).sum())})
    print(f"{kode} selesai", flush=True)
U = pd.DataFrame(U).sort_values("p_tukar").reset_index(drop=True)
U["p_holm"] = np.minimum(1, np.maximum.accumulate(U.p_tukar * (len(U) - np.arange(len(U)))))
U["lolos"] = (U.delta >= 0.020) & (U.fold_naik >= 4) & (U.ci_bawah > 0) & (U.p_holm < 0.05) & (U.delta_f1_3kelas >= 0)
U = U.sort_values("kontras").reset_index(drop=True); U.to_csv(TAB / "05_kontras.csv", index=False); display(U.round(4))
''')

md("## 8. Confusion matrix model terbaik tiap keluarga (dev, out-of-fold)")
code(r'''
TB = T.sort_values("cv_macro_f1", ascending=False)       # terbaik per keluarga menurut CV
terbaik = [TB[TB.keluarga == k].iloc[0].model for k in ("ML klasik", "DL", "DL hybrid", "Pembanding sistem utuh")]
fig, axs = plt.subplots(1, 4, figsize=(20, 4.5))
for ax, nama in zip(axs, terbaik):
    cm = confusion_matrix(yd, OOF[nama], labels=range(4)); ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4): ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > .5 * cm[i].sum() else "black")
    ax.set_xticks(range(4), KELAS, rotation=30); ax.set_yticks(range(4), KELAS); ax.set_xlabel("Prediksi"); ax.set_ylabel("Asli")
    ax.set_title(f"{INFO[nama]['keluarga']}\n{nama}", fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "08_confusion_terbaik.png", dpi=150); plt.show()
''')

md("## 9. Ringkasan (dihitung otomatis)")
code(r'''
Ti = T.set_index("model"); r = []
for kel in ("ML klasik", "DL", "DL hybrid"):
    s = TB[TB.keluarga == kel].iloc[0]
    r.append(f"- {kel}: terbaik {s.model}, CV {s.cv_macro_f1:.3f} ± {s.cv_std:.3f}, Death benar {s.death_TP}/30, test {s.test_macro_f1:.3f}.")
for e in ("TF-IDF kata", "BoW"):
    s = T[(T.keluarga == "ML klasik") & (T.embedding == e)]
    r.append(f"- {e}: " + "; ".join(f"{q.classifier} {q.cv_macro_f1:.3f}" for _, q in s.iterrows()) + ".")
q = Ti.loc["TF-IDF karakter + SVM linear"]; r.append(f"- Pembanding representasi TF-IDF karakter + SVM: CV {q.cv_macro_f1:.3f}.")
q = Ti.loc[BART]; r.append(f"- Pembanding sistem utuh BART fine-tune: CV {q.cv_macro_f1:.3f}, test {q.test_macro_f1:.3f}.")
for _, u in U.iterrows():
    r.append(f"- {u.kontras} ({u.jenis}) {u.kandidat} − {u.pembanding}: Δ {u.delta:+.3f}, {u.fold_naik}/5 fold naik, "
             f"CI95 [{u.ci_bawah:+.3f}; {u.ci_atas:+.3f}], p Holm {u.p_holm:.3f} → " + ("lolos aturan" if u.lolos else "bukti belum memenuhi ambang kenaikan") + ".")
r.append(f"- Gerbang: cosine fp16/fp32 min {GERBANG['cosine_min']:.5f}; LR pooling BiomedBERT CV {GERBANG['lr_pooling_cv']:.3f} (acuan nb12 0,666).")
teks = "\n".join(r); print(teks); (TAB / "06_ringkasan.txt").write_text(teks, encoding="utf-8")
json.dump({"gerbang": GERBANG, "detik": WAKTU, "encoder": HF_BIOMED, "maxlen": MAXLEN, "epoch_maks": EPOCH_MAKS,
           "gpu": torch.cuda.get_device_name(0), "versi": {"torch": torch.__version__, "transformers": transformers.__version__,
           "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}},
          open(OUT / "run_info.json", "w"), indent=2, default=str)
''')

nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in CELLS]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks/13_embedding_per_keluarga.ipynb"
if out.exists() and "--paksa" not in sys.argv and any(c.get("outputs") for c in nbf.read(out, 4).cells):
    sys.exit("notebook sudah berkeluaran; cadangkan dulu lalu pakai --paksa")
nbf.write(nb, out)
print("ditulis:", out, "|", len(nb.cells), "sel")
