"""Generator notebook utama: notebooks/klasifikasi_maude_mri.ipynb

    py -3.11 scripts/build_notebook.py            # menolak menimpa notebook yang sudah berkeluaran
    py -3.11 scripts/build_notebook.py --paksa

Gaya mengikuti notebook NLP Kelompok L: judul pendek, tanpa sel penjelasan. Alasan metode dicatat di README.
Dijalankan di Kaggle lewat: py -3.11 kaggle/akun2.py run_kaggle_utama.py
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "klasifikasi_maude_mri.ipynb"
CELLS = []


def md(s):
    CELLS.append(("md", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


md("# Klasifikasi Jenis Insiden MRI dari Laporan FDA MAUDE")

md("## Import Library")
code(r'''
!pip install -q shap wordcloud
''')
code(r'''
import gc
import itertools
import json
import math
import os
import random
import re
import textwrap
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import torch
import torch.nn as nn
import transformers
from scipy.special import logsumexp, softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import (AutoModel, AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)
from wordcloud import WordCloud

os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")
transformers.logging.set_verbosity_error()
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
''')

md("## Konfigurasi")
code(r'''
BIOMEDBERT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
BART = "facebook/bart-large-mnli"
KELAS = ["Injury", "Malfunction", "Death", "Other"]
MAX_LENGTH = 256
SEED = 42

BILSTM_EPOCHS = 10
BILSTM_LR = 1e-3
BILSTM_BATCH = 32
TUNING_TRIAL = 8
RUANG_TUNING = {"hidden": [64, 128, 256], "dropout": [0.1, 0.3, 0.5], "lr": [3e-4, 1e-3, 3e-3], "batch": [16, 32, 64]}
BART_EPOCHS = 3
BART_LR = 1e-5
BART_BATCH = 8

BIRU, ORANYE, ABU = "#4C78A8", "#F58518", "#B8C4D0"
''')

md("## Load Data")
code(r'''
KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
device = "cuda" if torch.cuda.is_available() else "cpu"
INPUT = Path("/kaggle/input") if KAGGLE else Path("../data")
OUTPUT = Path("/kaggle/working") if KAGGLE else Path("../outputs/utama")
for folder in ["tabel", "gambar", "prediksi", "simpanan"]:
    (OUTPUT / folder).mkdir(parents=True, exist_ok=True)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cari(nama):
    return next(INPUT.rglob(nama))


def simpan_gambar(nama):
    plt.savefig(OUTPUT / "gambar" / f"{nama}.png", dpi=160, bbox_inches="tight")
    plt.show()


def pakai_simpanan(nama, fungsi):
    """Memuat hasil yang sudah pernah dihitung, atau menghitung lalu menyimpannya."""
    nama = re.sub(r"\W+", "_", nama) + ".npz"
    lama = [p for p in [OUTPUT / "simpanan" / nama, *INPUT.rglob(nama)] if p.exists()]
    hasil = dict(np.load(lama[0])) if lama else fungsi()
    np.savez_compressed(OUTPUT / "simpanan" / nama, **hasil)
    return hasil
''')
code(r'''
raw = pd.read_csv(cari("maude_mri_LNH.csv"), dtype=str, keep_default_na=False)
print(raw.shape)
raw["event_type"].replace("", "(kosong)").value_counts()
''')

md("## Pembersihan Data")
code(r'''
def normalisasi(teks):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z]+", " ", teks.lower())).strip()


tahap = {}
df = raw[raw["event_type"].isin(KELAS)].rename(columns={"event_type": "label"}).copy()
tahap["berlabel"] = df["label"].value_counts()

df["jumlah_kata"] = df["event_text"].str.split().str.len()
df = df[df["jumlah_kata"] >= 10]
tahap["minimal 10 kata"] = df["label"].value_counts()

df["normal"] = df["event_text"].map(normalisasi)
df = df.sort_values(["date_received", "mdr_report_key"]).drop_duplicates("normal").reset_index(drop=True)
tahap["tanpa duplikat persis"] = df["label"].value_counts()
''')
code(r'''
X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(df["normal"])
mirip = (X @ X.T).tocsr()
mirip.data[mirip.data < 0.9] = 0
mirip.eliminate_zeros()

label = df["label"].values
simpan = np.ones(len(df), bool)
for i in range(len(df)):
    if simpan[i]:
        for j in mirip.getrow(i).indices:
            if j > i and label[j] == label[i]:
                simpan[j] = False

df = df[simpan].reset_index(drop=True)
tahap["tanpa duplikat mirip"] = df["label"].value_counts()

tahap = pd.DataFrame(tahap).T[KELAS]
tahap["total"] = tahap.sum(axis=1)
tahap.to_csv(OUTPUT / "tabel" / "pembersihan.csv")
tahap
''')

md("## Sebaran Kelas")
code(r'''
jumlah = df["label"].value_counts()[KELAS]
persen = 100 * jumlah / jumlah.sum()

fig, ax = plt.subplots(figsize=(5, 3))
ax.bar_label(ax.bar(KELAS, jumlah, color=BIRU), [f"{n} ({p:.1f}%)" for n, p in zip(jumlah, persen)])
ax.set_ylabel("jumlah laporan")
simpan_gambar("sebaran_kelas")
''')

md("## Kelas per Tahun")
code(r'''
df["tahun"] = df["date_received"].str[:4].astype(int)
per_tahun = pd.crosstab(df["tahun"], df["label"])[KELAS]
per_tahun = per_tahun.reindex(range(df["tahun"].min(), df["tahun"].max() + 1), fill_value=0)

fig, ax = plt.subplots(2, 2, figsize=(9, 4.5), sharex=True, constrained_layout=True)
for a, kelas in zip(ax.ravel(), KELAS):
    a.plot(per_tahun.index, per_tahun[kelas], color=BIRU)
    a.axvline(2010.5, color=ABU, ls="--", lw=1)
    a.set_title(kelas)
    a.set_ylabel("jumlah laporan")
simpan_gambar("kelas_per_tahun")
''')
code(r'''
periode = pd.cut(df["tahun"], [0, 2010, 2019, 2100], labels=["s.d. 2010", "2011-2019", "2020 ke atas"])
pd.crosstab(df["label"], periode).loc[KELAS]
''')

md("## Panjang Narasi")
code(r'''
fig, ax = plt.subplots(figsize=(6, 3))
ax.boxplot([df.loc[df["label"] == k, "jumlah_kata"] for k in KELAS], showfliers=False, medianprops={"color": ORANYE})
ax.set_xticks(range(1, 5), KELAS)
ax.set_ylabel("jumlah kata")
simpan_gambar("panjang_narasi")
df.groupby("label")["jumlah_kata"].describe().loc[KELAS].round(1)
''')

md("## Preprocessing Teks")
code(r'''
BOCOR = re.compile(r"\b(injur\w*|serious\w*|harm\w*|malfunction\w*|deaths?)\b")


def hapus_bocor(teks):
    return re.sub(r"\s+", " ", BOCOR.sub(" ", teks)).strip()


df["text_clean"] = df["normal"].map(hapus_bocor)
df["text_model"] = df["event_text"].str.lower().map(hapus_bocor)

pola = {"injur*": r"\binjur", "serious*": r"\bserious", "harm*": r"\bharm",
        "malfunction*": r"\bmalfunction", "death": r"\bdeaths?\b"}
muncul = pd.DataFrame({k: 100 * df["normal"].str.contains(p).groupby(df["label"]).mean() for k, p in pola.items()})
muncul.loc[KELAS].round(1)
''')
code(r'''
contoh = df[df["jumlah_kata"] < 45].sample(1, random_state=SEED).iloc[0]
for kolom in ["event_text", "text_clean", "text_model"]:
    print(f"{kolom}\n{textwrap.fill(contoh[kolom], 110)}\n")
''')

md("## Wordcloud per Kelas")
code(r'''
stopword = set(ENGLISH_STOP_WORDS) | {"mri", "mr", "patient", "pt", "reported"}

fig, ax = plt.subplots(2, 2, figsize=(10, 5.5), constrained_layout=True)
for a, kelas in zip(ax.ravel(), KELAS):
    wc = WordCloud(width=900, height=450, background_color="white", stopwords=stopword, max_words=60, min_word_length=2,
                   collocations=False, random_state=SEED)
    a.imshow(wc.generate(" ".join(df.loc[df["label"] == kelas, "text_clean"])))
    a.set_title(kelas)
    a.axis("off")
simpan_gambar("wordcloud")
''')

md("## Pembagian Data dan K-Fold")
code(r'''
pembagian = pd.read_csv(cari("pembagian_data.csv"), dtype={"mdr_report_key": str})
assert set(pembagian["mdr_report_key"]) == set(df["mdr_report_key"])
df = pembagian.merge(df, on="mdr_report_key", validate="one_to_one")

y = df["label"].map(KELAS.index).values
grup = df["grup"].values
latih = np.where(df["split"] == "dev")[0]
uji = np.where(df["split"] == "test")[0]
fold = df["fold"].values[latih]
y_latih, y_uji = y[latih], y[uji]

assert df.groupby("grup")["split"].nunique().max() == 1
assert df.iloc[latih].groupby("grup")["fold"].nunique().max() == 1

bagian = np.where(df["split"] == "test", "uji", "fold " + (df["fold"] + 1).astype(str))
pd.crosstab(pd.Series(bagian, name="bagian"), df["label"], margins=True, margins_name="total")[KELAS + ["total"]]
''')

md("## Metrik")
code(r'''
def f1_per_kelas(asli, prediksi):
    cm = np.bincount(asli * 4 + prediksi, minlength=16).reshape(4, 4)
    return 2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)


def macro_f1(asli, prediksi):
    return f1_per_kelas(asli, prediksi).mean()


def f1_tiap_fold(prediksi):
    return np.array([macro_f1(y_latih[fold == f], prediksi[fold == f]) for f in range(5)])


def fold_dalam(idx):
    return list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(idx, y[idx], grup[idx]))


hasil_cv, hasil_uji = {}, {}
prob_cv, prob_uji = {}, {}
setelan = {}

hasil_cv["Mayoritas"] = np.zeros(len(latih), int)
hasil_uji["Mayoritas"] = np.zeros(len(uji), int)
print("akurasi", round(accuracy_score(y_latih, hasil_cv["Mayoritas"]), 3),
      "macro-F1", round(f1_tiap_fold(hasil_cv["Mayoritas"]).mean(), 3))
''')

md("## Embedding BiomedBERT")
code(r'''
def ekstrak_embedding(teks, batch=32):
    tok = AutoTokenizer.from_pretrained(BIOMEDBERT)
    model = AutoModel.from_pretrained(BIOMEDBERT).to(device).float().eval()
    dim = model.config.hidden_size
    token = np.zeros((len(teks), MAX_LENGTH, dim), np.float16)
    panjang = np.zeros(len(teks), np.int64)

    urutan = np.argsort([len(t) for t in teks])
    for i in range(0, len(teks), batch):
        idx = urutan[i:i + batch]
        enc = tok([teks[j] for j in idx], truncation=True, max_length=MAX_LENGTH, padding=True,
                  return_tensors="pt").to(device)
        with torch.no_grad():
            h = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
        panjang[idx] = enc["attention_mask"].sum(1).cpu().numpy()
        h = h.half().cpu().numpy()
        for baris, j in enumerate(idx):
            token[j, :panjang[j]] = h[baris, :panjang[j]]
    return token, panjang


token, panjang = ekstrak_embedding(df["text_model"].tolist())
gc.collect()
torch.cuda.empty_cache()
print(token.shape, "mencapai 256 token:", (panjang == MAX_LENGTH).sum())
''')

md("## Model ML Klasik")
code(r'''
opsi = dict(ngram_range=(1, 2), min_df=2, max_df=0.9, stop_words="english")
PRAPROSES = {
    "TF-IDF": lambda: TfidfVectorizer(sublinear_tf=True, **opsi),
    "BoW": lambda: CountVectorizer(**opsi),
}

lr = LogisticRegression(class_weight="balanced", max_iter=3000)
svm = LinearSVC(class_weight="balanced", max_iter=20000, random_state=SEED)
rf = RandomForestClassifier(class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)
GRID = {
    "NB": (ComplementNB(), {"alpha": [0.1, 0.3, 1.0]}),
    "LR": (lr, {"C": [1.0, 10.0, 100.0]}),
    "SVM": (svm, {"C": [0.1, 0.5, 1.0]}),
    "RF": (rf, {"min_samples_leaf": [1, 2, 5], "n_estimators": [300]}),
}


def latih_konvensional(embedding, nama, tr, te):
    X = df["text_clean"].values
    model, grid = GRID[nama]
    bobot = {"model__sample_weight": compute_sample_weight("balanced", y[tr])} if nama == "NB" else {}
    pipa = Pipeline([("praproses", PRAPROSES[embedding]()), ("model", model)])
    grid = {f"model__{k}": v for k, v in grid.items()}
    pencarian = GridSearchCV(pipa, grid, scoring="f1_macro", cv=fold_dalam(tr)).fit(X[tr], y[tr], **bobot)
    return pencarian.predict(X[te]), pencarian.best_params_[list(grid)[0]]


def jalankan_konvensional(embedding, nama):
    cv, terpilih = np.zeros(len(latih), int), []
    for f in range(5):
        cv[fold == f], s = latih_konvensional(embedding, nama, latih[fold != f], latih[fold == f])
        terpilih.append(s)
    pred_uji, s = latih_konvensional(embedding, nama, latih, uji)
    return {"cv": cv, "uji": pred_uji, "setelan": np.array(terpilih + [s], float)}
''')
code(r'''
for embedding, nama in itertools.product(PRAPROSES, GRID):
    model = f"{embedding} + {nama}"
    h = pakai_simpanan(model, lambda: jalankan_konvensional(embedding, nama))
    hasil_cv[model], hasil_uji[model], setelan[model] = h["cv"], h["uji"], h["setelan"]
    print(f"{model:18s} {f1_tiap_fold(h['cv']).mean():.3f}", flush=True)
''')

md("## BiLSTM dan Hybrid")
code(r'''
class Encoder(nn.Module):
    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.lstm = nn.LSTM(dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)

    def encode(self, x, n):
        paket = pack_padded_sequence(self.dropout(x), n.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = pad_packed_sequence(self.lstm(paket)[0], batch_first=True, total_length=x.shape[1])
        mask = (torch.arange(x.shape[1], device=x.device)[None] < n[:, None]).unsqueeze(-1)
        return h, mask


class BiLSTM(Encoder):
    def __init__(self, dim, hidden=128, dropout=0.3):
        super().__init__(dim, hidden, dropout)
        self.out = nn.Linear(4 * hidden, 4)

    def forward(self, x, n):
        h, mask = self.encode(x, n)
        maks = h.masked_fill(~mask, -1e4).max(1).values
        mean = (h * mask).sum(1) / mask.sum(1)
        return self.out(self.dropout(torch.cat([maks, mean], 1)))


class Hybrid(Encoder):
    def __init__(self, dim, hidden=128, dropout=0.3):
        super().__init__(dim, hidden, dropout)
        self.attention = nn.Linear(2 * hidden, 1)
        self.out = nn.Sequential(nn.Linear(dim + 2 * hidden, 512), nn.GELU(), nn.Dropout(dropout), nn.Linear(512, 4))

    def forward(self, x, n):
        h, mask = self.encode(x, n)
        bobot = torch.softmax(self.attention(h).masked_fill(~mask, -1e4), 1)
        return self.out(self.dropout(torch.cat([x[:, 0], (h * bobot).sum(1)], 1)))
''')
code(r'''
def bobot_kelas(tr):
    return torch.tensor(len(tr) / (4 * np.bincount(y[tr], minlength=4)), dtype=torch.float, device=device)


def ambil_batch(idx):
    x = torch.from_numpy(token[idx, :panjang[idx].max()]).to(device).float()
    return x, torch.tensor(panjang[idx], device=device)


def prediksi_neural(model, idx, batch=128):
    model.eval()
    prob = np.zeros((len(idx), 4), np.float32)
    for i in range(0, len(idx), batch):
        with torch.no_grad():
            prob[i:i + batch] = torch.softmax(model(*ambil_batch(idx[i:i + batch])), -1).cpu().numpy()
    return prob


BAWAAN = {"hidden": 128, "dropout": 0.3, "lr": BILSTM_LR, "batch": BILSTM_BATCH}


def latih_neural(Model, tr, te, epochs, cfg=BAWAAN):
    set_seed()
    model = Model(token.shape[-1], cfg["hidden"], cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss(weight=bobot_kelas(tr))
    rng = np.random.default_rng(SEED)
    per_epoch = []
    for _ in range(epochs):
        model.train()
        acak = rng.permutation(tr)
        for i in range(0, len(acak), cfg["batch"]):
            idx = acak[i:i + cfg["batch"]]
            loss = loss_fn(model(*ambil_batch(idx)), torch.tensor(y[idx], device=device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        per_epoch.append(prediksi_neural(model, te))
    return per_epoch


def pilih_epoch(Model, tr, cfg=BAWAAN):
    skor = np.zeros((3, BILSTM_EPOCHS))
    for k, (a, b) in enumerate(fold_dalam(tr)):
        skor[k] = [macro_f1(y[tr[b]], p.argmax(1)) for p in latih_neural(Model, tr[a], tr[b], BILSTM_EPOCHS, cfg)]
    rata_epoch = skor.mean(0)
    return int(rata_epoch.argmax()) + 1, rata_epoch.max()


def jalankan_neural(Model):
    cv, epochs = np.zeros((len(latih), 4), np.float32), []
    for f in range(5):
        tr, te = latih[fold != f], latih[fold == f]
        epochs.append(pilih_epoch(Model, tr)[0])
        cv[fold == f] = latih_neural(Model, tr, te, epochs[-1])[-1]
    epochs.append(pilih_epoch(Model, latih)[0])
    return {"cv": cv, "uji": latih_neural(Model, latih, uji, epochs[-1])[-1], "setelan": np.array(epochs)}
''')
code(r'''
for nama, Model in {"BiLSTM": BiLSTM, "Hybrid": Hybrid}.items():
    model = f"BiomedBERT + {nama}"
    h = pakai_simpanan(model, lambda: jalankan_neural(Model))
    prob_cv[model], prob_uji[model], setelan[model] = h["cv"], h["uji"], h["setelan"]
    hasil_cv[model], hasil_uji[model] = h["cv"].argmax(1), h["uji"].argmax(1)
    print(f"{model} {f1_tiap_fold(hasil_cv[model]).mean():.3f} epoch {h['setelan'].tolist()}", flush=True)
''')

md("## Hyperparameter Tuning Hybrid")
code(r'''
rng = np.random.default_rng(SEED)
KANDIDAT = [BAWAAN]
while len(KANDIDAT) < TUNING_TRIAL:
    c = {k: rng.choice(v).item() for k, v in RUANG_TUNING.items()}
    if c not in KANDIDAT:
        KANDIDAT.append(c)
pd.DataFrame(KANDIDAT).rename_axis("kandidat")
''')
code(r'''
def tuning_hybrid(tr, te):
    hasil = [pilih_epoch(Hybrid, tr, c) for c in KANDIDAT]
    terbaik = int(np.argmax([s for _, s in hasil]))
    epoch = hasil[terbaik][0]
    prob = latih_neural(Hybrid, tr, te, epoch, KANDIDAT[terbaik])[-1]
    return prob, [terbaik, epoch], [s for _, s in hasil]


def jalankan_tuning():
    cv, setelan_fold, skor_dalam = np.zeros((len(latih), 4), np.float32), [], []
    for f in range(5):
        cv[fold == f], s, skor = tuning_hybrid(latih[fold != f], latih[fold == f])
        setelan_fold.append(s)
        skor_dalam.append(skor)
        print(f"fold {f + 1}: kandidat {s[0]}, epoch {s[1]}", flush=True)
    prob_uji_tuning, s, skor = tuning_hybrid(latih, uji)
    setelan_fold.append(s)
    skor_dalam.append(skor)
    return {"cv": cv, "uji": prob_uji_tuning, "setelan": np.array(setelan_fold), "skor_dalam": np.array(skor_dalam)}


model = "BiomedBERT + Hybrid + tuning"
h = pakai_simpanan(model, jalankan_tuning)
prob_cv[model], prob_uji[model], setelan[model] = h["cv"], h["uji"], h["setelan"]
hasil_cv[model], hasil_uji[model] = h["cv"].argmax(1), h["uji"].argmax(1)
print(f"{model} {f1_tiap_fold(hasil_cv[model]).mean():.3f}")
''')
code(r'''
skor_dalam = pd.DataFrame(h["skor_dalam"], [f"fold {f}" for f in range(1, 6)] + ["seluruh latih"]).T
skor_dalam.index.name = "kandidat"
skor_dalam["rata-rata"] = skor_dalam.mean(axis=1)
skor_dalam["dipilih"] = [int((h["setelan"][:, 0] == k).sum()) for k in range(len(KANDIDAT))]
skor_dalam.to_csv(OUTPUT / "tabel" / "tuning_hybrid.csv")
pd.concat([pd.DataFrame(KANDIDAT), skor_dalam.round(3)], axis=1)
''')

md("## Fine-Tuning BART")
code(r'''
teks_model = df["text_model"].values
FOLDER_BART = OUTPUT / "model_bart"


def tokenisasi(tok, teks):
    enc = tok(list(teks), truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt").to(device)
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}


def logit_bart(model, tok, teks, batch=32):
    model.eval()
    logit = np.zeros((len(teks), 4))
    urutan = np.argsort([len(t) for t in teks])
    for i in range(0, len(teks), batch):
        idx = urutan[i:i + batch]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logit[idx] = model(**tokenisasi(tok, [teks[j] for j in idx])).logits.float().cpu().numpy()
    return logit


def finetune_bart(tr, te, simpan_ke=None):
    set_seed()
    rng = np.random.default_rng(SEED)
    tok = AutoTokenizer.from_pretrained(BART)
    model = AutoModelForSequenceClassification.from_pretrained(
        BART, num_labels=4, ignore_mismatched_sizes=True,
        id2label=dict(enumerate(KELAS)), label2id={k: i for i, k in enumerate(KELAS)}).to(device).float()
    opt = torch.optim.AdamW(model.parameters(), lr=BART_LR, weight_decay=0.01)
    langkah = BART_EPOCHS * math.ceil(len(tr) / BART_BATCH)
    jadwal = get_linear_schedule_with_warmup(opt, int(0.1 * langkah), langkah)
    loss_fn = nn.CrossEntropyLoss(weight=bobot_kelas(tr))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    for epoch in range(BART_EPOCHS):
        model.train()
        acak, total = rng.permutation(tr), []
        for i in range(0, len(acak), BART_BATCH):
            idx = acak[i:i + BART_BATCH]
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                logit = model(**tokenisasi(tok, teks_model[idx])).logits
            loss = loss_fn(logit.float(), torch.tensor(y[idx], device=device))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            jadwal.step()
            total.append(loss.item())
        print(f"  epoch {epoch + 1} loss {np.mean(total):.3f}", flush=True)

    prob = softmax(logit_bart(model, tok, teks_model[te]), axis=1)
    if simpan_ke:
        model.half().save_pretrained(simpan_ke)
        tok.save_pretrained(simpan_ke)
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return {"prob": prob}
''')
code(r'''
cv = np.zeros((len(latih), 4))
for f in range(5):
    print("fold", f + 1)
    cv[fold == f] = pakai_simpanan(f"BART fold {f + 1}", lambda: finetune_bart(latih[fold != f], latih[fold == f]))["prob"]
    print("  macro-F1", round(macro_f1(y_latih[fold == f], cv[fold == f].argmax(1)), 3), flush=True)

print("seluruh data latih")
prob_cv["BART fine-tune"] = cv
prob_uji["BART fine-tune"] = pakai_simpanan("BART uji", lambda: finetune_bart(latih, uji, FOLDER_BART))["prob"]
hasil_cv["BART fine-tune"] = prob_cv["BART fine-tune"].argmax(1)
hasil_uji["BART fine-tune"] = prob_uji["BART fine-tune"].argmax(1)
print("rata-rata macro-F1", round(f1_tiap_fold(hasil_cv["BART fine-tune"]).mean(), 3))
''')

md("## Perbandingan Model")
code(r'''
baris = []
for model in hasil_cv:
    skor = f1_tiap_fold(hasil_cv[model])
    per_kelas = f1_per_kelas(y_latih, hasil_cv[model])
    baris.append({"model": model, "cv_macro_f1": skor.mean(), "cv_std": skor.std(ddof=1),
                  **{f"f1_{k}": v for k, v in zip(KELAS, per_kelas)},
                  "uji_macro_f1": macro_f1(y_uji, hasil_uji[model]),
                  "uji_akurasi": accuracy_score(y_uji, hasil_uji[model])})

    for bagian, idx, pred, prob in [("latih", latih, hasil_cv, prob_cv), ("uji", uji, hasil_uji, prob_uji)]:
        tabel = df.iloc[idx][["mdr_report_key", "fold", "label"]].copy()
        tabel["prediksi"] = [KELAS[i] for i in pred[model]]
        if model in prob:
            tabel[[f"p_{k}" for k in KELAS]] = prob[model]
        nama = re.sub(r"[^A-Za-z0-9]+", "_", model)
        tabel.to_csv(OUTPUT / "prediksi" / f"{bagian}_{nama}.csv", index=False)

perbandingan = pd.DataFrame(baris).sort_values("cv_macro_f1", ascending=False).reset_index(drop=True)
perbandingan.to_csv(OUTPUT / "tabel" / "perbandingan_model.csv", index=False)
perbandingan.round(3)
''')
code(r'''
KELOMPOK = {
    "ML: TF-IDF": {m: f"TF-IDF + {m}" for m in GRID},
    "ML: BoW": {m: f"BoW + {m}" for m in GRID},
    "DL: BiomedBERT dan BART": {"BiLSTM": "BiomedBERT + BiLSTM", "Hybrid": "BiomedBERT + Hybrid",
                                "Hybrid\n+ tuning": "BiomedBERT + Hybrid + tuning", "BART\nfine-tune": "BART fine-tune"},
}
nilai = perbandingan.set_index("model")["cv_macro_f1"]

fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True, constrained_layout=True)
for a, (judul, isi) in zip(ax, KELOMPOK.items()):
    s = pd.Series({k: nilai[v] for k, v in isi.items()})
    a.bar_label(a.bar(s.index, s, color=[BIRU if v == s.max() else ABU for v in s]), fmt="%.3f")
    a.set_title(judul)
    a.set_ylim(0, 0.9)
ax[0].set_ylabel("macro-F1 (5 fold)")
simpan_gambar("per_kelompok")
''')

md("## Hasil K-Fold")
code(r'''
per_fold = pd.DataFrame({model: f1_tiap_fold(hasil_cv[model]) for model in perbandingan["model"]},
                        [f"fold {f}" for f in range(1, 6)]).T
per_fold["rata-rata"] = per_fold.mean(axis=1)
per_fold["std"] = per_fold.iloc[:, :5].std(axis=1, ddof=1)
per_fold.to_csv(OUTPUT / "tabel" / "macro_f1_per_fold.csv")
per_fold.round(3)
''')
code(r'''
urutan = per_fold.drop("Mayoritas").sort_values("rata-rata").index
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.boxplot([per_fold.loc[m].iloc[:5] for m in urutan], vert=False, medianprops={"color": ORANYE})
for i, m in enumerate(urutan, 1):
    ax.scatter(per_fold.loc[m].iloc[:5], [i] * 5, s=12, color=BIRU, zorder=3)
ax.set_yticks(range(1, len(urutan) + 1), urutan)
ax.set_xlabel("macro-F1 tiap fold")
simpan_gambar("sebaran_per_fold")
''')

md("## Uji Beda")
code(r'''
grup_latih = np.unique(grup[latih], return_inverse=True)[1]


def selisih(a, b):
    return (f1_tiap_fold(b) - f1_tiap_fold(a)).mean()


def bootstrap(a, b, n=4000):
    rng = np.random.default_rng(SEED)
    hasil = np.zeros(n)
    for f in range(5):
        anggota = [np.where((fold == f) & (grup_latih == g))[0] for g in np.unique(grup_latih[fold == f])]
        for r in range(n):
            idx = np.concatenate([anggota[g] for g in rng.integers(0, len(anggota), len(anggota))])
            hasil[r] += (macro_f1(y_latih[idx], b[idx]) - macro_f1(y_latih[idx], a[idx])) / 5
    return np.percentile(hasil, [2.5, 97.5])


def uji_permutasi(a, b, n=9999):
    rng = np.random.default_rng(SEED)
    asli = abs(selisih(a, b))
    lebih = 0
    for _ in range(n):
        tukar = (rng.random(grup_latih.max() + 1) < 0.5)[grup_latih]
        lebih += abs(selisih(np.where(tukar, b, a), np.where(tukar, a, b))) >= asli - 1e-12
    return (lebih + 1) / (n + 1)
''')
code(r'''
PASANGAN = [("BoW + LR", "TF-IDF + LR"), ("BiomedBERT + BiLSTM", "BiomedBERT + Hybrid"),
            ("BiomedBERT + Hybrid", "BiomedBERT + Hybrid + tuning"), ("BiomedBERT + Hybrid + tuning", "BART fine-tune")]
baris = []
for a, b in PASANGAN:
    bawah, atas = bootstrap(hasil_cv[a], hasil_cv[b])
    baris.append({"model_a": a, "model_b": b, "selisih": selisih(hasil_cv[a], hasil_cv[b]),
                  "ci_bawah": bawah, "ci_atas": atas, "p": uji_permutasi(hasil_cv[a], hasil_cv[b])})

uji_beda = pd.DataFrame(baris).sort_values("p").reset_index(drop=True)
uji_beda["p_holm"] = np.minimum(1, np.maximum.accumulate(uji_beda["p"].values * np.arange(len(uji_beda), 0, -1)))
uji_beda["berbeda"] = (uji_beda["p_holm"] < 0.05) & (uji_beda["ci_bawah"] * uji_beda["ci_atas"] > 0)
uji_beda.to_csv(OUTPUT / "tabel" / "uji_beda.csv", index=False)
uji_beda.round(4)
''')

md("## Confusion Matrix")
code(r'''
fig, ax = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
for a, judul, asli, pred in [(ax[0], "data latih (5 fold)", y_latih, hasil_cv), (ax[1], "data uji", y_uji, hasil_uji)]:
    cm = confusion_matrix(asli, pred["BART fine-tune"])
    persen = 100 * cm / cm.sum(1, keepdims=True)
    a.imshow(persen, cmap="Blues", vmin=0, vmax=100)
    for i, j in itertools.product(range(4), range(4)):
        a.text(j, i, f"{cm[i, j]}\n{persen[i, j]:.1f}%", ha="center", va="center",
               color="white" if persen[i, j] > 50 else "black")
    a.set_xticks(range(4), KELAS)
    a.set_yticks(range(4), KELAS)
    a.set_xlabel("prediksi BART")
    a.set_ylabel("label pelapor")
    a.set_title(judul)
simpan_gambar("confusion_matrix")
''')

md("## F1 per Kelas")
code(r'''
fig, ax = plt.subplots(figsize=(7, 3.2))
x = np.arange(4)
for geser, model, warna in [(-0.2, "TF-IDF + LR", ORANYE), (0.2, "BART fine-tune", BIRU)]:
    ax.bar_label(ax.bar(x + geser, f1_per_kelas(y_latih, hasil_cv[model]), 0.38, color=warna, label=model), fmt="%.2f")
ax.set_xticks(x, [f"{k}\n(n={(y_latih == i).sum()})" for i, k in enumerate(KELAS)])
ax.set_ylim(0, 1.05)
ax.set_ylabel("F1 (5 fold)")
ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1))
simpan_gambar("f1_lr_vs_bart")
''')

md("## F1 per Periode")
code(r'''
tahun = df["tahun"].values[latih]
PERIODE = {"s.d. 2010": tahun <= 2010, "2011-2019": (tahun > 2010) & (tahun < 2020), "2020 ke atas": tahun >= 2020}
bart = hasil_cv["BART fine-tune"]
f1_periode = pd.DataFrame({p: f1_per_kelas(y_latih[m], bart[m]) for p, m in PERIODE.items()}, KELAS)
n_periode = pd.DataFrame({p: np.bincount(y_latih[m], minlength=4) for p, m in PERIODE.items()}, KELAS)
f1_periode.to_csv(OUTPUT / "tabel" / "f1_per_periode.csv")

fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.imshow(f1_periode, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i, j in itertools.product(range(4), range(3)):
    v = f1_periode.iloc[i, j]
    ax.text(j, i, f"{v:.2f}\nn={n_periode.iloc[i, j]}", ha="center", va="center", color="white" if v > 0.5 else "black")
ax.set_xticks(range(3), PERIODE)
ax.set_yticks(range(4), KELAS)
ax.set_title("F1 BART fine-tune (5 fold)")
simpan_gambar("f1_per_periode")
''')

md("## SHAP TF-IDF + LR")
code(r'''
def gambar_kata(kata_kelas, nama):
    fig, ax = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    for a, kelas in zip(ax.ravel(), KELAS):
        s = kata_kelas[kelas][::-1]
        a.bar_label(a.barh(s.index, s, color=BIRU), fmt="%.3f", padding=2)
        a.set_title(kelas)
        a.margins(x=0.15)
        a.set_xlabel("rata-rata nilai SHAP")
    simpan_gambar(nama)


vectorizer = PRAPROSES["TF-IDF"]()
X = vectorizer.fit_transform(df["text_clean"].values[latih])
model_lr = LogisticRegression(C=setelan["TF-IDF + LR"][-1], class_weight="balanced", max_iter=3000).fit(X, y_latih)
rata_fitur = np.asarray(X.mean(0)).ravel()
fitur = vectorizer.get_feature_names_out()

kata_lr = {}
for i, kelas in enumerate(KELAS):
    rata_kelas = np.asarray(X[y_latih == i].mean(0)).ravel()
    nilai_shap = pd.Series((rata_kelas - rata_fitur) * model_lr.coef_[i], fitur)
    kata_lr[kelas] = nilai_shap[model_lr.coef_[i] > 0].nlargest(8)
pd.concat(kata_lr).to_csv(OUTPUT / "tabel" / "kata_lr.csv")
gambar_kata(kata_lr, "shap_lr")
''')

md("## SHAP BART")
code(r'''
data_uji = df.iloc[uji].reset_index(drop=True)
data_uji["prediksi"] = [KELAS[i] for i in hasil_uji["BART fine-tune"]]
data_uji["skor"] = prob_uji["BART fine-tune"].max(1)

KASUS = []
for asli, pred in [("Death", "Death"), ("Other", "Injury"), ("Malfunction", "Injury")]:
    cocok = data_uji[(data_uji["label"] == asli) & (data_uji["prediksi"] == pred)]
    KASUS += cocok.nlargest(1, "skor").index.tolist()

sampel = {}
for kelas in KELAS:
    d = data_uji[data_uji["label"] == kelas]
    sampel[kelas] = d.sample(min(30, len(d)), random_state=SEED).index.tolist()
dijelaskan = sorted(set(itertools.chain(*sampel.values(), KASUS)))
print({k: len(v) for k, v in sampel.items()}, "total", len(dijelaskan))
''')
code(r'''
def hitung_shap():
    folder = FOLDER_BART if FOLDER_BART.exists() else cari("model.safetensors").parent
    tok = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder).to(device).float()
    ulang = logit_bart(model, tok, teks_model[uji]).argmax(1)
    print("prediksi sama dengan hasil training:", round((ulang == hasil_uji["BART fine-tune"]).mean(), 3))

    def skor_kelas(teks):
        z = logit_bart(model, tok, [str(t) for t in teks], batch=64)
        return np.stack([z[:, k] - logsumexp(np.delete(z, k, 1), axis=1) for k in range(4)], 1)

    def potong(teks):
        posisi = tok(teks, truncation=True, max_length=MAX_LENGTH, return_offsets_mapping=True)["offset_mapping"]
        return teks[:max(akhir for _, akhir in posisi)].strip()

    masker = shap.maskers.Text(r"\W+", mask_token="<mask> ")
    explainer = shap.Explainer(skor_kelas, masker, output_names=KELAS, algorithm="partition", seed=SEED)
    sv = explainer([potong(data_uji["text_model"][i]) for i in dijelaskan], max_evals=500, batch_size=64)
    kata = [[str(w) for w in d] for d in sv.data]

    rng = np.random.default_rng(SEED)
    asli, teratas, acak, kelas = [], [], [], []
    for r, i in enumerate(dijelaskan):
        isi = [j for j, w in enumerate(kata[r]) if re.search(r"\w", w)]
        if len(isi) >= 12:
            k = int(ulang[i])
            top = sorted(isi, key=lambda j: -sv.values[r][j, k])[:5]
            bebas = rng.choice(isi, 5, replace=False).tolist()
            asli.append("".join(kata[r]))
            teratas.append("".join(w for j, w in enumerate(kata[r]) if j not in top))
            acak.append("".join(w for j, w in enumerate(kata[r]) if j not in bebas))
            kelas.append(k)
    skor = [skor_kelas(t)[np.arange(len(kelas)), kelas] for t in (asli, teratas, acak)]

    return {"laporan": np.repeat(dijelaskan, [len(k) for k in kata]),
            "kata": np.array([re.sub(r"\W+", "", w) for k in kata for w in k]),
            "nilai": np.concatenate([sv.values[r] for r in range(len(kata))]),
            "skor": np.array(skor)}


h = pakai_simpanan("SHAP BART", hitung_shap)
shap_bart = pd.DataFrame(h["nilai"], columns=KELAS).assign(laporan=h["laporan"], kata=h["kata"])
shap_bart = shap_bart[shap_bart["kata"] != ""]
''')
code(r'''
kata_bart = {}
for kelas in KELAS:
    s = shap_bart[shap_bart["laporan"].isin(sampel[kelas])]
    per_laporan = s.groupby(["kata", "laporan"])[kelas].sum().unstack()
    minimal = 2 if len(sampel[kelas]) < 10 else 3
    per_laporan = per_laporan[per_laporan.notna().sum(axis=1) >= minimal]
    kata = per_laporan.index
    per_laporan = per_laporan[~kata.isin(ENGLISH_STOP_WORDS) & ~kata.str.isdigit() & (kata.str.len() > 1)]
    kata_bart[kelas] = (per_laporan.sum(axis=1) / len(sampel[kelas])).nlargest(8)
pd.concat(kata_bart).to_csv(OUTPUT / "tabel" / "kata_bart.csv")
gambar_kata(kata_bart, "shap_bart")
''')
code(r'''
asli, teratas, acak = h["skor"]
uji_shap = pd.DataFrame({"penurunan_skor": [(asli - teratas).mean(), (asli - acak).mean()],
                         "peluang_di_bawah_0.5_%": [100 * (teratas < 0).mean(), 100 * (acak < 0).mean()]},
                        ["hapus 5 kata SHAP teratas", "hapus 5 kata acak"])
uji_shap.to_csv(OUTPUT / "tabel" / "uji_shap.csv")
uji_shap.round(2)
''')

md("## Contoh Kasus")
code(r'''
fig, ax = plt.subplots(len(KASUS), 2, figsize=(11, 3.3 * len(KASUS)), width_ratios=[1.5, 1], squeeze=False,
                       constrained_layout=True)
for (kiri, kanan), i in zip(ax, KASUS):
    r = data_uji.loc[i]
    narasi = textwrap.shorten(r["event_text"], 620, placeholder=" ...").replace("$", r"\$")
    kiri.axis("off")
    kiri.set_title(f"{r['mdr_report_key']}: label {r['label']}, prediksi {r['prediksi']}", loc="left")
    kiri.text(0, 0.97, textwrap.fill(narasi, 80), va="top", transform=kiri.transAxes)

    s = shap_bart[shap_bart["laporan"] == i].groupby("kata")[r["prediksi"]].sum()
    s = s[s.abs().nlargest(8).index].sort_values()
    kanan.bar_label(kanan.barh(s.index, s, color=[BIRU if v > 0 else ORANYE for v in s]), fmt="%.2f", padding=2)
    kanan.axvline(0, color=ABU, lw=1)
    kanan.margins(x=0.2)
    kanan.set_title(f"nilai SHAP terhadap {r['prediksi']}")
simpan_gambar("contoh_kasus")
''')

md("## Analisis Kesalahan")
code(r'''
salah = data_uji[data_uji["label"] != data_uji["prediksi"]].copy()
print(f"BART salah {len(salah)} dari {len(data_uji)} laporan uji ({100 * len(salah) / len(data_uji):.1f}%)")
salah[["mdr_report_key", "tahun", "label", "prediksi", "skor", "event_text"]].sort_values("skor", ascending=False) \
    .to_csv(OUTPUT / "tabel" / "kesalahan_uji.csv", index=False)
pasangan = salah.groupby(["label", "prediksi"]).size().sort_values(ascending=False).rename("jumlah").reset_index()
pasangan["persen"] = (100 * pasangan["jumlah"] / len(salah)).round(1)
pasangan
''')
code(r'''
fig, ax = plt.subplots(figsize=(6, 2.6))
benar = data_uji["label"] == data_uji["prediksi"]
ax.boxplot([data_uji.loc[benar, "skor"], data_uji.loc[~benar, "skor"]], vert=False, medianprops={"color": ORANYE})
ax.set_yticks([1, 2], [f"prediksi benar (n={benar.sum()})", f"prediksi salah (n={(~benar).sum()})"])
ax.set_xlabel("peluang kelas terpilih (BART)")
simpan_gambar("keyakinan_benar_salah")
pd.DataFrame({"benar": data_uji.loc[benar, "skor"].describe(), "salah": data_uji.loc[~benar, "skor"].describe()}).round(3)
''')
code(r'''
for _, r in salah.nlargest(5, "skor").iterrows():
    print(f"{r['mdr_report_key']} | label {r['label']} | prediksi {r['prediksi']} ({r['skor']:.2f})")
    print(textwrap.fill(textwrap.shorten(r["event_text"], 500, placeholder=" ..."), 110), "\n")
''')

md("## Pemeriksaan Label Manual")
code(r'''
PILIHAN = KELAS + ["Ambigu", "Informasi kurang"]
oof = pd.concat([df.iloc[latih][["mdr_report_key", "label"]].assign(bart=[KELAS[i] for i in hasil_cv["BART fine-tune"]],
                                                                     lr=[KELAS[i] for i in hasil_cv["TF-IDF + LR"]]),
                 df.iloc[uji][["mdr_report_key", "label"]].assign(bart=[KELAS[i] for i in hasil_uji["BART fine-tune"]],
                                                                  lr=[KELAS[i] for i in hasil_uji["TF-IDF + LR"]])])

cek = pd.read_excel(cari("cek_label_100_terisi.xlsx"), sheet_name="Isi", dtype=str)
cek = cek.rename(columns={"ID laporan": "mdr_report_key", "Label menurut saya": "manual"})[["mdr_report_key", "manual"]]
cek = cek.merge(oof, on="mdr_report_key", validate="one_to_one")
assert len(cek) == 100 and cek["manual"].isin(PILIHAN).all()
pd.crosstab(cek["label"], cek["manual"], margins=True, margins_name="total").reindex(index=KELAS + ["total"],
                                                                                    columns=PILIHAN + ["total"])
''')
code(r'''
jelas = cek[cek["manual"].isin(KELAS)]
cocok = jelas.groupby("label")["manual"].apply(lambda s: (s == s.name).mean()).reindex(KELAS)
bobot = df["label"].value_counts()[KELAS]
ringkas = pd.DataFrame({"sampel": cek["label"].value_counts()[KELAS], "jelas": jelas["label"].value_counts()[KELAS],
                        "% cocok": 100 * cocok, "jumlah di data": bobot})
ringkas.to_csv(OUTPUT / "tabel" / "cek_label_manual.csv")
print(f"cocok mentah {100 * (jelas['manual'] == jelas['label']).mean():.1f}%")
print(f"cocok tertimbang {100 * (cocok * bobot).sum() / bobot.sum():.1f}%")
print(f"kappa manual vs pelapor {cohen_kappa_score(jelas['label'], jelas['manual']):.3f}")
ringkas.round(1)
''')
code(r'''
fig, ax = plt.subplots(figsize=(6, 3))
ax.bar_label(ax.bar(KELAS, 100 * cocok, color=BIRU), fmt="%.0f%%")
ax.set_ylim(0, 105)
ax.set_ylabel("% cocok dengan pelapor")
simpan_gambar("cek_label_manual")
''')
code(r'''
baris = []
for nama, kolom in [("BART fine-tune", "bart"), ("TF-IDF + LR", "lr")]:
    for acuan in ["label", "manual"]:
        asli, pred = jelas[acuan].map(KELAS.index).values, jelas[kolom].map(KELAS.index).values
        baris.append({"model": nama, "acuan": "pelapor" if acuan == "label" else "manual",
                      "akurasi": accuracy_score(asli, pred), "macro_f1": macro_f1(asli, pred),
                      "kappa": cohen_kappa_score(asli, pred)})
model_vs_acuan = pd.DataFrame(baris)
model_vs_acuan.to_csv(OUTPUT / "tabel" / "model_vs_label_manual.csv", index=False)
beda = jelas[jelas["manual"] != jelas["label"]]
print(f"label diperdebatkan {len(beda)} | BART ikut manual {(beda['bart'] == beda['manual']).sum()}"
      f" | ikut pelapor {(beda['bart'] == beda['label']).sum()}")
model_vs_acuan.round(3)
''')
code(r'''
isian = pd.read_excel(cari("analisis_kesalahan_terisi.xlsx"), sheet_name="Isi", dtype=str)
isian = isian.rename(columns={"ID laporan": "mdr_report_key", "Label menurut saya": "manual"})[["mdr_report_key", "manual"]]
salah = salah.merge(isian, on="mdr_report_key", validate="one_to_one")
assert len(salah) == len(isian) and salah["manual"].isin(PILIHAN).all()
salah["kategori"] = np.select(
    [salah["manual"].isin(["Ambigu", "Informasi kurang"]), salah["manual"] == salah["label"],
     salah["manual"] == salah["prediksi"]],
    [salah["manual"], "Model salah", "Label kemungkinan salah"], "Keduanya tidak cocok")
URUT_KATEGORI = ["Label kemungkinan salah", "Model salah", "Keduanya tidak cocok", "Ambigu", "Informasi kurang"]
kategori = salah.groupby("kategori").agg(jumlah=("skor", "size"), median_skor=("skor", "median")).reindex(URUT_KATEGORI)
kategori["persen"] = 100 * kategori["jumlah"] / len(salah)
kategori.to_csv(OUTPUT / "tabel" / "kategori_kesalahan.csv")
kategori.round(3)
''')
code(r'''
fig, ax = plt.subplots(figsize=(7, 3))
ax.bar_label(ax.barh(URUT_KATEGORI[::-1], kategori["jumlah"][::-1], color=BIRU), padding=3)
ax.set_xlabel(f"jumlah kesalahan BART di data uji (n={len(salah)})")
simpan_gambar("kategori_kesalahan")
''')
code(r'''
label_diperbaiki = (salah["kategori"] == "Label kemungkinan salah").sum()
print(f"akurasi uji BART {benar.mean():.3f}; bila {label_diperbaiki} label yang kemungkinan salah dihitung benar: "
      f"{(benar.sum() + label_diperbaiki) / len(data_uji):.3f}")
pd.crosstab([salah["label"], salah["prediksi"]], salah["kategori"]).reindex(columns=URUT_KATEGORI, fill_value=0)
''')
code(r'''
versi = {"torch": torch.__version__, "transformers": transformers.__version__, "sklearn": sklearn.__version__,
         "shap": shap.__version__, "pandas": pd.__version__,
         "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "-"}
(OUTPUT / "info_run.json").write_text(json.dumps(versi, indent=2))
versi
''')

if __name__ == "__main__":
    if NOTEBOOK.exists() and "--paksa" not in sys.argv and any(c.get("outputs") for c in nbf.read(NOTEBOOK, 4).cells):
        sys.exit("notebook sudah berkeluaran; cadangkan dulu lalu pakai --paksa")
    for n, (jenis, s) in enumerate(CELLS):
        if jenis == "code" and not s.startswith("!"):
            compile(s, f"sel {n}", "exec")
    nb = nbf.v4.new_notebook(cells=[nbf.v4.new_markdown_cell(s) if jenis == "md" else nbf.v4.new_code_cell(s)
                                    for jenis, s in CELLS])
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, NOTEBOOK)
    print("ditulis:", NOTEBOOK, "|", len(nb.cells), "sel")
