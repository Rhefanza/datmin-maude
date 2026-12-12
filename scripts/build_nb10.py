"""Generator notebook 10: DistilBERT & BART sebagai embedding, fusion, dan soft voting (7 kombinasi).

    python scripts/build_nb10.py
      -> data/processed/data_nb10.csv            (test nb08 dibekukan + 5 fold per grup pada sisanya)
      -> notebooks/10_embedding_fusion.ipynb     (TANPA keluaran; menolak menimpa notebook berkeluaran, kecuali --paksa)

Uji kilat lokal: NB10_SMOKE=1 (subset kecil, model mini). Run penuh: python kaggle/run_kaggle_nb10.py --username mdevian
"""
import sys
from pathlib import Path

import nbformat as nbf
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]

# ---------- partisi beku ----------
d = pd.read_csv(ROOT / "data/processed/data_eksperimen.csv", dtype={"mdr_report_key": str})
id_test = set(pd.read_csv(ROOT / "outputs/nb08/tables/05_manifest_test.csv", dtype=str).mdr_report_key)
d = d[["mdr_report_key", "label", "grup", "text_tf"]].copy()
d["split"] = d.mdr_report_key.isin(id_test).map({True: "test", False: "dev"})
assert (d.split == "test").sum() == len(id_test) == 534
d["fold"] = -1
dev = d.index[d.split == "dev"]
sgk = StratifiedGroupKFold(5, shuffle=True, random_state=42)
for f, (_, te) in enumerate(sgk.split(dev, d.loc[dev, "label"], d.loc[dev, "grup"])):
    d.loc[dev[te], "fold"] = f
assert d.groupby("grup").split.nunique().max() == 1
assert d[d.split == "dev"].groupby("grup").fold.nunique().max() == 1
d.to_csv(ROOT / "data/processed/data_nb10.csv", index=False, encoding="utf-8")
print(pd.crosstab(d.fold, d.label))

CELLS = []
def md(s): CELLS.append(("md", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))


md(r'''
# 10 · DistilBERT dan BART: embedding beku, fusion, dan soft voting

| No | Kombinasi | Fitur / cara gabung | Classifier |
|---|---|---|---|
| 1 | DistilBERT + LR | embedding beku (768) | Logistic Regression |
| 2 | DistilBERT + RF | embedding beku (768) | Random Forest |
| 3 | BART + LR | embedding beku encoder (1024) | Logistic Regression |
| 4 | BART + RF | embedding beku encoder (1024) | Random Forest |
| 5 | Fusion DistilBERT+BART + LR | gabung dua embedding (1792) | Logistic Regression |
| 6 | Fusion DistilBERT+BART + RF | gabung dua embedding (1792) | Random Forest |
| 7 | Soft voting DistilBERT + BART | rata-rata probabilitas dua model **fine-tune** | kepala 4 kelas masing-masing |

Dua model fine-tune tunggal dilaporkan sebagai **pembanding** (komponen nomor 7), bukan kombinasi tambahan.

**Rancangan dan alasannya**
- **Test = 534 laporan test notebook 08** (manifest). Train/val notebook 08 tidak bisa dipulihkan, jadi 3.070 sisanya dibagi **5 fold per grup kemiripan**. Partisi dihitung sekali dan disimpan di CSV.
- **Pemilihan kombinasi dengan CV 5 fold**, bukan test. Val tunggal hanya memuat 4 Death sehingga rawan menang kebetulan; pada CV semua 30 Death dev ikut dinilai.
- **Ketidakseimbangan: bobot kelas**, tanpa augmentasi (keputusan 0b). Satu penanganan untuk semua, supaya yang dibandingkan adalah kombinasinya.
- **Hiperparameter LR dan RF** dipilih dengan CV per grup *di dalam* data latih tiap fold (nested).
- **Epoch fine-tune tetap**, tanpa early stopping, karena fold penilai tidak boleh ikut memilih epoch.
- **Bobot voting sama (0,5 : 0,5)**, tidak disetel.
- Test ini sudah pernah dilihat di notebook 08, jadi skornya adalah laporan, bukan dasar memilih.
''')

md("## 1. Setup dan data")
code(r'''
import os, re, gc, json, math, time, glob, random, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch, torch.nn as nn, sklearn, transformers
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from IPython.display import display
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

SMOKE = os.environ.get("NB10_SMOKE") == "1"
SEED, KELAS = 42, ["Injury", "Malfunction", "Death", "Other"]
LAB = {k: i for i, k in enumerate(KELAS)}
dev = "cuda" if torch.cuda.is_available() else "cpu"
assert SMOKE or dev == "cuda", "Run penuh butuh GPU (Kaggle). Untuk uji lokal: NB10_SMOKE=1"
HF_DISTIL = "hf-internal-testing/tiny-random-bert" if SMOKE else "distilbert-base-uncased"
HF_BART = "hf-internal-testing/tiny-random-bart" if SMOKE else "facebook/bart-large-mnli"
MAXLEN = 64 if SMOKE else 256

def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
OUT = Path("/kaggle/working") if KAGGLE else Path("../outputs/nb10_smoke" if SMOKE else "../outputs/nb10")
TAB, FIG, PRED = OUT / "tables", OUT / "figures", OUT / "predictions"
for p in (TAB, FIG, PRED): p.mkdir(parents=True, exist_ok=True)
calon = glob.glob("/kaggle/input/**/data_nb10.csv", recursive=True) if KAGGLE else ["../data/processed/data_nb10.csv"]
df = pd.read_csv(calon[0], dtype={"mdr_report_key": str})
assert df.groupby("grup").split.nunique().max() == 1 and df[df.split == "dev"].groupby("grup").fold.nunique().max() == 1
assert df.text_tf.notna().all()
if SMOKE:
    df = pd.concat([g if k == "Death" else g.sample(50, random_state=SEED) for k, g in df.groupby("label")]).sort_index().reset_index(drop=True)
y = df.label.map(LAB).values
DEV, TES = np.where(df.split == "dev")[0], np.where(df.split == "test")[0]
FOLDS = range(5)
print(dev, "| SMOKE" if SMOKE else "", "| dev", len(DEV), "| test", len(TES))
display(pd.crosstab(df.split + df.fold.map(lambda f: "" if f < 0 else f" fold {f}"), df.label)[KELAS])
WAKTU = {}

def bar_labels(ax, fmt="{:.3f}"):
    for c in ax.containers:
        if hasattr(c, "datavalues"):
            ax.bar_label(c, labels=[fmt.format(v) for v in c.datavalues], fontsize=8, padding=2)
''')

md(r'''
## 2. Ekstraksi embedding beku

*Mean pooling* atas token nyata (padding diabaikan), maksimal 256 token. Untuk BART dipakai keluaran **encoder**. Embedding tidak melihat label, jadi ekstraksi sekali untuk semua data tidak membocorkan apa pun.
''')
code(r'''
def ekstrak(hf, encoder_saja=False, bs=32):
    t0 = time.time(); set_seed()
    tok = AutoTokenizer.from_pretrained(hf); m = AutoModel.from_pretrained(hf)
    m = (m.get_encoder() if encoder_saja else m).to(dev).eval()
    teks = df.text_tf.tolist(); urut = np.argsort([len(t) for t in teks]); E = None
    with torch.inference_mode():
        for i in range(0, len(urut), bs):
            b = urut[i:i + bs]
            x = tok([teks[j] for j in b], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
            h = m(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).last_hidden_state
            k = x["attention_mask"].unsqueeze(-1).float()
            v = ((h * k).sum(1) / k.sum(1)).float().cpu().numpy()
            if E is None: E = np.zeros((len(teks), v.shape[1]), np.float32)
            E[b] = v
    assert np.isfinite(E).all()
    del m; gc.collect(); torch.cuda.empty_cache()
    return E, time.time() - t0

E_D, WAKTU["embedding DistilBERT"] = ekstrak(HF_DISTIL)
E_B, WAKTU["embedding BART"] = ekstrak(HF_BART, encoder_saja=True)
EMB = {"DistilBERT": E_D, "BART": E_B, "Fusion DistilBERT+BART": np.hstack([E_D, E_B])}
print({k: v.shape for k, v in EMB.items()})
np.savez_compressed(OUT / "embedding.npz", distilbert=E_D, bart=E_B, id=df.mdr_report_key.values.astype(str))
''')

md(r'''
## 3. Kombinasi 1–6: embedding + LR / RF

Fitur dibakukan (z-score) **di dalam pipeline**, supaya skala DistilBERT dan BART setara saat digabung. Grid kecil: LR `C`; RF `min_samples_leaf`.
''')
code(r'''
KLF = {
    "LR": (make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000)),
           {"logisticregression__C": [0.001, 0.01, 0.1, 1.0]}),
    "RF": (make_pipeline(StandardScaler(), RandomForestClassifier(50 if SMOKE else 400, class_weight="balanced_subsample",
                                                                  random_state=SEED, n_jobs=-1)),
           {"randomforestclassifier__min_samples_leaf": [1, 3, 8]}),
}
OOF, TEST, HP = {}, {}, []      # nama -> probabilitas (OOF untuk dev, dan test)

def latih_klasik(nama, klf, X, tr, te, ke):
    pipa, grid = KLF[klf]
    cv = StratifiedGroupKFold(3, shuffle=True, random_state=SEED)
    gs = GridSearchCV(pipa, grid, scoring="f1_macro", cv=list(cv.split(X[tr], y[tr], df.grup.values[tr]))).fit(X[tr], y[tr])
    assert list(gs.classes_) == [0, 1, 2, 3]
    HP.append({"kombinasi": nama, "data": ke, **gs.best_params_})
    return gs.predict_proba(X[te])

for emb, X in EMB.items():
    for klf in KLF:
        nama = f"{emb} + {klf}"; t0 = time.time()
        P = np.zeros((len(df), 4))
        for f in FOLDS:
            tr, te = DEV[df.fold.values[DEV] != f], DEV[df.fold.values[DEV] == f]
            P[te] = latih_klasik(nama, klf, X, tr, te, f"fold {f}")
        OOF[nama] = P[DEV]
        TEST[nama] = latih_klasik(nama, klf, X, DEV, TES, "dev penuh")
        WAKTU[nama] = time.time() - t0
        print(f"{nama}: CV gabungan {f1_score(y[DEV], OOF[nama].argmax(1), average='macro'):.3f} | {WAKTU[nama]:.0f} dtk", flush=True)
pd.DataFrame(HP).to_csv(TAB / "03_hiperparameter.csv", index=False)
''')

md(r'''
## 4. Kombinasi 7: soft voting dua model fine-tune

Tiap model dilatih 6 kali (5 fold + dev penuh). AdamW, warm-up 10% + *linear decay*, *gradient clipping* 1,0, fp16, *cross-entropy* berbobot kelas. DistilBERT: lr 3e-5, batch 16, 4 epoch. BART: lr 1e-5, batch 8, 3 epoch. Nilai ini ditetapkan di awal, tidak disetel.
''')
code(r'''
SETEL = {"DistilBERT": (HF_DISTIL, 3e-5, 16, 1 if SMOKE else 4), "BART": (HF_BART, 1e-5, 8, 1 if SMOKE else 3)}
RIWAYAT = []

def finetune(nama, tr, te, ke):
    hf, lr, bs, epochs = SETEL[nama]; set_seed(); rng = np.random.default_rng(SEED)
    tok = AutoTokenizer.from_pretrained(hf)
    m = AutoModelForSequenceClassification.from_pretrained(hf, num_labels=4, ignore_mismatched_sizes=True,
                                                           id2label=dict(enumerate(KELAS)), label2id=LAB).to(dev)
    teks = df.text_tf.values
    def batch(idx):
        x = tok([teks[j] for j in idx], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
        return {"input_ids": x["input_ids"], "attention_mask": x["attention_mask"]}
    amp = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda")
    cnt = np.bincount(y[tr], minlength=4)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(len(tr) / (4 * cnt), dtype=torch.float, device=dev))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    n = epochs * math.ceil(len(tr) / bs); sch = get_linear_schedule_with_warmup(opt, int(0.1 * n), n)
    sc = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    for ep in range(epochs):
        m.train(); tl = []; acak = rng.permutation(tr)
        for i in range(0, len(acak), bs):
            b = acak[i:i + bs]
            with amp(): logit = m(**batch(b)).logits
            loss = lossf(logit.float(), torch.tensor(y[b], device=dev))
            sc.scale(loss).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True); sch.step(); tl.append(loss.item())
        RIWAYAT.append({"model": nama, "data": ke, "epoch": ep + 1, "train_loss": np.mean(tl)})
        print(f"   {nama} {ke} epoch {ep + 1}: train loss {np.mean(tl):.4f}", flush=True)
    m.eval(); P = np.zeros((len(te), 4))
    urut = np.argsort([len(teks[j]) for j in te])
    with torch.inference_mode(), amp():
        for i in range(0, len(te), 32):
            b = urut[i:i + 32]
            P[b] = torch.softmax(m(**batch(te[b])).logits.float(), -1).cpu().numpy()
    assert np.isfinite(P).all()
    del m, opt; gc.collect(); torch.cuda.empty_cache()
    return P

for nama in SETEL:
    t0 = time.time(); P = np.zeros((len(df), 4))
    for f in FOLDS:
        te = DEV[df.fold.values[DEV] == f]
        P[te] = finetune(nama, DEV[df.fold.values[DEV] != f], te, f"fold {f}")
    OOF[f"{nama} fine-tune"] = P[DEV]
    TEST[f"{nama} fine-tune"] = finetune(nama, DEV, TES, "dev penuh")
    WAKTU[f"{nama} fine-tune"] = time.time() - t0
    np.savez(OUT / f"proba_ft_{nama}.npz", oof=P[DEV], test=TEST[f"{nama} fine-tune"])
for S in (OOF, TEST):
    S["Soft voting DistilBERT+BART"] = (S["DistilBERT fine-tune"] + S["BART fine-tune"]) / 2
pd.DataFrame(RIWAYAT).to_csv(TAB / "04_riwayat_epoch.csv", index=False)
''')

md(r'''
## 5. Perbandingan

`cv_macro_f1` = rata-rata ± simpangan baku 5 fold (**dasar pemilihan**). `cv_f1_*` dihitung dari seluruh prediksi out-of-fold gabungan, sehingga F1 Death bertumpu pada 30 kasus, bukan ±6 per fold.
''')
code(r'''
PEMBANDING = {"DistilBERT fine-tune", "BART fine-tune"}
F = df.fold.values[DEV]
mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(4), zero_division=0)
def skor(yt, p, aw):
    o = {f"{aw}_akurasi": accuracy_score(yt, p)}
    f1, re_ = f1_score(yt, p, average=None, labels=range(4), zero_division=0), recall_score(yt, p, average=None, labels=range(4), zero_division=0)
    for i, k in enumerate(KELAS): o[f"{aw}_f1_{k}"] = f1[i]
    o[f"{aw}_recall_Death"] = re_[LAB["Death"]]
    return o
baris = []
for nama in OOF:
    po, pt = OOF[nama].argmax(1), TEST[nama].argmax(1)
    s = [mf1(y[DEV][F == f], po[F == f]) for f in FOLDS]
    baris.append({"kombinasi": nama, "jenis": "pembanding" if nama in PEMBANDING else "kombinasi",
                  "cv_macro_f1": np.mean(s), "cv_std": np.std(s, ddof=1), "cv_macro_f1_gabungan": mf1(y[DEV], po),
                  **skor(y[DEV], po, "cv"), "test_macro_f1": mf1(y[TES], pt), **skor(y[TES], pt, "test")})
    for bagian, idx, pr in (("oof", DEV, OOF[nama]), ("test", TES, TEST[nama])):
        o = pd.DataFrame(pr, columns=[f"p_{k}" for k in KELAS])
        o.insert(0, "mdr_report_key", df.mdr_report_key.values[idx]); o.insert(1, "y_true", df.label.values[idx])
        o.insert(2, "y_pred", [KELAS[i] for i in pr.argmax(1)]); o.insert(3, "fold", df.fold.values[idx])
        o.to_csv(PRED / f"{bagian}_{re.sub(r'[^A-Za-z0-9]+', '_', nama)}.csv", index=False)
H = pd.DataFrame(baris).sort_values("cv_macro_f1", ascending=False).reset_index(drop=True)
H.to_csv(TAB / "05_perbandingan.csv", index=False)
display(H.round(3))

fig, ax = plt.subplots(figsize=(12, 5)); xx = np.arange(len(H))
ax.bar(xx - .2, H.cv_macro_f1, .4, label="CV 5 fold (memilih)"); ax.bar(xx + .2, H.test_macro_f1, .4, label="Test (laporan)")
bar_labels(ax); ax.set_xticks(xx, H.kombinasi, rotation=30, ha="right"); ax.set_ylabel("Macro-F1"); ax.legend()
ax.set_title("7 kombinasi dan 2 pembanding"); plt.tight_layout(); plt.savefig(FIG / "05_perbandingan.png", dpi=150); plt.show()
''')

md(r'''
## 6. Uji McNemar

McNemar eksak pada prediksi out-of-fold dev: kombinasi terbaik menurut CV lawan semua yang lain, koreksi Holm. Yang diuji adalah **akurasi** (didominasi Injury), bukan macro-F1. Pemenangnya dipilih dari data yang sama, jadi nilai p bersifat deskriptif.
''')
code(r'''
terbaik = H[H.jenis == "kombinasi"].iloc[0].kombinasi
b1 = OOF[terbaik].argmax(1) == y[DEV]; M = []
for nama in H.kombinasi:
    if nama == terbaik: continue
    b2 = OOF[nama].argmax(1) == y[DEV]; a, b = int((b1 & ~b2).sum()), int((~b1 & b2).sum())
    M.append({"lawan": nama, "hanya_terbaik_benar": a, "hanya_lawan_benar": b, "p": binomtest(a, a + b).pvalue if a + b else 1.0})
M = pd.DataFrame(M).sort_values("p").reset_index(drop=True)
M["p_holm"] = np.minimum(1, np.maximum.accumulate(M.p * (len(M) - np.arange(len(M)))))
M.to_csv(TAB / "06_mcnemar.csv", index=False)
print("Terbaik menurut CV:", terbaik); display(M.round(4))
''')

md("## 7. Confusion matrix dan kesepakatan dua model")
code(r'''
fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, jud, yt, p in ((axs[0], "dev (out-of-fold)", y[DEV], OOF[terbaik].argmax(1)), (axs[1], "test", y[TES], TEST[terbaik].argmax(1))):
    cm = confusion_matrix(yt, p, labels=range(4)); ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4): ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > .5 * cm[i].sum() else "black")
    ax.set_xticks(range(4), KELAS, rotation=30); ax.set_yticks(range(4), KELAS); ax.set_title(f"{terbaik}: {jud}"); ax.set_xlabel("Prediksi"); ax.set_ylabel("Asli")
plt.tight_layout(); plt.savefig(FIG / "07_confusion.png", dpi=150); plt.show()

# Soft voting hanya berguna bila dua model salah pada kasus yang berbeda
bd, bb = (OOF[f"{m} fine-tune"].argmax(1) == y[DEV] for m in ("DistilBERT", "BART"))
bv = OOF["Soft voting DistilBERT+BART"].argmax(1) == y[DEV]
SP = pd.DataFrame([{"keadaan": k, "jumlah": int(m.sum()), "voting_benar": int((m & bv).sum())} for k, m in
                   (("keduanya benar", bd & bb), ("hanya DistilBERT benar", bd & ~bb), ("hanya BART benar", ~bd & bb), ("keduanya salah", ~bd & ~bb))])
SP.to_csv(TAB / "07_kesepakatan.csv", index=False); display(SP)
''')

md("## 8. Ringkasan (dihitung otomatis)")
code(r'''
r = H[H.kombinasi == terbaik].iloc[0]; g = H.set_index("kombinasi").cv_macro_f1
sv, komp = "Soft voting DistilBERT+BART", max(g["DistilBERT fine-tune"], g["BART fine-tune"])
teks = f"""1. Terbaik menurut CV: {terbaik}, macro-F1 {r.cv_macro_f1:.3f} ± {r.cv_std:.3f}; test {r.test_macro_f1:.3f} (F1 Death test {r.test_f1_Death:.3f}, hanya {int((y[TES] == LAB['Death']).sum())} kasus).
2. LR vs RF (CV): """ + "; ".join(f"{e} {g[e + ' + LR']:.3f} vs {g[e + ' + RF']:.3f}" for e in EMB) + f"""
3. Fusion vs embedding tunggal terbaik (LR): {g['Fusion DistilBERT+BART + LR']:.3f} vs {max(g['DistilBERT + LR'], g['BART + LR']):.3f}.
4. Soft voting vs komponen terbaik: {g[sv]:.3f} vs {komp:.3f}.
5. Jumlah lawan yang berbeda bermakna (p Holm < 0,05, akurasi): {int((M.p_holm < .05).sum())} dari {len(M)}.
6. Skor test notebook 08 (BART ROS+aug 0,722) dilatih pada 2.536 laporan; di sini 3.070. Test sama, data latih dan penanganan berbeda."""
print(("[SMOKE: angka tidak bermakna]\n" if SMOKE else "") + teks)
(TAB / "08_ringkasan.txt").write_text(teks, encoding="utf-8")
json.dump({"smoke": SMOKE, "terbaik_cv": terbaik, "detik": WAKTU, "versi": {"torch": torch.__version__, "transformers": transformers.__version__,
           "sklearn": sklearn.__version__, "numpy": np.__version__}}, open(OUT / "run_info.json", "w"), indent=2)
''')

nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in CELLS]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks/10_embedding_fusion.ipynb"
if out.exists() and "--paksa" not in sys.argv and any(c.get("outputs") for c in nbf.read(out, 4).cells):
    sys.exit("notebook sudah berkeluaran; cadangkan dulu lalu pakai --paksa")
nbf.write(nb, out)
print("ditulis:", out, "|", len(nb.cells), "sel")
