"""Generator notebook 12: embedding beku BiomedBERT vs BART untuk semua classifier ML (NB, LR, SVM, RF).

    python scripts/build_nb12.py   -> notebooks/12_embedding_biomedbert_bart.ipynb (TANPA keluaran; menolak menimpa notebook berkeluaran, kecuali --paksa)
    python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/12_embedding_biomedbert_bart.ipynb

Hanya CPU. Memakai embedding yang sudah tersimpan (mean pooling, maks 256 token, teks text_tf):
  BiomedBERT: outputs/cache/emb_BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext.npy (notebook 04, urutan data_eksperimen.csv)
  BART (encoder): outputs/nb10/embedding.npz (notebook 10)
Partisi sama dengan notebook 10 (data/processed/data_nb10.csv).
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
CELLS = []
def md(s): CELLS.append(("md", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))


md(r'''
# 12 · Embedding BiomedBERT vs BART untuk semua classifier ML

**Pertanyaan:** bila semua classifier ML memakai embedding beku yang sama, mana yang lebih baik: **BiomedBERT** (biomedis, encoder 768 dimensi) atau **BART** (umum + MNLI, encoder 1024 dimensi)?

| | BiomedBERT | BART |
|---|---|---|
| Naive Bayes (Gaussian) | 1 | 5 |
| Logistic Regression | 2 | 6 |
| SVM linear | 3 | 7 |
| Random Forest | 4 | 8 |

**Rancangan (sama dengan notebook 10)**
- Embedding sudah tersimpan: BiomedBERT dari notebook 04, BART dari notebook 10. Keduanya *mean pooling* token nyata, maksimal 256 token, teks `text_tf`. Embedding tidak melihat label.
- Test = 534 laporan test notebook 08; dev = 3.070 laporan, 5 fold per grup beku. Skor test hanya laporan; pemilihan memakai CV.
- Fitur dibakukan (z-score) di dalam pipeline. Hiperparameter tiap classifier dipilih dengan CV 3 fold per grup **di dalam** data latih tiap fold.
- Ketidakseimbangan: bobot kelas (`class_weight="balanced"`; Naive Bayes memakai `sample_weight` seimbang karena tidak punya `class_weight`).
- Naive Bayes memakai **Gaussian NB**, karena Multinomial NB tidak menerima nilai negatif dari embedding.
- Uji BiomedBERT vs BART per classifier: bootstrap grup berpasangan 4.000 kali dengan aturan "naik nyata" proyek (Δ ≥ 0,020, minimal 4/5 fold, batas bawah CI95 > 0).
''')

md("## 1. Setup, data, dan embedding")
code(r'''
import time, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from IPython.display import display
warnings.filterwarnings("ignore")

SEED, KELAS = 42, ["Injury", "Malfunction", "Death", "Other"]
LAB = {k: i for i, k in enumerate(KELAS)}
OUT = Path("../outputs/nb12"); TAB, FIG, PRED = OUT / "tables", OUT / "figures", OUT / "predictions"
for p in (TAB, FIG, PRED): p.mkdir(parents=True, exist_ok=True)

df = pd.read_csv("../data/processed/data_nb10.csv", dtype={"mdr_report_key": str})
eks = pd.read_csv("../data/processed/data_eksperimen.csv", dtype={"mdr_report_key": str})
assert (eks.mdr_report_key.values == df.mdr_report_key.values).all() and (eks.text_tf.values == df.text_tf.values).all()
z = np.load("../outputs/nb10/embedding.npz", allow_pickle=True)
assert (z["id"].astype(str) == df.mdr_report_key.values).all()
EMB = {"BiomedBERT": np.load("../outputs/cache/emb_BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext.npy"), "BART": z["bart"]}
for k, v in EMB.items(): assert v.shape[0] == len(df) and np.isfinite(v).all()
print({k: v.shape for k, v in EMB.items()})

y, F, G = df.label.map(LAB).values, df.fold.values, df.grup.values
DEV, TES = np.where(df.split == "dev")[0], np.where(df.split == "test")[0]
assert len(DEV) == 3070 and len(TES) == 534 and df.groupby("grup").split.nunique().max() == 1
display(pd.crosstab(df.split + df.fold.map(lambda f: "" if f < 0 else f" fold {f}"), df.label)[KELAS])

def bar_labels(ax, fmt="{:.3f}"):
    for c in ax.containers:
        ax.bar_label(c, labels=[fmt.format(v) for v in c.datavalues], fontsize=8, padding=2)
''')

md(r'''
## 2. Classifier dan grid hiperparameter

| Classifier | Grid (dipilih di dalam data latih) |
|---|---|
| Gaussian NB | `var_smoothing` ∈ {1e-9, 1e-6, 1e-3, 1e-1} |
| Logistic Regression | `C` ∈ {0,001; 0,01; 0,1; 1} |
| SVM linear | `C` ∈ {0,0001; 0,001; 0,01; 0,1} |
| Random Forest (400 pohon) | `min_samples_leaf` ∈ {1, 3, 8} |
''')
code(r'''
KLF = {
    "Naive Bayes": (lambda: make_pipeline(StandardScaler(), GaussianNB()), {"gaussiannb__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]}),
    "Logistic Regression": (lambda: make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000)),
                            {"logisticregression__C": [0.001, 0.01, 0.1, 1.0]}),
    "SVM linear": (lambda: make_pipeline(StandardScaler(), LinearSVC(class_weight="balanced", max_iter=20000, random_state=SEED)),
                   {"linearsvc__C": [0.0001, 0.001, 0.01, 0.1]}),
    "Random Forest": (lambda: make_pipeline(StandardScaler(), RandomForestClassifier(400, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)),
                      {"randomforestclassifier__min_samples_leaf": [1, 3, 8]}),
}
HP = []
def latih(emb, klf, X, tr, te, ke):
    buat, grid = KLF[klf]
    cv = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(X[tr], y[tr], G[tr]))
    kw = {"gaussiannb__sample_weight": compute_sample_weight("balanced", y[tr])} if klf == "Naive Bayes" else {}
    gs = GridSearchCV(buat(), grid, scoring="f1_macro", cv=cv).fit(X[tr], y[tr], **kw)
    HP.append({"embedding": emb, "classifier": klf, "data": ke, **{k.split("__")[1]: v for k, v in gs.best_params_.items()}})
    return gs.predict(X[te])
''')

md("## 3. Latih 8 kombinasi (5 fold + latih dev penuh untuk test)")
code(r'''
OOF, TEST, WAKTU = {}, {}, {}
for klf in KLF:
    for emb, X in EMB.items():
        t0 = time.time(); p = np.full(len(df), -1)
        for f in range(5):
            tr, te = DEV[F[DEV] != f], DEV[F[DEV] == f]
            p[te] = latih(emb, klf, X, tr, te, f"fold {f}")
        OOF[(emb, klf)], TEST[(emb, klf)] = p[DEV], latih(emb, klf, X, DEV, TES, "dev penuh")
        WAKTU[(emb, klf)] = time.time() - t0
        for bagian, idx, pr in (("oof", DEV, OOF[(emb, klf)]), ("test", TES, TEST[(emb, klf)])):
            pd.DataFrame({"mdr_report_key": df.mdr_report_key.values[idx], "y_true": df.label.values[idx],
                          "y_pred": [KELAS[i] for i in pr], "fold": F[idx]}).to_csv(PRED / f"{bagian}_{emb}_{klf.replace(' ', '_')}.csv", index=False)
        print(f"{emb} + {klf}: {WAKTU[(emb, klf)]:.0f} dtk", flush=True)
pd.DataFrame(HP).to_csv(TAB / "03_hiperparameter.csv", index=False)
display(pd.DataFrame(HP).drop(columns="data").groupby(["embedding", "classifier"]).agg(lambda s: s.dropna().value_counts().to_dict()))
''')

md(r'''
## 4. Perbandingan

`cv_macro_f1` = rata-rata ± simpangan baku 5 fold (dasar pemilihan). F1 per kelas CV dihitung dari seluruh prediksi out-of-fold, sehingga F1 Death bertumpu pada 30 kasus.
''')
code(r'''
def f1_kelas(yt, yp):
    cm = np.bincount(yt * 4 + yp, minlength=16).reshape(4, 4); tp = np.diag(cm); d = cm.sum(0) + cm.sum(1)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)
mf = lambda yt, yp: f1_kelas(yt, yp).mean()
yd, Fd = y[DEV], F[DEV]
baris = []
for (emb, klf), p in OOF.items():
    s = [mf(yd[Fd == f], p[Fd == f]) for f in range(5)]; fc, ft = f1_kelas(yd, p), f1_kelas(y[TES], TEST[(emb, klf)])
    baris.append({"classifier": klf, "embedding": emb, "cv_macro_f1": np.mean(s), "cv_std": np.std(s, ddof=1),
                  **{f"cv_f1_{k}": fc[i] for i, k in enumerate(KELAS)}, "cv_death_benar": int(((p == 2) & (yd == 2)).sum()),
                  "test_macro_f1": mf(y[TES], TEST[(emb, klf)]), "test_f1_Death": ft[2], "detik": WAKTU[(emb, klf)]})
H = pd.DataFrame(baris).sort_values("cv_macro_f1", ascending=False).reset_index(drop=True)
H.to_csv(TAB / "04_perbandingan.csv", index=False); display(H.round(3))

pv = H.pivot(index="classifier", columns="embedding", values="cv_macro_f1").loc[list(KLF)][["BiomedBERT", "BART"]]
ax = pv.plot.bar(figsize=(9, 4.5), rot=0); bar_labels(ax)
ax.set_ylabel("Macro-F1 CV 5 fold"); ax.set_ylim(0, max(0.9, pv.values.max() + 0.08)); ax.set_xlabel("")
ax.set_title("Embedding beku BiomedBERT vs BART per classifier"); plt.tight_layout(); plt.savefig(FIG / "04_perbandingan.png", dpi=150); plt.show()
''')

md("## 5. Uji berpasangan BiomedBERT vs BART per classifier (bootstrap grup)")
code(r'''
GRUP = []
for f in range(5):
    i = np.where(Fd == f)[0]; urut = i[np.argsort(G[DEV][i], kind="stable")]
    _, mulai, ukuran = np.unique(G[DEV][urut], return_index=True, return_counts=True); GRUP.append((urut, mulai, ukuran))
def boot(pa, pb, n=4000, seed=42):
    rng = np.random.default_rng(seed); out = np.zeros(n)
    for urut, mulai, ukuran in GRUP:
        for r in range(n):
            g = rng.integers(0, len(mulai), len(mulai)); s = ukuran[g]
            i = urut[np.repeat(mulai[g], s) + np.arange(s.sum()) - np.repeat(np.cumsum(s) - s, s)]
            out[r] += (mf(yd[i], pb[i]) - mf(yd[i], pa[i])) / 5
    return out
cek = boot(OOF[("BART", "Logistic Regression")], OOF[("BART", "Logistic Regression")], n=50); assert (cek == 0).all()
U = []
for klf in KLF:
    pa, pb = OOF[("BiomedBERT", klf)], OOF[("BART", klf)]       # Δ = BART − BiomedBERT
    fa, fb = [mf(yd[Fd == f], pa[Fd == f]) for f in range(5)], [mf(yd[Fd == f], pb[Fd == f]) for f in range(5)]
    bs = boot(pa, pb); lo, hi = np.percentile(bs, [2.5, 97.5]); d = np.mean(fb) - np.mean(fa)
    lebih = "BART" if d > 0 else "BiomedBERT"; naik = sum((b > a) if d > 0 else (a > b) for a, b in zip(fa, fb))
    nyata = abs(d) >= 0.020 and naik >= 4 and (lo > 0 if d > 0 else hi < 0)
    U.append({"classifier": klf, "cv_BiomedBERT": np.mean(fa), "cv_BART": np.mean(fb), "delta_BART_minus_BiomedBERT": d,
              "ci_bawah": lo, "ci_atas": hi, "lebih_tinggi": lebih, "fold_searah": naik, "beda_nyata": nyata})
U = pd.DataFrame(U); U.to_csv(TAB / "05_uji_berpasangan.csv", index=False); display(U.round(4))
''')

md("## 6. Confusion matrix kombinasi terbaik menurut CV")
code(r'''
t = H.iloc[0]; p = OOF[(t.embedding, t.classifier)]
cm = confusion_matrix(yd, p, labels=range(4)); fig, ax = plt.subplots(figsize=(5.5, 4.5))
ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
for i in range(4):
    for j in range(4): ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > .5 * cm[i].sum() else "black")
ax.set_xticks(range(4), KELAS, rotation=30); ax.set_yticks(range(4), KELAS); ax.set_xlabel("Prediksi"); ax.set_ylabel("Asli")
ax.set_title(f"{t.embedding} + {t.classifier} (dev, out-of-fold)"); plt.tight_layout(); plt.savefig(FIG / "06_confusion_terbaik.png", dpi=150); plt.show()
''')

md("## 7. Ringkasan (dihitung otomatis)")
code(r'''
g = H.set_index(["embedding", "classifier"]).cv_macro_f1
r = [f"1. Terbaik menurut CV: {t.embedding} + {t.classifier}, macro-F1 {t.cv_macro_f1:.3f} ± {t.cv_std:.3f} (test {t.test_macro_f1:.3f}, hanya laporan)."]
r.append("2. Per classifier (CV BiomedBERT vs BART): " + "; ".join(f"{s.classifier} {s.cv_BiomedBERT:.3f} vs {s.cv_BART:.3f}"
         + (" (beda nyata)" if s.beda_nyata else " (tidak beda nyata)") for _, s in U.iterrows()) + ".")
r.append(f"3. Rata-rata keempat classifier: BiomedBERT {g.xs('BiomedBERT').mean():.3f}, BART {g.xs('BART').mean():.3f}.")
r.append(f"4. Pembanding: BART fine-tune notebook 10 CV 0,790; fusion BiomedBERT+BART+LR (lokal) 0,679.")
teks = "\n".join(r); print(teks); (TAB / "07_ringkasan.txt").write_text(teks, encoding="utf-8")
print("versi sklearn:", sklearn.__version__)
''')

nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in CELLS]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks/12_embedding_biomedbert_bart.ipynb"
if out.exists() and "--paksa" not in sys.argv and any(c.get("outputs") for c in nbf.read(out, 4).cells):
    sys.exit("notebook sudah berkeluaran; cadangkan dulu lalu pakai --paksa")
nbf.write(nb, out)
print("ditulis:", out, "|", len(nb.cells), "sel")
