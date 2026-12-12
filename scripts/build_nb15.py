"""Generator notebook 15: hybrid + pencarian hiperparameter di atas BiomedBERT beku, protokol nb13/nb14 (permintaan pengguna 3 Des 2026).

    python scripts/build_nb15.py   -> notebooks/15_hybrid_hp.ipynb (TANPA keluaran; menolak menimpa notebook berkeluaran, kecuali --paksa)

Data: data/processed/data_nb13.csv + prediksi hybrid nb14 (pembanding, fold identik).
Run penuh (GPU Kaggle, dataset privat, perlu izin pengguna): python kaggle/run_kaggle_nb15.py --username mdevian -> outputs/nb15/
Tidak ada mode uji kilat (larangan pengguna).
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
# 15 · Hybrid + pencarian hiperparameter (BiomedBERT beku)

**Pertanyaan:** apakah menyetel hiperparameter kepala hybrid (BiLSTM + attention + [CLS]) menaikkan macro-F1 dibanding hybrid dengan setelan bawaan notebook 14 (0,748 CV)?

**Rancangan (protokol sama dengan notebook 13/14)**
- Embedding: BiomedBERT beku yang sama (`text_tf`, maks 256 token, keluaran per token).
- Partisi notebook 10: dev 3.070 laporan dalam 5 fold per grup (beku), test 534 hanya laporan.
- **Pencarian acak 8 konfigurasi, nested:** setiap konfigurasi dinilai pada 3 fold grup di dalam data latih tiap fold luar, epoch 1–10. Pasangan (konfigurasi, epoch) dengan rata-rata macro-F1 fold dalam tertinggi dipilih, lalu model dilatih ulang dari awal di seluruh data latih fold luar. Fold luar tidak pernah ikut memilih.
- Konfigurasi 0 = setelan bawaan notebook 14, jadi ruang pencarian selalu memuat pembandingnya.
- Bobot kelas, tanpa augmentasi (keputusan 0b). Untuk test, pencarian diulang di dev penuh lalu model dilatih di seluruh dev.

| Hiperparameter | Pilihan |
|---|---|
| learning rate (AdamW) | 3e-4, 1e-3, 3e-3 |
| dropout | 0,1; 0,3; 0,5 |
| unit BiLSTM per arah | 64, 128, 256 |
| batch | 16, 32, 64 |
| weight decay | 0; 0,01 |

**Kontras yang ditetapkan sebelum run:** hybrid + HP − hybrid notebook 14 (prediksi OOF pada fold identik). Δ rata-rata macro-F1 5 fold, fold naik, CI95 bootstrap grup berpasangan (4.000 kali), p dua sisi uji tukar per grup (9.999 kali). **Naik nyata** bila Δ ≥ +0,020, minimal 4/5 fold naik, batas bawah CI95 > 0, p < 0,05, dan Δ macro-F1 tiga kelas selain Death ≥ 0. Notebook 08 dan 11 menunjukkan tuning sering menaikkan skor seleksi tanpa menaikkan skor yang tidak ikut memilih, jadi kontras ini dinilai pada fold luar.
''')

md("## 1. Setup dan data")
code(r'''
import os, re, gc, json, time, glob, random, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch, torch.nn as nn, sklearn, transformers
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModel, AutoTokenizer
from IPython.display import display
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

SEED, KELAS = 42, ["Injury", "Malfunction", "Death", "Other"]
LAB = {k: i for i, k in enumerate(KELAS)}
HF_BIOMED = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
MAXLEN, EPOCH_MAKS, N_KONFIG = 256, 10, 8
dev = "cuda" if torch.cuda.is_available() else "cpu"
assert dev == "cuda", "Notebook ini dijalankan di Kaggle GPU (python kaggle/run_kaggle_nb15.py)"

def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
OUT = Path("/kaggle/working") if KAGGLE else Path("../outputs/nb15")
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
WAKTU = {}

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
            ax.bar_label(c, labels=[fmt.format(v) for v in c.datavalues], fontsize=8, padding=2)

# Konfigurasi: 0 = bawaan notebook 14, 1..7 = acak (seed tetap, tanpa duplikat)
RUANG = {"lr": [3e-4, 1e-3, 3e-3], "drop": [0.1, 0.3, 0.5], "hid": [64, 128, 256], "bs": [16, 32, 64], "wd": [0.0, 0.01]}
KONFIG = [{"lr": 1e-3, "drop": 0.3, "hid": 128, "bs": 32, "wd": 0.01}]
rng_k = np.random.default_rng(SEED)
while len(KONFIG) < N_KONFIG:
    k = {n: v[rng_k.integers(len(v))] for n, v in RUANG.items()}
    if k not in KONFIG: KONFIG.append(k)
display(pd.DataFrame(KONFIG).rename_axis("konfig"))
''')

md("## 2. Ekstraksi BiomedBERT beku (sama dengan notebook 13/14)")
code(r'''
t0 = time.time(); set_seed()
tok = AutoTokenizer.from_pretrained(HF_BIOMED); enc = AutoModel.from_pretrained(HF_BIOMED).to(dev).eval()
teks = df.text_tf.tolist(); N, H = len(teks), enc.config.hidden_size
HTOK = np.zeros((N, MAXLEN, H), np.float16); LEN = np.zeros(N, np.int64); POOL = np.zeros((N, H), np.float32)
urut = np.argsort([len(t) for t in teks])
with torch.inference_mode():
    for i in range(0, N, 32):
        b = urut[i:i + 32]
        x = tok([teks[j] for j in b], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
        mk = x["attention_mask"]; L = mk.sum(1)
        assert (mk == (torch.arange(mk.shape[1], device=dev)[None] < L[:, None]).long()).all(), "mask bukan awalan"
        h = enc(input_ids=x["input_ids"], attention_mask=mk).last_hidden_state.float(); k = mk.unsqueeze(-1).float()
        POOL[b] = ((h * k).sum(1) / k.sum(1)).cpu().numpy()
        h16 = h.half().cpu().numpy(); Lc = L.cpu().numpy()
        for r, j in enumerate(b):
            HTOK[j, :Lc[r]] = h16[r, :Lc[r]]; LEN[j] = Lc[r]
del enc; gc.collect(); torch.cuda.empty_cache()
assert np.isfinite(HTOK).all() and (LEN > 0).all()
# Gerbang: pooling harus identik dengan notebook 14 (berkas pooling.npz ikut diunggah)
z = np.load(cari("pooling.npz"), allow_pickle=True); assert (z["id"].astype(str) == df.mdr_report_key.values).all()
P0 = z["BiomedBERT_beku"]; cos = (P0 * POOL).sum(1) / (np.linalg.norm(P0, axis=1) * np.linalg.norm(POOL, axis=1))
WAKTU["ekstraksi"] = time.time() - t0
print(f"ekstraksi {WAKTU['ekstraksi']:.0f} dtk | cosine vs nb14 min {cos.min():.6f}")
assert cos.min() >= 0.999, "Representasi berbeda dari notebook 14: berhenti dan selidiki"
HG = torch.from_numpy(HTOK).to(dev); LENT = torch.from_numpy(LEN); YT = torch.tensor(y, device=dev)
''')

md(r'''
## 3. Kepala hybrid dan pencarian nested

Arsitektur sama dengan notebook 13/14; yang disetel hanya hiperparameter di tabel atas, ditambah epoch.
''')
code(r'''
def lstm_packed(lstm, x, L):
    o, _ = lstm(pack_padded_sequence(x, L.cpu(), batch_first=True, enforce_sorted=False))
    return pad_packed_sequence(o, batch_first=True, total_length=x.shape[1])[0]

class KepalaHybrid(nn.Module):
    def __init__(self, H, hid=128, drop=0.3):
        super().__init__()
        self.lstm = nn.LSTM(H, hid, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hid, 1); self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.Linear(H + 2 * hid, 512), nn.GELU(), nn.Dropout(drop), nn.Linear(512, 4))
    def forward(self, x, L):
        l = lstm_packed(self.lstm, self.drop(x), L)
        m = (torch.arange(x.shape[1], device=dev)[None] < L.to(dev)[:, None])
        a = torch.softmax(self.att(l).squeeze(-1).masked_fill(~m, -1e4), -1).unsqueeze(-1)
        return self.head(self.drop(torch.cat([x[:, 0], (l * a).sum(1)], 1)))

def ambil(b):
    bt = torch.as_tensor(b, device=dev); L = LENT[torch.as_tensor(b)]
    return HG[bt, :int(L.max())].float(), L, bt

def prediksi(model, idx, bs=128):
    model.eval(); P = np.zeros((len(idx), 4), np.float32); urut = np.argsort(LEN[idx])
    with torch.inference_mode():
        for i in range(0, len(idx), bs):
            j = urut[i:i + bs]; x, L, _ = ambil(idx[j]); P[j] = torch.softmax(model(x, L), -1).cpu().numpy()
    return P

def latih(k, tr, evals, epochs):
    set_seed(); model = KepalaHybrid(H, k["hid"], k["drop"]).to(dev); rng = np.random.default_rng(SEED)
    cnt = np.bincount(y[tr], minlength=4)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(len(tr) / (4 * np.maximum(cnt, 1)), dtype=torch.float, device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=k["lr"], weight_decay=k["wd"]); hasil = []
    for ep in range(epochs):
        model.train(); acak = rng.permutation(tr)
        for i in range(0, len(acak), k["bs"]):
            x, L, bt = ambil(acak[i:i + k["bs"]])
            loss = lossf(model(x, L), YT[bt])
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        hasil.append([prediksi(model, e) for e in evals])
    del model, opt; torch.cuda.empty_cache()
    return hasil

CARI = []
def cari_latih(tr, te, ke):
    t0 = time.time(); skor = np.zeros((len(KONFIG), EPOCH_MAKS))
    dalam = lipat_dalam(tr)
    for ki, k in enumerate(KONFIG):
        for a, b in dalam:
            h = latih(k, tr[a], [tr[b]], EPOCH_MAKS)
            skor[ki] += np.array([mf(y[tr[b]], h[e][0].argmax(1)) for e in range(EPOCH_MAKS)]) / len(dalam)
        for e in range(EPOCH_MAKS):
            CARI.append({"data": ke, "konfig": ki, **KONFIG[ki], "epoch": e + 1, "f1_dalam_rata": skor[ki, e]})
    ki, e = np.unravel_index(np.argmax(skor), skor.shape)   # seri: konfig dan epoch paling awal
    print(f"   {ke}: konfig {ki} {KONFIG[ki]} epoch {e + 1} (F1 dalam {skor[ki, e]:.3f}; bawaan terbaik {skor[0].max():.3f}) | "
          f"{(time.time() - t0) / 60:.1f} mnt", flush=True)
    return latih(KONFIG[ki], tr, [te], e + 1)[-1][0], int(ki), int(e + 1)

t0 = time.time(); P = np.zeros((len(df), 4), np.float32); PILIH = []
for f in FOLDS:
    tr, te = DEV[Fd != f], DEV[Fd == f]
    P[te], ki, ep = cari_latih(tr, te, f"fold {f}"); PILIH.append({"data": f"fold {f}", "konfig": ki, **KONFIG[ki], "epoch": ep})
Pt, ki, ep = cari_latih(DEV, TES, "dev penuh"); PILIH.append({"data": "dev penuh", "konfig": ki, **KONFIG[ki], "epoch": ep})
WAKTU["hybrid + HP"] = time.time() - t0
OOF_HP, TEST_HP = P[DEV].argmax(1), Pt.argmax(1)
pd.DataFrame(CARI).to_csv(TAB / "01_pencarian.csv", index=False)
PILIH = pd.DataFrame(PILIH); PILIH.to_csv(TAB / "02_terpilih.csv", index=False); display(PILIH)
print(f"hybrid + HP: CV {cvm(OOF_HP):.3f} | {WAKTU['hybrid + HP'] / 60:.1f} mnt")
''')

md("## 4. Perbandingan dengan hybrid notebook 14 (setelan bawaan)")
code(r'''
ib = pd.Series(np.arange(len(df)), index=df.mdr_report_key.values)
def muat(bagian, idx):
    b = pd.read_csv(cari(f"{bagian}_BiomedBERT_beku_Hybrid.csv"), dtype={"mdr_report_key": str})
    pos = ib[b.mdr_report_key].values; assert len(b) == len(idx) and (y[pos] == b.y_true.map(LAB).values).all() and (F[pos] == b.fold.values).all()
    s = np.full(len(df), -1); s[pos] = b.y_pred.map(LAB).values; return s[idx]
OOF_B, TEST_B = muat("oof", DEV), muat("test", TES)
assert abs(cvm(OOF_B) - 0.7481) < 1e-3

baris = []
for nama, p, pt in (("Hybrid (notebook 14, bawaan)", OOF_B, TEST_B), ("Hybrid + HP (notebook 15)", OOF_HP, TEST_HP)):
    s = [mf(yd[Fd == f], p[Fd == f]) for f in FOLDS]; fc, ft = f1_kelas(yd, p), f1_kelas(y[TES], pt)
    baris.append({"model": nama, "cv_macro_f1": np.mean(s), "cv_std": np.std(s, ddof=1), **{f"cv_f1_{k}": fc[i] for i, k in enumerate(KELAS)},
                  "death_TP": int(((p == 2) & (yd == 2)).sum()), "death_FP": int(((p == 2) & (yd != 2)).sum()),
                  "test_macro_f1": mf(y[TES], pt), "test_f1_Death": ft[2]})
T = pd.DataFrame(baris); T.to_csv(TAB / "03_perbandingan.csv", index=False); display(T.round(3))
for bagian, idx, pr in (("oof", DEV, OOF_HP), ("test", TES, TEST_HP)):
    pd.DataFrame({"mdr_report_key": df.mdr_report_key.values[idx], "y_true": df.label.values[idx], "y_pred": [KELAS[i] for i in pr],
                  "fold": F[idx]}).to_csv(PRED / f"{bagian}_BiomedBERT_beku_Hybrid_HP.csv", index=False)

# Kontras terkunci
GRUP = []
for f in FOLDS:
    i = np.where(Fd == f)[0]; urut = i[np.argsort(G[DEV][i], kind="stable")]
    _, mulai, ukuran = np.unique(G[DEV][urut], return_index=True, return_counts=True); GRUP.append((urut, mulai, ukuran))
GID = np.unique(G[DEV], return_inverse=True)[1]
delta = lambda pa, pb: np.mean([mf(yd[Fd == f], pb[Fd == f]) - mf(yd[Fd == f], pa[Fd == f]) for f in FOLDS])
def boot(pa, pb, n=4000):
    rng = np.random.default_rng(SEED); out = np.zeros(n)
    for urut, mulai, ukuran in GRUP:
        for r in range(n):
            g = rng.integers(0, len(mulai), len(mulai)); s = ukuran[g]
            i = urut[np.repeat(mulai[g], s) + np.arange(s.sum()) - np.repeat(np.cumsum(s) - s, s)]
            out[r] += (mf(yd[i], pb[i]) - mf(yd[i], pa[i])) / 5
    return out
def tukar(pa, pb, n=9999):
    rng = np.random.default_rng(SEED); d0 = abs(delta(pa, pb)); lebih = 0
    for _ in range(n):
        m = (rng.random(GID.max() + 1) < 0.5)[GID]; lebih += abs(delta(np.where(m, pb, pa), np.where(m, pa, pb))) >= d0 - 1e-12
    return (lebih + 1) / (n + 1)
fa = [mf(yd[Fd == f], OOF_B[Fd == f]) for f in FOLDS]; fb = [mf(yd[Fd == f], OOF_HP[Fd == f]) for f in FOLDS]
d = delta(OOF_B, OOF_HP); lo, hi = np.percentile(boot(OOF_B, OOF_HP), [2.5, 97.5]); p = tukar(OOF_B, OOF_HP)
d3 = np.mean([mf3(yd[Fd == f], OOF_HP[Fd == f]) - mf3(yd[Fd == f], OOF_B[Fd == f]) for f in FOLDS])
naik = int(sum(b > a for a, b in zip(fa, fb)))
K = {"kontras": "Hybrid + HP − Hybrid bawaan", "delta": d, "fold_naik": naik, "ci_bawah": lo, "ci_atas": hi, "p_tukar": p, "delta_f1_3kelas": d3,
     "naik_nyata": bool(d >= 0.020 and naik >= 4 and lo > 0 and p < 0.05 and d3 >= 0)}
pd.DataFrame([K]).to_csv(TAB / "04_kontras.csv", index=False); display(pd.DataFrame([K]).round(4))

fig, ax = plt.subplots(figsize=(7, 4.5)); xx = np.arange(len(T))
ax.bar(xx - .2, T.cv_macro_f1, .4, yerr=T.cv_std, capsize=3, label="CV 5 fold (memilih)"); ax.bar(xx + .2, T.test_macro_f1, .4, label="Test (laporan)")
bar_labels(ax); ax.set_xticks(xx, T.model); ax.set_ylim(0, 1); ax.set_ylabel("Macro-F1"); ax.legend(loc="lower right")
ax.set_title("Hybrid BiomedBERT beku: setelan bawaan vs hasil pencarian HP"); plt.tight_layout(); plt.savefig(FIG / "04_perbandingan.png", dpi=150); plt.show()
''')

md("## 5. Ringkasan (dihitung otomatis)")
code(r'''
b, h = T.iloc[0], T.iloc[1]
teks = "\n".join([
    f"- Hybrid bawaan (nb14): CV {b.cv_macro_f1:.3f} ± {b.cv_std:.3f}, Death {b.death_TP}/30, test {b.test_macro_f1:.3f}.",
    f"- Hybrid + HP (nb15): CV {h.cv_macro_f1:.3f} ± {h.cv_std:.3f}, Death {h.death_TP}/30, test {h.test_macro_f1:.3f}.",
    f"- Kontras: Δ {K['delta']:+.3f}, {K['fold_naik']}/5 fold naik, CI95 [{K['ci_bawah']:+.3f}; {K['ci_atas']:+.3f}], p {K['p_tukar']:.3f}, "
    f"Δ F1 3 kelas {K['delta_f1_3kelas']:+.3f} → " + ("naik nyata" if K["naik_nyata"] else "bukti belum memenuhi ambang kenaikan") + ".",
    "- Konfigurasi terpilih per fold: " + "; ".join(f"{r.data}: konfig {r.konfig} epoch {r.epoch}" for _, r in PILIH.iterrows()) + "."])
print(teks); (TAB / "05_ringkasan.txt").write_text(teks, encoding="utf-8")
json.dump({"detik": WAKTU, "konfig": KONFIG, "encoder": HF_BIOMED, "gpu": torch.cuda.get_device_name(0),
           "versi": {"torch": torch.__version__, "transformers": transformers.__version__, "sklearn": sklearn.__version__, "numpy": np.__version__}},
          open(OUT / "run_info.json", "w"), indent=2, default=str)
''')

nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in CELLS]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks/15_hybrid_hp.ipynb"
if out.exists() and "--paksa" not in sys.argv and any(c.get("outputs") for c in nbf.read(out, 4).cells):
    sys.exit("notebook sudah berkeluaran; cadangkan dulu lalu pakai --paksa")
nbf.write(nb, out)
print("ditulis:", out, "|", len(nb.cells), "sel")
