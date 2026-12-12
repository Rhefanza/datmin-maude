"""Generator notebook 11: BART fine-tune 4 epoch vs 10 epoch sebagai jadwal TETAP (mode seleksi, hanya dev).

    python scripts/build_nb11.py  -> notebooks/11_bart_epoch.ipynb (TANPA keluaran; menolak menimpa notebook berkeluaran, kecuali --paksa)
    python kaggle/run_kaggle_nb11.py --username mdevian

Rancangan: diskusi Claude-Codex 26 Nov 2026 (D:\\claude\\diskusi bro 1 dan bro 2\\2026-11-26-bart-10-epoch-maude.md).
Test 534 TIDAK disentuh. Pembanding: OOF BART 3 epoch notebook 10 (outputs/nb10/predictions/oof_BART_fine_tune.csv).
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
CELLS = []
def md(s): CELLS.append(("md", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))


md(r'''
# 11 · BART fine-tune: 4 epoch vs 10 epoch sebagai jadwal tetap

**Pertanyaan:** apakah melatih BART lebih lama menaikkan macro-F1, dibanding baseline 3 epoch notebook 10 (CV 0,790 ± 0,033)?

| Kandidat | Epoch | Jadwal lr | Catatan |
|---|---|---|---|
| Baseline | 3 | warm-up 10% + linear decay | OOF tersimpan dari notebook 10 |
| **K4** | 4 | sama, dihitung dari 4 epoch | |
| **K10** | 10 | sama, dihitung dari 10 epoch | probabilitas fold penilai juga disimpan **tiap epoch** (kurva) |

**Aturan yang dikunci sebelum run** (diskusi Claude–Codex 26 Nov 2026):
- Hanya **dev** (3.070 laporan, 5 fold per grup beku). Tidak ada latih dev penuh dan **test tidak disentuh**.
- Epoch **tidak dipilih dari kurva**. Kurva K10 hanya deskripsi; titik epoch 4 di kurva itu bukan K4, karena lr-nya belum turun ke nol.
- Kandidat **lolos** bila semua terpenuhi terhadap pembandingnya: Δ rata-rata macro-F1 lima fold ≥ +0,020; minimal 4/5 fold naik; batas bawah interval 95% bootstrap grup berpasangan > 0 (4.000 replikasi, seed 42); Δ F1 tiga kelas (Injury, Malfunction, Other) ≥ 0. Jumlah Death benar dari 30 dilaporkan.
- **Keputusan:** bila K4 dan K10 lolos terhadap baseline, pakai K4, kecuali K10 juga lolos terhadap K4. Holm dipakai atas tiga perbandingan; Holm tidak mengoreksi bias estimasi setelah seleksi.
- Promosi akhir masih butuh konfirmasi seed 43 (run terpisah).
''')

md("## 1. Setup dan data (hanya dev)")
code(r'''
import os, gc, json, math, time, glob, random, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch, torch.nn as nn, sklearn, transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from IPython.display import display
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

SEED, KELAS = 42, ["Injury", "Malfunction", "Death", "Other"]
LAB = {k: i for i, k in enumerate(KELAS)}
dev = "cuda" if torch.cuda.is_available() else "cpu"
assert dev == "cuda", "Notebook ini dijalankan di GPU Kaggle"
HF, LR, BS, MAXLEN = "facebook/bart-large-mnli", 1e-5, 8, 256
KANDIDAT = {"K4": 4, "K10": 10}

def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
OUT = Path("/kaggle/working") if KAGGLE else Path("../outputs/nb11")
TAB, FIG, PRED = OUT / "tables", OUT / "figures", OUT / "predictions"
for p in (TAB, FIG, PRED): p.mkdir(parents=True, exist_ok=True)
def cari(nama):
    c = glob.glob(f"/kaggle/input/**/{nama}", recursive=True) if KAGGLE else [f"../data/processed/{nama}", f"../outputs/nb10/predictions/{nama}"]
    c = [x for x in c if Path(x).exists()]; assert c, nama; return c[0]

df = pd.read_csv(cari("data_nb10.csv"), dtype={"mdr_report_key": str})
df = df[df.split == "dev"].reset_index(drop=True)
assert len(df) == 3070 and df.groupby("grup").fold.nunique().max() == 1 and df.text_tf.notna().all()
y, F, G = df.label.map(LAB).values, df.fold.values, df.grup.values
base = pd.read_csv(cari("oof_BART_fine_tune.csv"), dtype={"mdr_report_key": str}).set_index("mdr_report_key").loc[df.mdr_report_key]
assert (base.y_true.values == df.label.values).all() and (base.fold.values == F).all()
P_BASE = base[[f"p_{k}" for k in KELAS]].values
display(pd.crosstab(F, df.label)[KELAS])
''')

md(r'''
## 2. Fungsi skor dan bootstrap grup berpasangan

Macro-F1 dihitung dengan empat label tetap. Bootstrap: di setiap fold, grup beku diambil ulang dengan pengembalian sebanyak jumlah grup asli; semua laporan dari grup terpilih ikut dengan kelipatan yang sama untuk kedua model; Δ macro-F1 dihitung per fold lalu dirata-rata.
''')
code(r'''
def f1_kelas(yt, yp):
    cm = np.bincount(yt * 4 + yp, minlength=16).reshape(4, 4); tp = np.diag(cm); d = cm.sum(0) + cm.sum(1)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)
mf = lambda yt, yp: f1_kelas(yt, yp).mean()
mf3 = lambda yt, yp: f1_kelas(yt, yp)[[0, 1, 3]].mean()

# indeks grup per fold untuk bootstrap
GRUP = []
for f in range(5):
    idx = np.where(F == f)[0]; urut = idx[np.argsort(G[idx], kind="stable")]
    _, mulai, ukuran = np.unique(G[urut], return_index=True, return_counts=True)
    GRUP.append((urut, mulai, ukuran))

def bootstrap_delta(pa, pb, n=4000, seed=42):
    rng = np.random.default_rng(seed); out = np.zeros(n)
    for f, (urut, mulai, ukuran) in enumerate(GRUP):
        for r in range(n):
            g = rng.integers(0, len(mulai), len(mulai)); s = ukuran[g]
            off = np.arange(s.sum()) - np.repeat(np.cumsum(s) - s, s)
            i = urut[np.repeat(mulai[g], s) + off]
            out[r] += (mf(y[i], pb[i]) - mf(y[i], pa[i])) / 5
    return out

def bandingkan(nama_a, pa, nama_b, pb):
    """b = kandidat, a = pembanding."""
    fa = [mf(y[F == f], pa[F == f]) for f in range(5)]; fb = [mf(y[F == f], pb[F == f]) for f in range(5)]
    f3 = np.mean([mf3(y[F == f], pb[F == f]) - mf3(y[F == f], pa[F == f]) for f in range(5)])
    bs = bootstrap_delta(pa, pb); lo, hi = np.percentile(bs, [2.5, 97.5])
    d = float(np.mean(fb) - np.mean(fa)); naik = int(sum(b > a for a, b in zip(fa, fb)))
    lolos = d >= 0.020 and naik >= 4 and lo > 0 and f3 >= 0
    return {"kandidat": nama_b, "pembanding": nama_a, "cv_pembanding": np.mean(fa), "cv_kandidat": np.mean(fb), "delta": d,
            "fold_naik": naik, "ci_bawah": lo, "ci_atas": hi, "p_bootstrap": min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())),
            "delta_f1_3kelas": f3, "death_benar_pembanding": int(((pa == 2) & (y == 2)).sum()),
            "death_benar_kandidat": int(((pb == 2) & (y == 2)).sum()), "lolos": lolos,
            **{f"delta_fold{f}": fb[f] - fa[f] for f in range(5)}}

# cek alat ukur: baseline harus memberi CV 0,7902 seperti notebook 10
cv_base = np.mean([mf(y[F == f], P_BASE.argmax(1)[F == f]) for f in range(5)])
print("CV baseline:", round(cv_base, 4)); assert abs(cv_base - 0.7902) < 1e-3
# gagal cepat sebelum pelatihan panjang: baseline lawan dirinya sendiri harus Δ = 0 persis
cek = bandingkan("Baseline", P_BASE.argmax(1), "Baseline", P_BASE.argmax(1))
assert cek["delta"] == 0 and cek["ci_bawah"] == 0 == cek["ci_atas"] and not cek["lolos"]
print("cek alat ukur lolos:", {k: cek[k] for k in ("delta", "ci_bawah", "ci_atas", "death_benar_kandidat")})
''')

md(r'''
## 3. Fine-tune BART per fold

Kode latih sama dengan notebook 10 (`finetune`): AdamW, warm-up 10% + *linear decay* dari total langkah kandidat, *gradient clipping* 1,0, fp16, *cross-entropy* berbobot kelas dari data latih fold, seed 42. Untuk K10, fold penilai diprediksi di akhir setiap epoch.
''')
code(r'''
tok = AutoTokenizer.from_pretrained(HF)
TEKS = df.text_tf.values
def batch(idx):
    x = tok([TEKS[j] for j in idx], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
    return {"input_ids": x["input_ids"], "attention_mask": x["attention_mask"]}
amp = lambda: torch.autocast("cuda", dtype=torch.float16)

def prediksi(m, te):
    m.eval(); P = np.zeros((len(te), 4)); urut = np.argsort([len(TEKS[j]) for j in te])
    with torch.inference_mode(), amp():
        for i in range(0, len(te), 32):
            b = urut[i:i + 32]; P[b] = torch.softmax(m(**batch(te[b])).logits.float(), -1).cpu().numpy()
    assert np.isfinite(P).all(); return P

RIWAYAT, KURVA = [], {}
def finetune(nama, epochs, tr, te, f, tiap_epoch):
    set_seed(); rng = np.random.default_rng(SEED)
    m = AutoModelForSequenceClassification.from_pretrained(HF, num_labels=4, ignore_mismatched_sizes=True,
                                                           id2label=dict(enumerate(KELAS)), label2id=LAB).to(dev)
    cnt = np.bincount(y[tr], minlength=4)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(len(tr) / (4 * cnt), dtype=torch.float, device=dev))
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    n = epochs * math.ceil(len(tr) / BS); sch = get_linear_schedule_with_warmup(opt, int(0.1 * n), n)
    sc = torch.amp.GradScaler("cuda")
    for ep in range(epochs):
        m.train(); tl = []; acak = rng.permutation(tr); t0 = time.time()
        for i in range(0, len(acak), BS):
            b = acak[i:i + BS]
            with amp(): logit = m(**batch(b)).logits
            loss = lossf(logit.float(), torch.tensor(y[b], device=dev))
            sc.scale(loss).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True); sch.step(); tl.append(loss.item())
        rec = {"kandidat": nama, "fold": f, "epoch": ep + 1, "train_loss": float(np.mean(tl)), "lr_akhir": sch.get_last_lr()[0], "detik": time.time() - t0}
        if tiap_epoch or ep == epochs - 1:
            P = prediksi(m, te)
            if tiap_epoch: KURVA.setdefault(ep + 1, np.zeros((len(df), 4)))[te] = P
            rec["macro_f1_fold"] = mf(y[te], P.argmax(1))
        RIWAYAT.append(rec); print(f"   {nama} fold {f} epoch {ep + 1}: {rec}", flush=True)
    del m, opt; gc.collect(); torch.cuda.empty_cache()
    return P

OOF, WAKTU = {}, {}
for nama, epochs in KANDIDAT.items():
    t0 = time.time(); P = np.zeros((len(df), 4))
    for f in range(5):
        P[F == f] = finetune(nama, epochs, np.where(F != f)[0], np.where(F == f)[0], f, tiap_epoch=(nama == "K10"))
    OOF[nama] = P; WAKTU[nama] = time.time() - t0
    o = pd.DataFrame(P, columns=[f"p_{k}" for k in KELAS])
    o.insert(0, "mdr_report_key", df.mdr_report_key.values); o.insert(1, "y_true", df.label.values)
    o.insert(2, "y_pred", [KELAS[i] for i in P.argmax(1)]); o.insert(3, "fold", F)
    o.to_csv(PRED / f"oof_BART_{nama}.csv", index=False)
    pd.DataFrame(RIWAYAT).to_csv(TAB / "03_riwayat_epoch.csv", index=False)
    print(nama, "selesai", round(WAKTU[nama] / 60, 1), "menit", flush=True)
np.savez_compressed(OUT / "kurva_K10.npz", **{f"epoch{e}": v for e, v in KURVA.items()}, id=df.mdr_report_key.values.astype(str))
assert np.allclose(KURVA[10], OOF["K10"])
''')

md("## 4. Perbandingan dengan aturan yang dikunci")
code(r'''
pr = {"Baseline 3 epoch": P_BASE.argmax(1), "K4": OOF["K4"].argmax(1), "K10": OOF["K10"].argmax(1)}
B = pd.DataFrame([bandingkan("Baseline 3 epoch", pr["Baseline 3 epoch"], "K4", pr["K4"]),
                  bandingkan("Baseline 3 epoch", pr["Baseline 3 epoch"], "K10", pr["K10"]),
                  bandingkan("K4", pr["K4"], "K10", pr["K10"])])
urut = B.p_bootstrap.sort_values().index; m = len(B)
B.loc[urut, "p_holm"] = np.minimum(1, np.maximum.accumulate(B.loc[urut, "p_bootstrap"].values * (m - np.arange(m))))
B.to_csv(TAB / "04_perbandingan.csv", index=False)
display(B.round(4).T)

l4, l10, l10_4 = B.lolos.tolist()
if l4 and l10: keputusan = "K10" if l10_4 else "K4"
elif l4: keputusan = "K4"
elif l10: keputusan = "K10"
else: keputusan = "Baseline 3 epoch (tidak ada kandidat lolos)"
print("Keputusan menurut aturan yang dikunci:", keputusan)
''')

md(r'''
## 5. Kurva K10 per epoch (deskripsi, **bukan** dasar memilih)

Tiap titik = macro-F1 OOF lima fold bila model K10 dihentikan di epoch itu. Garis putus-putus = baseline 3 epoch dan K4. Lr pada kurva ini masih tinggi di epoch awal, jadi titik epoch 3 atau 4 tidak sama dengan baseline atau K4.
''')
code(r'''
K = pd.DataFrame([{"epoch": e, "cv_macro_f1": np.mean([mf(y[F == f], v.argmax(1)[F == f]) for f in range(5)]),
                   "f1_death_gabungan": f1_kelas(y, v.argmax(1))[2], "death_benar": int(((v.argmax(1) == 2) & (y == 2)).sum())}
                  for e, v in sorted(KURVA.items())])
R = pd.DataFrame(RIWAYAT); K = K.merge(R[R.kandidat == "K10"].groupby("epoch").train_loss.mean().rename("train_loss_rata"), on="epoch")
K.to_csv(TAB / "05_kurva_K10.csv", index=False); display(K.round(4))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(K.epoch, K.cv_macro_f1, "o-", label="K10 dihentikan di epoch ini")
ax[0].axhline(B.cv_pembanding[0], ls="--", c="gray", label="Baseline 3 epoch"); ax[0].axhline(B.cv_kandidat[0], ls=":", c="C1", label="K4")
for e, v in zip(K.epoch, K.cv_macro_f1): ax[0].annotate(f"{v:.3f}", (e, v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Macro-F1 OOF (rata-rata 5 fold)"); ax[0].legend(fontsize=8); ax[0].set_xticks(K.epoch)
ax[1].plot(K.epoch, K.train_loss_rata, "o-", c="C3"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Train loss rata-rata 5 fold"); ax[1].set_xticks(K.epoch)
ax[0].set_title("Kurva K10 (deskripsi)"); ax[1].set_title("Train loss K10")
plt.tight_layout(); plt.savefig(FIG / "05_kurva_K10.png", dpi=150); plt.show()
''')

md("## 6. Ringkasan (dihitung otomatis)")
code(r'''
baris =[f"Baseline 3 epoch CV {cv_base:.3f}."]
for _, s in B.iterrows():
    baris.append(f"{s.kandidat} vs {s.pembanding}: CV {s.cv_kandidat:.3f} (Δ {s.delta:+.3f}, {s.fold_naik}/5 fold naik, CI95 [{s.ci_bawah:+.3f}; {s.ci_atas:+.3f}], "
                 f"Δ F1 3 kelas {s.delta_f1_3kelas:+.3f}, Death benar {s.death_benar_pembanding}->{s.death_benar_kandidat}/30, p Holm {s.p_holm:.3f}) -> {'LOLOS' if s.lolos else 'gagal'}.")
puncak = K.loc[K.cv_macro_f1.idxmax()]
baris.append(f"Kurva K10 (deskripsi): puncak di epoch {int(puncak.epoch)} ({puncak.cv_macro_f1:.3f}); epoch 10 = {K.cv_macro_f1.iloc[-1]:.3f}. Puncak ini TIDAK dipakai memilih.")
baris.append(f"Keputusan: {keputusan}. Promosi masih butuh konfirmasi seed 43; test belum dibuka.")
teks = "\n".join(baris); print(teks); (TAB / "06_ringkasan.txt").write_text(teks, encoding="utf-8")
json.dump({"keputusan": keputusan, "detik": WAKTU, "versi": {"torch": torch.__version__, "transformers": transformers.__version__,
           "sklearn": sklearn.__version__, "numpy": np.__version__}}, open(OUT / "run_info.json", "w"), indent=2)
''')

nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in CELLS]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks/11_bart_epoch.ipynb"
if out.exists() and "--paksa" not in sys.argv and any(c.get("outputs") for c in nbf.read(out, 4).cells):
    sys.exit("notebook sudah berkeluaran; cadangkan dulu lalu pakai --paksa")
nbf.write(nb, out)
print("ditulis:", out, "|", len(nb.cells), "sel")
