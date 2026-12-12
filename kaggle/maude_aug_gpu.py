"""Kernel Kaggle (GPU): augmentasi back-translation pada DATA TRAIN saja + DistilBERT train/val/test.

Masukan : maude_tvt.csv (mdr_report_key, label, split, event_text, text_tf)
Keluaran: /kaggle/working/
  aug_backtranslation.csv        teks hasil back-translation (train, kelas Death & Other; de dan fr)
  emb_aug_<model>.npy            embedding beku untuk teks augmentasi (urutan = aug_backtranslation.csv)
  ft_tvt_<skenario>.csv          probabilitas DistilBERT untuk val & test; skenario: tanpa_aug, aug_de, aug_de_fr
  run_info_aug.json              waktu, epoch terbaik (dipilih dengan macro-F1 val), info GPU
Embedding teks ASLI tidak dihitung ulang (sudah ada dari kernel sebelumnya).
"""
import glob
import json
import re
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import (AutoModel, AutoModelForSequenceClassification, AutoTokenizer, MarianMTModel,
                          MarianTokenizer, get_linear_schedule_with_warmup)

KELAS = ["Injury", "Malfunction", "Death", "Other"]
KELAS_AUG = ["Death", "Other"]
SEED = 42
OUT = "/kaggle/working"
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED)
info = {"device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None, "detik": {}, "epoch_terbaik": {}}

# sama persis dengan src/util.py (kata pembocor dihapus SETELAH augmentasi)
POLA_BOCOR = re.compile(r"\b(injur\w*|serious\w*|harm\w*|malfunction\w*|deaths?)\b")


def ke_text_tf(t):
    return re.sub(r"\s+", " ", POLA_BOCOR.sub(" ", t.lower())).strip()


d = pd.read_csv(glob.glob("/kaggle/input/**/maude_tvt.csv", recursive=True)[0], dtype={"mdr_report_key": str})
print(d.split.value_counts().to_dict(), dev, info["gpu"], flush=True)

# ---------------- 1. Back-translation (train, Death & Other) ----------------
def kalimat(teks):
    t = teks.lower()
    s = [x.strip() for x in re.split(r"(?<=[.!?])\s+", t) if x.strip()]
    return [x[0].upper() + x[1:] for x in s]


def terjemah(kal, nama, bs=32):
    tok = MarianTokenizer.from_pretrained(nama)
    mdl = MarianMTModel.from_pretrained(nama).to(dev).eval()
    hasil = []
    with torch.inference_mode():
        for i in range(0, len(kal), bs):
            enc = tok(kal[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
            out = mdl.generate(**enc, num_beams=4, max_new_tokens=300)
            hasil += tok.batch_decode(out, skip_special_tokens=True)
    return hasil


sumber = d[(d.split == "train") & d.label.isin(KELAS_AUG)].reset_index(drop=True)
kal_per_lap = [kalimat(t) for t in sumber.event_text]
rata = [k for ks in kal_per_lap for k in ks]
idx = np.repeat(np.arange(len(kal_per_lap)), [len(k) for k in kal_per_lap])
baris = []
for bhs in ["de", "fr"]:
    t0 = time.time()
    maju = terjemah(rata, f"Helsinki-NLP/opus-mt-en-{bhs}")
    balik = terjemah(maju, f"Helsinki-NLP/opus-mt-{bhs}-en")
    for j in range(len(sumber)):
        teks = " ".join(b for b, k in zip(balik, idx) if k == j)
        baris.append({"mdr_report_key": sumber.mdr_report_key[j], "label": sumber.label[j], "bahasa": bhs,
                      "text_aug": teks, "text_tf": ke_text_tf(teks)})
    info["detik"][f"backtranslation_{bhs}"] = time.time() - t0
    print("back-translation", bhs, f"{time.time() - t0:.0f}s", flush=True)
aug = pd.DataFrame(baris)
aug.to_csv(f"{OUT}/aug_backtranslation.csv", index=False)
print(aug.groupby(["bahasa", "label"]).size().to_dict(), flush=True)


# ---------------- 2. Embedding beku untuk teks augmentasi ----------------
def embed(nama, teks, batch=64, max_len=256):
    tok = AutoTokenizer.from_pretrained(nama)
    mdl = AutoModel.from_pretrained(nama).to(dev).eval()
    urut = np.argsort([len(t) for t in teks])
    out = np.zeros((len(teks), mdl.config.hidden_size), np.float32)
    with torch.inference_mode():
        for i in range(0, len(urut), batch):
            ix = urut[i:i + batch]
            enc = tok([teks[j] for j in ix], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
            h = mdl(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            out[ix] = ((h * m).sum(1) / m.sum(1)).cpu().numpy()
    return out


for hf in ["sentence-transformers/all-MiniLM-L6-v2",
           "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
           "emilyalsentzer/Bio_ClinicalBERT"]:
    t0 = time.time()
    np.save(f"{OUT}/emb_aug_{hf.split('/')[-1]}.npy", embed(hf, aug.text_tf.tolist()))
    info["detik"]["emb_aug_" + hf] = time.time() - t0

# ---------------- 3. DistilBERT: tanpa vs dengan augmentasi ----------------
HF = "distilbert-base-uncased"
MAXEP, LR, BS, MAXLEN = 4, 3e-5, 16, 256
tok = AutoTokenizer.from_pretrained(HF)
lab = {k: i for i, k in enumerate(KELAS)}


def batches(teks, y, acak, rng):
    enc = tok(teks, truncation=True, max_length=MAXLEN)
    idx = np.argsort([len(x) for x in enc["input_ids"]])
    bl = [idx[i:i + BS] for i in range(0, len(idx), BS)]
    if acak:
        rng.shuffle(bl)
    for b in bl:
        pad = tok.pad({"input_ids": [enc["input_ids"][i] for i in b], "attention_mask": [enc["attention_mask"][i] for i in b]},
                      return_tensors="pt")
        yield b, {k: v.to(dev) for k, v in pad.items()}, (torch.tensor(y[b], device=dev) if y is not None else None)


def prediksi(mdl, teks):
    P = np.zeros((len(teks), 4), np.float32)
    mdl.eval()
    with torch.inference_mode():
        for b, x, _ in batches(teks, None, False, None):
            P[b] = torch.softmax(mdl(**x).logits, -1).cpu().numpy()
    return P


tr, va, te = (d[d.split == s].reset_index(drop=True) for s in ["train", "val", "test"])
SKENARIO = {"tanpa_aug": [], "aug_de": ["de"], "aug_de_fr": ["de", "fr"]}
for nama, bhs in SKENARIO.items():
    t0 = time.time()
    tambah = aug[aug.bahasa.isin(bhs)]
    teks_tr = tr.text_tf.tolist() + tambah.text_tf.tolist()
    y_tr = np.array([lab[k] for k in list(tr.label) + list(tambah.label)])
    y_va = va.label.map(lab).values
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    mdl = AutoModelForSequenceClassification.from_pretrained(HF, num_labels=4).to(dev)
    cnt = np.bincount(y_tr, minlength=4)
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(len(y_tr) / (4 * cnt), dtype=torch.float, device=dev))
    opt = torch.optim.AdamW(mdl.parameters(), lr=LR, weight_decay=0.01)
    langkah = MAXEP * int(np.ceil(len(y_tr) / BS))
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * langkah), langkah)
    terbaik, simpan = -1, None
    for ep in range(MAXEP):
        mdl.train()
        for b, x, y in batches(teks_tr, y_tr, True, rng):
            loss = lossf(mdl(**x).logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
        Pv = prediksi(mdl, va.text_tf.tolist())
        f1v = f1_score(y_va, Pv.argmax(1), average="macro", labels=range(4), zero_division=0)
        print(nama, "epoch", ep + 1, "macro-F1 val", round(f1v, 4), flush=True)
        if f1v > terbaik:  # early stopping: simpan prediksi dari epoch dengan macro-F1 val terbaik
            terbaik, ep_best = f1v, ep + 1
            simpan = (Pv, prediksi(mdl, te.text_tf.tolist()))
    Pv, Pt = simpan
    out = pd.concat([pd.DataFrame(Pv, columns=KELAS).assign(mdr_report_key=va.mdr_report_key, split="val"),
                     pd.DataFrame(Pt, columns=KELAS).assign(mdr_report_key=te.mdr_report_key, split="test")])
    out.to_csv(f"{OUT}/ft_tvt_{nama}.csv", index=False)
    info["epoch_terbaik"][nama] = ep_best
    info["detik"]["distilbert_" + nama] = time.time() - t0
    del mdl, opt
    torch.cuda.empty_cache()

json.dump(info, open(f"{OUT}/run_info_aug.json", "w"), indent=2)
print("SELESAI", json.dumps(info), flush=True)
