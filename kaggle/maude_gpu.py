"""Kernel Kaggle (GPU) untuk proyek MAUDE MRI 4 kelas.

Masukan : dataset privat berisi maude_data.csv (mdr_report_key, label, fold, text_tf)
Keluaran: /kaggle/working/
  emb_<model>.npy                  embedding beku (mean pooling, maks 256 token) 3 model
  zeroshot_bart_mnli.csv           skor zero-shot 4 kelas (BART-MNLI)
  ft_distilbert_fold{0..4}.csv     probabilitas out-of-fold fine-tune DistilBERT
  run_info.json                    waktu tiap tahap + info GPU
Logistic Regression di atas embedding dan seluruh evaluasi dikerjakan lokal (notebook 04).
"""
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import (AutoModel, AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup, pipeline)

KELAS = ["Injury", "Malfunction", "Death", "Other"]
SEED = 42
OUT = "/kaggle/working"
dev = "cuda" if torch.cuda.is_available() else "cpu"
info = {"device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None, "detik": {}}

src = glob.glob("/kaggle/input/**/maude_data.csv", recursive=True)[0]
d = pd.read_csv(src, dtype={"mdr_report_key": str})
teks = d.text_tf.tolist()
print(len(d), dev, info["gpu"], flush=True)


# ---------- 1. Embedding beku (mean pooling) ----------
def embed(nama, batch=64, max_len=256):
    tok = AutoTokenizer.from_pretrained(nama)
    mdl = AutoModel.from_pretrained(nama).to(dev).eval()
    urut = np.argsort([len(t) for t in teks])
    out = np.zeros((len(teks), mdl.config.hidden_size), np.float32)
    with torch.inference_mode():
        for i in range(0, len(urut), batch):
            idx = urut[i:i + batch]
            enc = tok([teks[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
            h = mdl(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            out[idx] = ((h * m).sum(1) / m.sum(1)).cpu().numpy()
    return out


for hf in ["sentence-transformers/all-MiniLM-L6-v2",
           "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
           "emilyalsentzer/Bio_ClinicalBERT"]:
    t0 = time.time()
    np.save(f"{OUT}/emb_{hf.split('/')[-1]}.npy", embed(hf))
    info["detik"][hf] = time.time() - t0
    print("embed", hf, f"{info['detik'][hf]:.0f}s", flush=True)

# cakupan 256 token
tk = AutoTokenizer.from_pretrained("microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext")
n_tok = np.array([len(tk(t)["input_ids"]) for t in teks])
info["token_median"] = float(np.median(n_tok))
info["token_le_256_persen"] = float((n_tok <= 256).mean() * 100)

# ---------- 2. Zero-shot BART-MNLI ----------
DESKRIPSI = {"Injury": "a patient or person who was hurt, burned or injured",
             "Malfunction": "a device problem or failure where nobody was hurt",
             "Death": "a patient who died",
             "Other": "some other unclear event"}
t0 = time.time()
zs = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=0 if dev == "cuda" else -1)
pendek = [" ".join(t.split()[:180]) for t in teks]
hasil = zs(pendek, candidate_labels=list(DESKRIPSI.values()), hypothesis_template="This report describes {}.", batch_size=32)
balik = {v: k for k, v in DESKRIPSI.items()}
pd.DataFrame([{balik[l]: s for l, s in zip(o["labels"], o["scores"])} for o in hasil])[KELAS].to_csv(f"{OUT}/zeroshot_bart_mnli.csv", index=False)
info["detik"]["bart-large-mnli"] = time.time() - t0
print("zeroshot", f"{info['detik']['bart-large-mnli']:.0f}s", flush=True)
del zs
torch.cuda.empty_cache()

# ---------- 3. Fine-tune DistilBERT 5 fold ----------
HF = "distilbert-base-uncased"
EPOCH, LR, BS, MAXLEN = 3, 3e-5, 16, 256
tok = AutoTokenizer.from_pretrained(HF)
enc = tok(teks, truncation=True, max_length=MAXLEN)
y_all = d.label.map({k: i for i, k in enumerate(KELAS)}).values


def batches(idx, acak, rng):
    idx = np.array(idx)
    idx = idx[np.argsort([len(enc["input_ids"][i]) for i in idx])]
    bl = [idx[i:i + BS] for i in range(0, len(idx), BS)]
    if acak:
        rng.shuffle(bl)
    for b in bl:
        pad = tok.pad({"input_ids": [enc["input_ids"][i] for i in b],
                       "attention_mask": [enc["attention_mask"][i] for i in b]}, return_tensors="pt")
        yield b, {k: v.to(dev) for k, v in pad.items()}


for f in range(5):
    t0 = time.time()
    tr = np.where(d.fold.values != f)[0]
    te = np.where(d.fold.values == f)[0]
    rng = np.random.default_rng(SEED + f)
    torch.manual_seed(SEED + f)
    mdl = AutoModelForSequenceClassification.from_pretrained(HF, num_labels=4).to(dev)
    cnt = np.bincount(y_all[tr], minlength=4)
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(len(tr) / (4 * cnt), dtype=torch.float, device=dev))
    opt = torch.optim.AdamW(mdl.parameters(), lr=LR, weight_decay=0.01)
    langkah = EPOCH * int(np.ceil(len(tr) / BS))
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * langkah), langkah)
    for ep in range(EPOCH):
        mdl.train()
        tot = 0.0
        for b, x in batches(tr, True, rng):
            loss = lossf(mdl(**x).logits, torch.tensor(y_all[b], device=dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            tot += loss.item() * len(b)
        print(f"fold {f} epoch {ep + 1} loss {tot / len(tr):.4f}", flush=True)
    mdl.eval()
    P = np.zeros((len(te), 4), np.float32)
    pos = {i: k for k, i in enumerate(te)}
    with torch.inference_mode():
        for b, x in batches(te, False, rng):
            p = torch.softmax(mdl(**x).logits, -1).cpu().numpy()
            for i, row in zip(b, p):
                P[pos[i]] = row
    dt = time.time() - t0
    pd.DataFrame(P, columns=KELAS).assign(i=te, detik=dt).to_csv(f"{OUT}/ft_distilbert_fold{f}.csv", index=False)
    info["detik"][f"distilbert_fold{f}"] = dt
    del mdl, opt
    torch.cuda.empty_cache()

json.dump(info, open(f"{OUT}/run_info.json", "w"), indent=2)
print("SELESAI", json.dumps(info), flush=True)
