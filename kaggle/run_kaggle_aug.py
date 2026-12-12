"""[AUGMENTASI] Unggah dataset PRIVAT (mdr_report_key, label, split, event_text, text_tf) lalu jalankan kernel GPU PRIVAT kaggle/maude_aug_gpu.py,
tunggu, dan unduh hasilnya ke outputs/cache/ (dibaca notebook 04).
Kredensial dipakai sendiri oleh CLI `kaggle` (isi token tidak dibaca skrip ini).

Pemakaian (dari folder UAS DATMIN MAUDE):
    python kaggle/run_kaggle_aug.py --username mdevian --dry-run
    python kaggle/run_kaggle_aug.py --username mdevian
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KDIR = ROOT / "kaggle"
BUILD = KDIR / "_build_aug"
OUT = ROOT / "outputs" / "cache_aug"
FILES = ["aug_backtranslation.csv", "run_info_aug.json", "emb_aug_all-MiniLM-L6-v2.npy",
         "emb_aug_BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext.npy", "emb_aug_Bio_ClinicalBERT.npy",
         "ft_tvt_tanpa_aug.csv", "ft_tvt_aug_de.csv", "ft_tvt_aug_de_fr.csv"]


def sh(cmd, check=False):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    out = (r.stdout or "") + (r.stderr or "")
    if out.strip():
        print(out.strip()[:1500], flush=True)
    if check and r.returncode != 0:
        sys.exit(f"perintah gagal (kode {r.returncode})")
    return r.returncode, out


ap = argparse.ArgumentParser()
ap.add_argument("--username", required=True)
ap.add_argument("--dataset-slug", default="maude-mri-tvt")
ap.add_argument("--kernel-slug", default="maude-mri-tvt-aug-gpu")  # = slug dari judul "MAUDE MRI TVT AUG GPU"
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--hanya-unduh", action="store_true", help="lewati unggah/push; hanya tunggu & unduh keluaran")
ap.add_argument("--maks-menit", type=int, default=240)
a = ap.parse_args()

ds, kn = BUILD / "dataset", BUILD / "kernel"
ref_ds, ref_k = f"{a.username}/{a.dataset_slug}", f"{a.username}/{a.kernel_slug}"
kg = shutil.which("kaggle") or sys.exit("CLI kaggle tidak ditemukan")

if not a.hanya_unduh:
    shutil.rmtree(BUILD, ignore_errors=True); ds.mkdir(parents=True); kn.mkdir(parents=True)
    d = pd.read_csv(ROOT / "data/processed/data_eksperimen.csv", dtype={"mdr_report_key": str})
    sp = pd.read_csv(ROOT / "data/processed/split_tvt.csv", dtype={"mdr_report_key": str})
    d = d.merge(sp, on="mdr_report_key", validate="1:1")
    d[["mdr_report_key", "label", "split", "event_text", "text_tf"]].to_csv(ds / "maude_tvt.csv", index=False, encoding="utf-8")
    json.dump({"title": "MAUDE MRI TVT", "id": ref_ds, "licenses": [{"name": "other"}]},
              open(ds / "dataset-metadata.json", "w"), indent=2)
    shutil.copy(KDIR / "maude_aug_gpu.py", kn / "maude_aug_gpu.py")
    json.dump({"id": ref_k, "title": "MAUDE MRI TVT AUG GPU", "code_file": "maude_aug_gpu.py",
               "language": "python", "kernel_type": "script", "is_private": "true", "enable_gpu": "true",
               "enable_tpu": "false", "enable_internet": "true", "dataset_sources": [ref_ds],
               "competition_sources": [], "kernel_sources": [], "model_sources": []},
              open(kn / "kernel-metadata.json", "w"), indent=2)
    print(f"paket siap: {len(d)} baris -> {ref_ds} (PRIVAT); kernel {ref_k} (PRIVAT, GPU)", flush=True)
    if a.dry_run:
        sys.exit(0)
    code, out = sh([kg, "datasets", "create", "-p", ds])
    if code != 0 or "error" in out.lower():
        if any(s in out.lower() for s in ("already", "409", "exists")):
            sh([kg, "datasets", "version", "-p", ds, "-m", "pembaruan"], check=True)
        else:
            sys.exit("pembuatan dataset gagal")
    for _ in range(40):
        if "ready" in sh([kg, "datasets", "status", ref_ds])[1].lower():
            break
        time.sleep(15)
    sh([kg, "kernels", "push", "-p", kn], check=True)

t0 = time.time()
while True:
    time.sleep(60)
    low = sh([kg, "kernels", "status", ref_k])[1].lower()
    if any(s in low for s in ("traceback", "getaddrinfo", "connectionerror", "timeout")):
        continue  # galat jaringan lokal, bukan kegagalan kernel
    if "complete" in low:
        break
    if any(s in low for s in ("status.error", "status.cancel", "status.fail")):
        sys.exit("kernel gagal; lihat log di halaman kernel Kaggle")
    if time.time() - t0 > a.maks_menit * 60:
        sys.exit("melewati batas waktu menunggu")
OUT.mkdir(parents=True, exist_ok=True)
sh([kg, "kernels", "output", ref_k, "-p", OUT])
miss = [f for f in FILES if not (OUT / f).exists()]
print("HASIL:", "lengkap di " + str(OUT) if not miss else f"TIDAK lengkap: {miss}")
sys.exit(1 if miss else 0)
