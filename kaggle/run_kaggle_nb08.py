"""[NOTEBOOK 08] Unggah data mentah sebagai dataset PRIVAT, push notebooks/08_eksperimen_lengkap.ipynb sebagai
kernel notebook PRIVAT (GPU, internet untuk mengunduh model Hugging Face), tunggu, lalu unduh keluaran ke outputs/nb08/.
Kredensial dipakai sendiri oleh CLI `kaggle` (isi token tidak dibaca skrip ini).

Pemakaian (dari folder UAS DATMIN MAUDE):
    python scripts/build_nb08.py
    python kaggle/run_kaggle_nb08.py --username mdevian --dry-run
    python kaggle/run_kaggle_nb08.py --username mdevian
    python kaggle/run_kaggle_nb08.py --username mdevian --hanya-unduh     # kernel sudah jalan, tinggal tunggu & unduh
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
BUILD = ROOT / "kaggle" / "_build_nb08"
OUT = ROOT / "outputs" / "nb08"
NB = "08_eksperimen_lengkap.ipynb"
WAJIB = ["run_info.json", "tables/13_semua_run.csv", "tables/15_prediksi_salah.csv", "figures/14_confusion_matrix_terbaik.png"]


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
ap.add_argument("--dataset-slug", default="maude-mri-lnh-mentah")
ap.add_argument("--kernel-slug", default="maude-mri-nb08-eksperimen-lengkap")  # = slug dari judul kernel
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--hanya-unduh", action="store_true")
ap.add_argument("--maks-menit", type=int, default=600)
a = ap.parse_args()

ds, kn = BUILD / "dataset", BUILD / "kernel"
ref_ds, ref_k = f"{a.username}/{a.dataset_slug}", f"{a.username}/{a.kernel_slug}"
kg = shutil.which("kaggle") or sys.exit("CLI kaggle tidak ditemukan")

if not a.hanya_unduh:
    shutil.rmtree(BUILD, ignore_errors=True); ds.mkdir(parents=True); kn.mkdir(parents=True)
    kol = ["mdr_report_key", "date_received", "event_type", "manufacturer", "event_text"]
    d = pd.read_csv(ROOT / "data/raw/maude_mri_LNH.csv", keep_default_na=False, dtype=str)[kol]
    d.to_csv(ds / "maude_mri_LNH.csv", index=False, encoding="utf-8")
    json.dump({"title": "MAUDE MRI LNH mentah", "id": ref_ds, "licenses": [{"name": "other"}]},
              open(ds / "dataset-metadata.json", "w"), indent=2)
    shutil.copy(ROOT / "notebooks" / NB, kn / NB)
    json.dump({"id": ref_k, "title": "MAUDE MRI NB08 Eksperimen Lengkap", "code_file": NB,
               "language": "python", "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true",
               "enable_tpu": "false", "enable_internet": "true", "dataset_sources": [ref_ds],
               "competition_sources": [], "kernel_sources": [], "model_sources": []},
              open(kn / "kernel-metadata.json", "w"), indent=2)
    print(f"paket siap: {len(d)} baris mentah -> {ref_ds} (PRIVAT); kernel {ref_k} (PRIVAT, GPU)", flush=True)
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

t0, gagal_beruntun = time.time(), 0
while True:
    time.sleep(90)
    low = sh([kg, "kernels", "status", ref_k])[1].lower()
    if any(s in low for s in ("traceback", "getaddrinfo", "connectionerror", "timeout")):
        continue  # galat jaringan lokal, bukan kegagalan kernel
    if "complete" in low:
        break
    # 23 Nov 2026: status CANCEL_ACKNOWLEDGED sempat muncul sesaat lalu kernel tetap RUNNING,
    # jadi status gagal/batal baru dianggap final bila terbaca 3 kali berturut-turut
    gagal_beruntun = gagal_beruntun + 1 if any(s in low for s in ("status.error", "status.cancel", "status.fail")) else 0
    if gagal_beruntun >= 3:
        OUT.mkdir(parents=True, exist_ok=True)
        sh([kg, "kernels", "output", ref_k, "-p", OUT])  # log tetap diunduh untuk diagnosis
        sys.exit("kernel gagal; log di " + str(OUT))
    if time.time() - t0 > a.maks_menit * 60:
        sys.exit("melewati batas waktu menunggu")
OUT.mkdir(parents=True, exist_ok=True)
sh([kg, "kernels", "output", ref_k, "-p", OUT])
miss = [f for f in WAJIB if not (OUT / f).exists()]
print("HASIL:", "lengkap di " + str(OUT) if not miss else f"TIDAK lengkap: {miss}")
sys.exit(1 if miss else 0)
