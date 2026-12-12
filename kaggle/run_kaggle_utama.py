"""Jalankan notebooks/klasifikasi_maude_mri.ipynb di Kaggle (dataset dan notebook PRIVAT, GPU T4), lalu unduh hasilnya
ke outputs/utama/. Dipakai lewat akun kedua (username terisi otomatis):

    py -3.11 kaggle/akun2.py run_kaggle_utama.py --dry-run
    py -3.11 kaggle/akun2.py run_kaggle_utama.py
    py -3.11 kaggle/akun2.py run_kaggle_utama.py --hanya-unduh

Bobot BART (model_bart/, ±800 MB) tidak ikut diunduh; tetap tersimpan sebagai keluaran notebook di Kaggle.
Bila run gagal di tengah, folder outputs/utama/simpanan ikut diunggah pada run berikutnya sehingga model yang sudah
selesai tidak dilatih ulang.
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
BUILD = ROOT / "kaggle" / "_build_utama"
OUT = ROOT / "outputs" / "utama"
NB = ROOT / "notebooks" / "klasifikasi_maude_mri.ipynb"
POLA = r"^(?!.*model_bart).*"
WAJIB = ["info_run.json", "tabel/perbandingan_model.csv", "prediksi/uji_BART_fine_tune.csv", "gambar/contoh_kasus.png"]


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
ap.add_argument("--dataset-slug", default="maude-mri-lnh")
ap.add_argument("--kernel-slug", default="klasifikasi-maude-mri")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--hanya-unduh", action="store_true")
ap.add_argument("--maks-menit", type=int, default=600)
a = ap.parse_args()

ds, kn = BUILD / "dataset", BUILD / "kernel"
ref_ds, ref_k = f"{a.username}/{a.dataset_slug}", f"{a.username}/{a.kernel_slug}"
kg = shutil.which("kaggle") or sys.exit("CLI kaggle tidak ditemukan")


def unduh():
    OUT.mkdir(parents=True, exist_ok=True)
    sh([kg, "kernels", "output", ref_k, "-p", OUT, "-o", "--page-size", "200", "--file-pattern", POLA])


if not a.hanya_unduh:
    shutil.rmtree(BUILD, ignore_errors=True)
    ds.mkdir(parents=True)
    kn.mkdir(parents=True)
    shutil.copy(ROOT / "data/raw/maude_mri_LNH.csv", ds)
    d = pd.read_csv(ROOT / "data/processed/data_nb13.csv", dtype=str)[["mdr_report_key", "grup", "split", "fold"]]
    d.to_csv(ds / "pembagian_data.csv", index=False)
    for f in (ROOT / "excel/terisi").glob("*_terisi.xlsx"):
        shutil.copy(f, ds)
    for f in (OUT / "simpanan").glob("*.npz"):
        shutil.copy(f, ds)
    json.dump({"title": "MAUDE MRI LNH", "id": ref_ds, "licenses": [{"name": "other"}]},
              open(ds / "dataset-metadata.json", "w"), indent=2)
    shutil.copy(NB, kn / NB.name)
    json.dump({"id": ref_k, "title": "Klasifikasi MAUDE MRI", "code_file": NB.name, "language": "python",
               "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
               "enable_internet": "true", "dataset_sources": [ref_ds], "competition_sources": [],
               "kernel_sources": [], "model_sources": []}, open(kn / "kernel-metadata.json", "w"), indent=2)
    print("dataset:", sorted(f.name for f in ds.iterdir()), "->", ref_ds, "(PRIVAT); notebook", ref_k, "(PRIVAT)", flush=True)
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
    code, out = sh([kg, "kernels", "push", "-p", kn, "--accelerator", "NvidiaTeslaT4"], check=True)
    if "error" in out.lower():
        sys.exit("push notebook gagal")

t0, gagal = time.time(), 0
while True:
    time.sleep(90)
    low = sh([kg, "kernels", "status", ref_k])[1].lower()
    if any(s in low for s in ("traceback", "getaddrinfo", "connectionerror", "timeout")):
        continue
    if "complete" in low:
        break
    gagal = gagal + 1 if any(s in low for s in ("status.error", "status.cancel", "status.fail")) else 0
    if gagal >= 3:
        unduh()
        sys.exit("notebook gagal; log dan hasil sementara di " + str(OUT))
    if time.time() - t0 > a.maks_menit * 60:
        sys.exit("melewati batas waktu menunggu")
unduh()
kurang = [f for f in WAJIB if not (OUT / f).exists()]
print("HASIL:", "lengkap di " + str(OUT) if not kurang else f"TIDAK lengkap: {kurang}")
sys.exit(1 if kurang else 0)
