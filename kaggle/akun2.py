"""Jalankan skrip run_kaggle*.py atau perintah CLI `kaggle` memakai akun Kaggle KEDUA.
Kredensial akun kedua: C:/Users/<user>/.kaggle2/ berisi `access_token` (atau `access_token.txt`) atau `kaggle.json`.
Akun pertama (~/.kaggle) tidak diubah; env hanya berlaku untuk proses yang diluncurkan dari sini.

Pemakaian (dari folder UAS DATMIN MAUDE):
    python kaggle/akun2.py cek                                # akun terbaca + sisa kuota GPU
    python kaggle/akun2.py run_kaggle_nb15.py --dry-run       # --username diisi otomatis
    python kaggle/akun2.py run_kaggle_nb15.py
    python kaggle/akun2.py kernels list --mine                # perintah CLI kaggle biasa
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

KDIR = Path(__file__).resolve().parent
CFG = Path.home() / ".kaggle2"
AKUN_UTAMA = "mdevian"


def siapkan_env():
    """KAGGLE_CONFIG_DIR saja tidak cukup: CLI membaca ~/.kaggle/access_token (akun pertama) sebelum kaggle.json.
    KAGGLE_API_TOKEN diperiksa paling awal, jadi selalu diisi: path token akun kedua, atau berkas kosong
    (dibaca sebagai "tidak ada token") bila yang tersedia hanya kaggle.json."""
    CFG.mkdir(exist_ok=True)
    token = next((p for p in (CFG / "access_token", CFG / "access_token.txt")
                  if p.is_file() and p.stat().st_size), None)
    if token is None:
        if not (CFG / "kaggle.json").is_file():
            sys.exit(f"Kredensial akun kedua belum ada. Taruh `access_token` atau `kaggle.json` di {CFG}")
        token = CFG / "_tanpa_token"
        token.write_text("")
    env = {k: v for k, v in os.environ.items() if k not in ("KAGGLE_USERNAME", "KAGGLE_KEY")}
    env.update(KAGGLE_CONFIG_DIR=str(CFG), KAGGLE_API_TOKEN=str(token), PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    return env


def baca_username(kg, env):
    r = subprocess.run([kg, "config", "view"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    m = re.search(r"^- username: (\S+)", r.stdout or "", re.M)
    if not m or m.group(1) == "None":
        sys.exit("Akun kedua tidak terbaca (token salah/kedaluwarsa, atau jaringan putus).")
    if m.group(1).lower() == AKUN_UTAMA:
        sys.exit(f"DIBATALKAN: kredensial di {CFG} milik akun pertama ({AKUN_UTAMA}), bukan akun kedua.")
    return m.group(1)


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        sys.exit(__doc__)
    kg = shutil.which("kaggle") or sys.exit("CLI kaggle tidak ditemukan")
    env = siapkan_env()
    user = baca_username(kg, env)
    print(f"[akun kedua: {user}]", flush=True)
    if args[0] == "cek":
        cmd = [kg, "quota"]
    elif args[0].endswith(".py"):
        skrip = KDIR / Path(args[0]).name
        if not skrip.is_file():
            sys.exit(f"skrip tidak ada: {skrip}")
        if any(x.startswith("--user") for x in args[1:]):
            sys.exit("jangan isi --username; diisi otomatis dari akun kedua")
        cmd = [sys.executable, str(skrip), "--username", user, *args[1:]]
    else:
        cmd = [kg, *args]
    sys.exit(subprocess.run(cmd, env=env).returncode)


if __name__ == "__main__":
    main()
