"""Bangun paper/script/references.py (APA 7) dari metadata Crossref. Hanya DOI yang dikirim ke Crossref."""
import sys, json, time, re, html, requests
sys.stdout.reconfigure(encoding="utf-8")
OUT = sys.argv[1]
H = {"User-Agent": "paper-reference-check/1.0"}
DOI = {
    "lalani2021": "10.1001/jamainternmed.2021.3942", "li2024": "10.3389/fncom.2024.1476164",
    "li2026": "10.1038/s41746-026-02353-7", "lee2026": "10.1186/s40543-026-00559-8",
    "wang2024": "10.3233/SHTI231036", "agarwal2026": "10.18653/v1/2026.acl-long.2148",
    "wangmagrabi2025": "10.1136/bmjhci-2024-101146", "chen2023": "10.1177/21695067231193645",
    "gu2021": "10.1145/3458754", "lewis2020": "10.18653/v1/2020.acl-main.703",
    "kapoor2023": "10.1016/j.patter.2023.100804", "lee2022": "10.18653/v1/2022.acl-long.577",
    "henning2023": "10.18653/v1/2023.eacl-main.38", "bischl2023": "10.1002/widm.1484",
    "rainio2024": "10.1038/s41598-024-56706-x", "northcutt2021": "10.1613/jair.1.12125",
    "mujahid2024": "10.1186/s40537-024-00943-4", "percha2021": "10.1093/jamia/ocab243",
    "prabhakar2021": "10.1155/2021/9425655", "siino2024": "10.1016/j.is.2023.102342",
    "taha2024": "10.1016/j.cosrev.2024.100664", "li2022": "10.1145/3495162",
    "opitz2024": "10.1162/tacl_a_00675", "song2023": "10.1109/tnnls.2022.3152527",
    "plank2022": "10.18653/v1/2022.emnlp-main.731", "sogaard2021": "10.18653/v1/2021.eacl-main.156",
    "kalyan2022": "10.1016/j.jbi.2021.103982", "delfino2019": "10.1002/mp.13768",
    "ensign2017": "10.5334/egems.221", "devlin2019": "10.18653/v1/n19-1423",
    "baker2024": "10.1002/jmrs.800", "tang2023": "10.2463/mrms.rev.2021-0047",
    "madsen2023": "10.1145/3546577", "lyu2024": "10.1162/coli_a_00511",
}
MANUAL = {
    "lundberg2017": ("Lundberg", 2017, "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems 30* (pp. 4765–4774). Curran Associates. https://doi.org/10.48550/arXiv.1705.07874"),
    "shah2023": ("Shah", 2023, "Shah, A., & Aran, S. (2023). A review of magnetic resonance (MR) safety: The essentials to patient safety. *Cureus*, *15*(10), e47345. https://doi.org/10.7759/cureus.47345"),
    "mosbach2021": ("Mosbach", 2021, "Mosbach, M., Andriushchenko, M., & Klakow, D. (2021). On the stability of fine-tuning BERT: Misconceptions, explanations, and strong baselines. In *International Conference on Learning Representations (ICLR 2021)*. https://doi.org/10.48550/arXiv.2006.04884"),
}
def inisial(given):
    parts = re.split(r"([\s-])", given.strip())
    out = ""
    for p in parts:
        if p in (" ", ""): continue
        if p == "-": out = out.rstrip() + "-"; continue
        out += p[0].upper() + ". "
    return out.strip()
def nama(a):
    if "family" not in a: return a.get("name", "")
    return f"{a['family']}, {inisial(a.get('given', ''))}".strip().rstrip(",")
def penulis(auth):
    n = [nama(a) for a in auth]
    if len(n) == 1: return n[0]
    if len(n) <= 20: return ", ".join(n[:-1]) + ", & " + n[-1]
    return ", ".join(n[:19]) + ", . . . " + n[-1]
def bersih(t): return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", t))).replace("\u2010", "-").strip()
TETAP = {"Food", "Drug", "Administration", "Manufacturer", "User", "Facility", "Device", "Experience", "Vinci", "Files", "US"}
def kalimat(t):
    kata = t.split(" "); out = []; awal = True
    for w in kata:
        inti = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", w)
        if awal:
            out.append(w)
        else:
            bag = []
            for i, b in enumerate(w.split("-")):
                ib = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", b)
                if ib and ib not in TETAP and ib[0].isupper() and ib[1:].islower() and len(ib) > 1:
                    b = b.replace(ib, ib.lower(), 1)
                bag.append(b)
            out.append("-".join(bag))
        awal = w.endswith(":") or w.endswith("?")
    return " ".join(out)
REF = {}
for k, d in DOI.items():
    it = requests.get(f"https://api.crossref.org/works/{d}", headers=H, timeout=30).json()["message"]
    yr = (it.get("published-print") or it.get("published-online") or it.get("issued"))["date-parts"][0][0]
    if k in ("gu2021",): yr = it["issued"]["date-parts"][0][0]
    judul = kalimat(bersih(it["title"][0]))
    wadah = bersih((it.get("container-title") or [""])[0])
    vol, iss, hal = it.get("volume"), it.get("issue"), it.get("page") or it.get("article-number")
    au = penulis(it.get("author", []))
    doi = "https://doi.org/" + it["DOI"].lower() if not it["DOI"].startswith("10.1186") else "https://doi.org/" + it["DOI"]
    if it["type"] == "proceedings-article":
        s = f"{au} ({yr}). {judul}. In *{wadah}*" + (f" (pp. {hal.replace('-', '–')})" if hal else "") + f". {doi}"
    else:
        s = f"{au} ({yr}). {judul}. *{wadah}*"
        if vol: s += f", *{vol}*" + (f"({iss})" if iss else "")
        if hal: s += f", {hal.replace('-', '–')}"
        s += f". {doi}"
    first = it["author"][0].get("family", "")
    REF[k] = (first, yr, s, len(it.get("author", [])))
    print(k, "|", s[:200]); time.sleep(0.2)
for k, (f, y, s) in MANUAL.items():
    REF[k] = (f, y, s, {"lundberg2017": 2, "shah2023": 2}.get(k, 3))
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write('"""Daftar pustaka APA 7. Dibangkitkan dari metadata Crossref (DOI dicek 13 Des 2026), lalu dibekukan.\n'
             'Kunci dipakai di content.py sebagai [kunci]. Tanda *...* = miring."""\n\nREFS = {\n')
    for k, (f, y, s, n) in sorted(REF.items(), key=lambda x: (x[1][0].lower(), x[1][1])):
        fh.write(f"    {k!r}: {{'penulis': {f!r}, 'tahun': {y}, 'jumlah_penulis': {n},\n        'apa': {s!r}}},\n")
    fh.write("}\n")
print(len(REF), "referensi ditulis ke", OUT)
