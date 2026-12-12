"""Verifikasi referensi lewat Crossref (hanya judul/DOI paper yang dikirim). Simpan metadata ke ref_meta.json."""
import json, sys, time, requests
sys.stdout.reconfigure(encoding="utf-8")
H = {"User-Agent": "paper-reference-check/1.0"}
DOI = {
    "lalani2021": "10.1001/jamainternmed.2021.3942", "li2024": "10.3389/fncom.2024.1476164",
    "li2026": "10.1038/s41746-026-02353-7", "lee2026": "10.1186/s40543-026-00559-8",
    "wang2024": "10.3233/SHTI231036", "agarwal2026": "10.18653/v1/2026.acl-long.2148",
    "wangmagrabi2025": "10.1136/bmjhci-2024-101146", "chen2023": "10.1177/21695067231193645",
    "gu2022": "10.1145/3458754", "lewis2020": "10.18653/v1/2020.acl-main.703",
    "kapoor2023": "10.1016/j.patter.2023.100804", "lee2022": "10.18653/v1/2022.acl-long.577",
    "henning2023": "10.18653/v1/2023.eacl-main.38", "bischl2023": "10.1002/widm.1484",
    "rainio2024": "10.1038/s41598-024-56706-x", "northcutt2021": "10.1613/jair.1.12125",
    "mujahid2024": "10.1186/s40537-024-00943-4", "percha2021": "10.1093/jamia/ocab243",
    "prabhakar2021": "10.1155/2021/9425655",
}
Q = {
    "lundberg2017": "A Unified Approach to Interpreting Model Predictions Lundberg Lee",
    "siino2024": "Is text preprocessing still worth the time? A comparative survey on the influence of popular preprocessing methods on Transformers and traditional classifiers",
    "taha2024": "Text classification: A review, empirical, and experimental evaluation Taha",
    "li2022tc": "A Survey on Text Classification: From Traditional to Deep Learning",
    "opitz2024": "A Closer Look at Classification Evaluation Metrics and a Critical Reflection of Common Evaluation Practice",
    "mosbach2021": "On the Stability of Fine-tuning BERT: Misconceptions, Explanations, and Strong Baselines",
    "song2022": "Learning From Noisy Labels With Deep Neural Networks: A Survey",
    "plank2022": "The Problem of Human Label Variation: On Ground Truth in Data, Modeling and Evaluation",
    "sogaard2021": "We Need To Talk About Random Splits Sogaard",
    "kalyan2022": "AMMU: A survey of transformer-based biomedical pretrained language models",
    "mosca2022": "SHAP-Based Explanation Methods: A Review for NLP Interpretability",
    "delfino2019": "MRI-related FDA adverse event reports: A 10-yr review",
    "ensign2017": "A primer to the structure, content and linkage of the FDA's Manufacturer and User Facility Device Experience (MAUDE) files",
}
meta = {}
def show(k, it):
    a = it.get("author", [{}])[0]
    yr = it.get("issued", {}).get("date-parts", [[None]])[0][0]
    print(f"{k:16} {yr} | {a.get('family','?')} | {(it.get('title') or ['?'])[0][:90]} | {(it.get('container-title') or [''])[0][:40]} | {it['DOI']}")
for k, d in DOI.items():
    r = requests.get(f"https://api.crossref.org/works/{d}", headers=H, timeout=30)
    if r.status_code != 200:
        print(k, "TIDAK DITEMUKAN", d); continue
    it = r.json()["message"]; meta[k] = it; show(k, it); time.sleep(0.2)
print("----")
for k, q in Q.items():
    r = requests.get("https://api.crossref.org/works", params={"query.bibliographic": q, "rows": 3}, headers=H, timeout=30).json()
    for j, it in enumerate(r["message"]["items"]):
        show(f"{k}#{j}", it); meta[f"{k}#{j}"] = it
    print(); time.sleep(0.3)
json.dump(meta, open("ref_meta.json", "w", encoding="utf-8"), ensure_ascii=False)
