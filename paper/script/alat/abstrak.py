import sys, requests, time, json
sys.stdout.reconfigure(encoding="utf-8")
DOI = sys.argv[1:]
out = {}
for d in DOI:
    r = requests.get(f"https://api.openalex.org/works/doi:{d}", timeout=30)
    if r.status_code != 200:
        print(d, "tidak ada", r.status_code); continue
    j = r.json(); inv = j.get("abstract_inverted_index") or {}
    kata = sorted(((p, w) for w, ps in inv.items() for p in ps))
    ab = " ".join(w for _, w in kata)
    out[d] = ab
    print("==", d, "|", j.get("title"), "\n", ab[:1800], "\n")
    time.sleep(0.2)
json.dump(out, open("abstrak.json", "a", encoding="utf-8"), ensure_ascii=False)
