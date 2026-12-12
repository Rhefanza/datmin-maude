import io, sys
p = sys.argv[1]
s = io.open(p, encoding="utf-8").read()
R = [("medical Device adverse", "medical device adverse"), ("Domain-Specific language", "Domain-specific language"),
     ("bert-BiLSTM", "Bert-BiLSTM"), ("(MAUDE) Files.", "(MAUDE) files."),
     ("incidents: an analysis", "incidents: An analysis"), ("patient safety: classifying", "patient safety: Classifying"),
     ("imbalanced datasets: an investigation", "imbalanced datasets: An investigation"),
     ("*Studies in Health Technology and Informatics*. https", "*Studies in Health Technology and Informatics*, *310*, 604–608. https"),
     ("*JAMA Internal Medicine*, *181*(9), 1217.", "*JAMA Internal Medicine*, *181*(9), 1217–1223.")]
for a, b in R:
    assert a in s, a
    s = s.replace(a, b)
s = s.replace("dicek 13 Des 2026), lalu dibekukan.",
              "dicek 13 Des 2026), lalu dibekukan dan dirapikan manual\n(sentence case, volume/halaman SHTI dan JAMA dari OpenAlex). "
              "Pembangkitnya: alat/gen_refs.py; jangan jalankan ulang\ntanpa menerapkan ulang perbaikan manual (alat/fix_refs.py).")
io.open(p, "w", encoding="utf-8").write(s)
print("ok")
