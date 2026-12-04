#!/usr/bin/env python
# Audit referensi: (1) verifikasi ulang SEMUA DOI ke Crossref/DataCite (judul+tahun), (2) silang sitasi-dalam-teks vs daftar pustaka.
import re, json, urllib.request, urllib.parse, difflib, os, sys, time
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
md = open(os.path.join(ROOT, "manuskrip", "manuskrip-lengkap.md"), encoding="utf-8").read()
body, refs = md.split("## References", 1)
entries = [re.sub(r"^\d+\.\s+", "", l).strip() for l in refs.split("\n") if re.match(r"^\d+\.\s+", l)]
print("entri referensi:", len(entries))

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "scopus-audit/1.0 (mailto:noor.siregar@gmail.com)"})
    return json.loads(urllib.request.urlopen(req, timeout=25).read().decode("utf-8"))

res = []
for e in entries:
    m = re.search(r"https://doi\.org/(\S+)", e); doi = m.group(1).rstrip(".") if m else None
    title_in = re.sub(r"\*|\[.*?\]", "", re.sub(r"https://doi\.org/\S+", "", e))
    status, tt, yr = "?", "", ""
    try:
        if doi and doi.lower().startswith("10.24432") or (doi and doi.lower().startswith("10.48550")):
            j = get("https://api.datacite.org/dois/" + urllib.parse.quote(doi.lower()))["data"]["attributes"]
            tt = (j["titles"][0]["title"]); yr = str(j.get("publicationYear"))
        else:
            j = get("https://api.crossref.org/works/" + urllib.parse.quote(doi))["message"]
            tt = (j.get("title") or [""])[0]
            yr = str((j.get("issued", {}).get("date-parts") or [[None]])[0][0])
        ratio = difflib.SequenceMatcher(None, tt.lower(), title_in.lower()).find_longest_match(0, len(tt), 0, len(title_in)).size / max(1, len(tt))
        status = "OK" if ratio > 0.55 else "CEK-JUDUL"
    except Exception as ex:
        status = "GAGAL:" + str(ex)[:40]
    res.append((doi, status, yr, tt[:70]))
    time.sleep(0.15)
bad = [r for r in res if r[1] != "OK"]
print("DOI OK: %d/%d" % (len(res) - len(bad), len(res)))
for r in bad: print("  PERIKSA:", r)

# silang sitasi
cites = set()
for m in re.finditer(r"\(([^()]*?\d{4}[a-z]?[^()]*?)\)", body):
    for part in m.group(1).split(";"):
        mm = re.match(r"\s*(?:e\.g\.,\s*)?([A-ZÀ-Ý][A-Za-zÀ-ÿ'’\-]+)(?:\s*(?:&|and)\s*([A-Z][A-Za-zÀ-ÿ'’\-]+))?(?:\s+et al\.)?,?\s*((?:\d{4}[a-z]?)(?:,\s*\d{4}[a-z]?)*)", part)
        if mm:
            for y in re.findall(r"\d{4}", mm.group(3)): cites.add((mm.group(1), y))
for m in re.finditer(r"([A-ZÀ-Ý][A-Za-zÀ-ÿ'’\-]+)(?:\s*(?:&|and)\s*[A-Z][A-Za-zÀ-ÿ'’\-]+)?(?:\s+et al\.)?\s*\((\d{4}[a-z]?(?:,\s*\d{4}[a-z]?)*)\)", body):
    for y in re.findall(r"\d{4}", m.group(2)): cites.add((m.group(1), y))
refkeys = set()
for e in entries:
    mm = re.match(r"\*?([A-ZÀ-Ý][A-Za-zÀ-ÿ'’\-]+)", e)
    ym = re.search(r"\((\d{4})\)", e)
    if mm and ym: refkeys.add((mm.group(1), ym.group(1)))
nores = sorted(c for c in cites if c not in refkeys and c[0] not in {"Table", "Section", "Figure", "RQ", "Taiwanese", "Polish", "German", "Source", "Statlog", "Class"})
unused = sorted(k for k in refkeys if k not in cites)
print("\nSitasi dalam teks TANPA entri pustaka:", nores)
print("Entri pustaka TAK dikutip di teks:", unused)
json.dump({"doi": res, "sitasi_tanpa_entri": nores, "entri_tak_dikutip": unused}, open(os.path.join(ROOT, "hasil", "audit_referensi.json"), "w"), indent=1, ensure_ascii=False)
