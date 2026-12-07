#!/usr/bin/env python
# Jalankan ULANG seluruh eksperimen dari awal, simpan stdout tiap skrip ke hasil/logs/ (jejak mesin),
# lalu bandingkan keluaran dengan cadangan (uji reprodusibilitas).
import subprocess, sys, os, time, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); LOG = os.path.join(ROOT, "hasil", "logs")
os.makedirs(LOG, exist_ok=True)
ORDER = ["audit_uci.py", "baseline_A.py", "eksperimen_A_fase2.py", "eksperimen_A_fase3.py", "eksperimen_A_fase4.py",
         "eksperimen_A_fase5.py", "eksperimen_A_fase6.py", "eksperimen_A_fase7.py", "eksperimen_A_fase8.py",
         "eksperimen_A_fase9.py", "eksperimen_A_fase10.py", "eksperimen_A_fase11.py", "eksperimen_A_fase12.py",
         "eksperimen_A_fase13.py", "eksperimen_A_fase14.py", "eksperimen_A_fase15.py", "eksperimen_A_fase16.py"]
# Setelan shift kedua (SBA 7(a)) — hanya dijalankan bila berkas data sudah diunduh (lihat data/README.md)
SBA_FILE = os.path.join(ROOT, "data", "sba", "FOIA_7a_FY2000_FY2009_asof_260930.csv")
if os.path.exists(SBA_FILE):
    ORDER += ["eksperimen_A_fase17_sba.py", "eksperimen_A_fase17b_sensitivitas.py", "figur_sba.py"]
else:
    print("[lewati] data SBA tidak ada; fase 17/17b/figur_sba tidak dijalankan (lihat data/README.md)")
status = {}
for s in ORDER:
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(HERE, s)], capture_output=True, text=True, cwd=ROOT)
    open(os.path.join(LOG, s.replace(".py", ".log")), "w", encoding="utf-8").write(r.stdout + ("\n[STDERR]\n" + r.stderr if r.stderr.strip() else ""))
    status[s] = {"exit": r.returncode, "detik": round(time.time() - t0, 1)}
    print(f"{s:34s} exit={r.returncode} {status[s]['detik']}s", flush=True)
json.dump(status, open(os.path.join(LOG, "_status.json"), "w"), indent=1)
