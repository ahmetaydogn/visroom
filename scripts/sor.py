"""Visroom'a soru sor.  Kullanım:  python scripts/sor.py "Termosum nerede?" ["başka soru" ...]"""

import sys
import time

import httpx

for q in sys.argv[1:]:
    t0 = time.time()
    d = httpx.post("http://localhost:8000/ask", json={"question": q}, timeout=180).json()
    print(f"--- {q}  ({time.time() - t0:.1f} sn)\nCEVAP: {d['answer']}\nOLGU : {d['facts'] or '-'}\n")
