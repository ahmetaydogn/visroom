"""Visroom'a soru sor.  Kullanım:  python scripts/sor.py "Termosum nerede?" ["başka soru" ...]"""

import sys
import time

import httpx

API = "http://localhost:8000"
TIMEOUT = 210.0  # sn: /ask GPU kilidini ve model yüklemesini bekleyebilir, istemci sunucudan önce vazgeçmesin


def ask(question: str) -> dict:
    try:
        response = httpx.post(f"{API}/ask", json={"question": question}, timeout=TIMEOUT)
        response.raise_for_status()
    except httpx.HTTPStatusError as e:
        sys.exit(f"HATA: soru yanıtlanamadı, API {e.response.status_code} döndürdü: {e.response.text}")
    except httpx.TimeoutException:
        sys.exit(f"HATA: API {TIMEOUT:.0f} sn içinde yanıt vermedi.")
    except httpx.TransportError as e:
        sys.exit(f"HATA: {API} adresine ulaşılamadı ({type(e).__name__}). Sistem çalışıyor mu? docker compose up -d")
    return response.json()


def main(questions: list[str]) -> None:
    for q in questions:
        t0 = time.monotonic()
        d = ask(q)
        print(f"--- {q}  ({time.monotonic() - t0:.1f} sn)\nCEVAP: {d['answer']}\nOLGU : {d['facts'] or '-'}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
