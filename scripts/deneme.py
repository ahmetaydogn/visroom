"""Uçtan uca deneme: oda + çapalar + eşyalar kaydet, örnek fotoğrafları yükle, sonuçları yazdır.

Kullanım (proje kökünden):  python scripts/deneme.py data/ornek/*.webp
Joker karakterleri betik kendisi açar, PowerShell'de de aynı komut çalışır.

Veritabanını sıfırlamak (tüm kayıtları siler; modeller kalır):
    docker compose stop api worker db
    docker compose rm -f db
    docker volume rm visroom_pgdata        # yalnızca veritabanı volume'u
    docker compose up -d                   # api açılışta tabloları yeniden kurar
`docker compose down -v` KULLANMAYIN: veritabanıyla birlikte `models` (YOLOE, DINOv2, Depth Anything) ve
`ollama` (LLM + VLM) volume'larını, yani ~10 GB model önbelleğini de siler. Sadece durdurmak için: docker compose stop
"""

import glob
import sys
import time
from pathlib import Path

import httpx

API = "http://localhost:8000"
POLL_INTERVAL = 2.0
POLL_TIMEOUT = 960.0  # sn: worker'ın iş süresi sınırından (900) uzun, önce worker'ın kendi hatası görünsün
ROOM = "yatak odası"
ANCHORS = [  # (Türkçe ad, YOLOE istemi, raf sayısı)
    ("çalışma masası", "desk", None),
    ("sandalye", "chair", None),
    ("kitaplık", "bookshelf", 5),
    ("sehpa", "stool", None),  # "side table" hiç tutmadı, "stool" 0.74-0.92
    ("yatak", "bed", None),
]
ITEMS = [  # (Türkçe ad, YOLOE istemi)
    ("kulaklık", "headphones"),
    ("oyun kumandası", "game controller"),
    ("cüzdan", "wallet"),
    ("kol saati", "wristwatch"),
    ("laptop", "laptop"),
]


def checked(response: httpx.Response):
    """Yanıtın JSON gövdesi. HTTP hatasında API'nin açıklamasını yazdırıp dur."""
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as e:
        sys.exit(f"HATA: {e.request.method} {e.request.url.path} isteği {e.response.status_code} döndürdü: {e.response.text}")
    return response.json()


def expand_paths(args: list[str]) -> list[str]:
    """Joker karakterleri aç (Windows PowerShell açmaz). Adında köşeli ayraç olan gerçek dosya olduğu gibi kalır."""
    paths: list[str] = []
    for arg in args:
        found = [arg] if Path(arg).is_file() else sorted(p for p in glob.glob(arg) if Path(p).is_file())
        if not found:
            sys.exit(f"HATA: dosya bulunamadı: {arg}")
        paths.extend(found)
    return list(dict.fromkeys(paths))


def setup(c: httpx.Client) -> int:
    rooms = {r["name"]: r["id"] for r in checked(c.get("/rooms"))}
    if ROOM in rooms:
        return rooms[ROOM]
    room_id = checked(c.post("/rooms", json={"name": ROOM}))["id"]
    for name, prompt, shelves in ANCHORS:
        checked(c.post(
            f"/rooms/{room_id}/anchors", json={"name": name, "detector_prompt": prompt, "shelf_levels": shelves},
        ))
    for name, prompt in ITEMS:
        checked(c.post("/items", data={"name": name, "detector_prompt": prompt}))
    return room_id


def wait_for(c: httpx.Client, obs: dict) -> dict:
    """Gözlem işlenene kadar bekle. Worker kapalıysa sonsuza kadar değil."""
    deadline = time.monotonic() + POLL_TIMEOUT
    while obs["status"] in ("queued", "processing"):
        if time.monotonic() >= deadline:
            sys.exit(f"HATA: gözlem {obs['id']} {POLL_TIMEOUT:.0f} sn içinde işlenmedi. "
                     "Tarama arka planda sürebilir. Worker çalışıyor mu? Bakmak için: docker compose logs worker")
        time.sleep(POLL_INTERVAL)
        obs = checked(c.get(f"/observations/{obs['id']}"))
    return obs


def main(args: list[str]) -> None:
    paths = expand_paths(args)
    try:
        with httpx.Client(base_url=API, timeout=60) as c:
            room_id = setup(c)
            for path in paths:
                with open(path, "rb") as f:
                    obs = checked(c.post("/observations", data={"room_id": room_id}, files={"image": (path, f)}))
                t0 = time.monotonic()
                obs = wait_for(c, obs)
                print(f"\n=== {path}  gözlem {obs['id']}: {obs['status']} ({time.monotonic() - t0:.0f} sn)")
                if obs["error"]:
                    print("  HATA:", obs["error"])
                for s in checked(c.get(f"/observations/{obs['id']}/sightings")):
                    print(f"  {s['item']:<16} {s['text']:<45} güven {s['confidence']}")
    except httpx.TransportError as e:
        sys.exit(f"HATA: {API} adresine ulaşılamadı ({type(e).__name__}). Sistem çalışıyor mu? docker compose up -d")


if __name__ == "__main__":
    main(sys.argv[1:])
