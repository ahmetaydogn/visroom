"""Uçtan uca deneme: oda + çapalar + eşyalar kaydet, örnek fotoğrafları yükle, sonuçları yazdır.

Kullanım (proje kökünden):  python scripts/deneme.py data/ornek/*.webp

Veritabanını sıfırlamak (tüm kayıtları siler; modeller kalır):
    docker compose stop api worker db
    docker compose rm -f db
    docker volume rm visroom_pgdata        # yalnızca veritabanı volume'u
    docker compose up -d                   # api açılışta tabloları yeniden kurar
`docker compose down -v` KULLANMAYIN: veritabanıyla birlikte `models` (YOLOE, DINOv2, Depth Anything) ve
`ollama` (LLM + VLM) volume'larını, yani ~10 GB model önbelleğini de siler. Sadece durdurmak için: docker compose stop
"""

import sys
import time

import httpx

API = "http://localhost:8000"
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


def setup(c: httpx.Client) -> int:
    rooms = {r["name"]: r["id"] for r in c.get("/rooms").json()}
    if ROOM in rooms:
        return rooms[ROOM]
    room_id = c.post("/rooms", json={"name": ROOM}).json()["id"]
    for name, prompt, shelves in ANCHORS:
        c.post(f"/rooms/{room_id}/anchors", json={"name": name, "detector_prompt": prompt, "shelf_levels": shelves})
    for name, prompt in ITEMS:
        c.post("/items", data={"name": name, "detector_prompt": prompt})
    return room_id


def main(paths: list[str]) -> None:
    with httpx.Client(base_url=API, timeout=60) as c:
        room_id = setup(c)
        for path in paths:
            with open(path, "rb") as f:
                obs = c.post("/observations", data={"room_id": room_id}, files={"image": (path, f)}).json()
            t0 = time.time()
            while obs["status"] == "queued":
                time.sleep(2)
                obs = c.get(f"/observations/{obs['id']}").json()
            print(f"\n=== {path}  gözlem {obs['id']}: {obs['status']} ({time.time() - t0:.0f} sn)")
            if obs["error"]:
                print("  HATA:", obs["error"])
            for s in c.get(f"/observations/{obs['id']}/sightings").json():
                print(f"  {s['item']:<16} {s['text']:<45} güven {s['confidence']}")


if __name__ == "__main__":
    main(sys.argv[1:])
