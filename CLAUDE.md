# Visroom: Claude için notlar

Kullanıcı Türkçe yazar; cevaplar, kod yorumları ve kullanıcıya dönük metinler Türkçe olsun. Kod tanımlayıcıları İngilizce.

## Kısıtlar (kullanıcının kararları)
- **Her şey yerel.** Fotoğraflar, ses ve videolar bulut API'lerine gönderilmez. LLM de yerel (Ollama).
- **GPU: RTX 4060, 8 GB VRAM.** Modeller aynı anda bellekte tutulmaz: tek GPU worker işleri sırayla yapar,
  iş bitince `Vision.unload()` çağrılır, Ollama `OLLAMA_KEEP_ALIVE=2m` ile modeli boşaltır.
  Yeni model eklerken VRAM bütçesini hesapla (YOLOE-26s ~1 GB, DINOv2-small + Depth-Anything-small ~1 GB, LLM 3-4B Q4 ~3 GB).
- Önce web, sonra mobil. Python ağırlıklı.

## Yapı
- `backend/app/main.py`: FastAPI uç noktaları.
- `backend/app/models.py`: SQLAlchemy şeması (Room, Anchor, Item, ItemReference, Stack, Observation, Sighting).
  Şema henüz `create_all` ile kuruluyor; oturunca Alembic'e geçilecek.
- `backend/app/spatial.py`: konum ilişkisi kuralları (saf Python, testli). Geometri eşikleri burada.
- `backend/app/textmatch.py`: Türkçe ad eşleştirme (ekler, ünsüz yumuşaması) ve "üstünde / en alt rafta" ayrıştırma.
- `backend/app/whereabouts.py`: son görüldü / en sık görüldü sorguları ve LLM'e giden olgu metni.
- `backend/app/llm.py`: önce veritabanından olguları getir, sonra küçük yerel LLM'e cümle kurdur. LLM olguda olmayanı uydurmamalı.
- `backend/app/worker/`: GPU işleri (`vision.py` modeller, `pipeline.py` akış, `matching.py` eşleştirme).
- `web/index.html`: tek dosyalık arayüz, FastAPI `/` adresinden sunar.

## Komutlar
```bash
cd backend && pip install -e ".[dev]" && pytest     # GPU'suz testler
docker compose up -d --build                        # tüm sistem
```

## Kurallar
- Geometri ve metin mantığını saf fonksiyonlarda tut, test yaz. GPU kodunu ince tut.
- Yığın sırası: `position` 1 = en üst. Raf katı: 1 = en alt.
- Emin olunmayan tespitleri kaydetme (ör. yığın kitap sayısı tutmuyorsa). Yanlış konum, hiç konum olmamasından kötü.

## Yol haritası
README.md'deki "Yol haritası" bölümüne bak ve aşama bitince işaretle.
