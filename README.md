# Visroom

Oda fotoğraflarından önemli eşyaları tanıyıp **en son nerede** ve **en sık nerede** görüldüklerini kaydeden,
sonra "termosum nerede?" sorusuna doğal Türkçe cevap veren yerel bir sistem.

> Her şey senin bilgisayarında çalışır. Fotoğraflar hiçbir bulut servisine gönderilmez.
> Hedef donanım: RTX 4060 (8 GB VRAM).

## Nasıl çalışır

```
fotoğraf ─► API (FastAPI) ─► kuyruk (Redis/RQ) ─► GPU worker
                                                   │ 1. YOLOE-26: çapalar (masa, koltuk, kitaplık) + eşyalar
                                                   │ 2. Depth Anything V2: göreli derinlik (önde/arkada)
                                                   │ 3. DINOv2: "benim termosum" eşleştirmesi (pgvector)
                                                   │ 4. spatial.py: üstünde (maske + masa düzlemi + destek zinciri)
                                                   │    / altında / yanında / N. rafta / yığında kaçıncı
                                                   │ 5. Qwen3-VL 4B (Ollama, yerel): geometri "üstünde" diyemediyse
                                                   │    ve eşya çapayla örtüşüyorsa evet/hayır sorusu (VLM yedeği)
                                                   │ Modeller sırayla yüklenip boşaltılır; Redis GPU kilidi
                                                   │ worker ile /ask'in aynı anda GPU kullanmasını önler (8 GB VRAM).
                                                   ▼
                                         PostgreSQL: sightings tablosu
                                                   ▼
soru ─► textmatch (eşya adını bul) ─► whereabouts (son / en sık) ─► yerel LLM (Ollama) ─► cevap
```

Temel kavramlar:

| Kavram | Örnek | Açıklama |
|---|---|---|
| Oda | çalışma odası | |
| Çapa (anchor) | çalışma masası (`desk`), kitaplık (`bookshelf`, 5 raf) | Konumların anlatıldığı sabit eşyalar. Her oda için bir kez tanımlanır. |
| Eşya (item) | termos (`thermos`) | Takip edilen eşya. Referans fotoğrafı varsa aynı türden başka eşyalardan ayırt edilir. |
| Yığın (stack) | 1. Oblomov, 2. Devlet, ... | Kitap yığını. 1 = en üstteki. |
| Görülme (sighting) | termos, masa, üstünde, 14:05 | Her fotoğraf veya elle bildirim bir kayıt ekler. |

## Çalıştırma

Gereksinimler: Docker, NVIDIA sürücüsü ve [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
cp .env.example .env
docker compose up -d --build
docker compose exec ollama ollama pull qwen3:4b-instruct-2507-q4_K_M   # cevap cümlesini kuran yerel LLM (~2.5 GB)
docker compose exec ollama ollama pull qwen3-vl:4b-instruct            # "üstünde mi?" VLM yedeği (~3.3 GB)
```

Web arayüzü: http://localhost:8000 · API belgeleri: http://localhost:8000/docs

Tüm portlar yalnızca `127.0.0.1`'e bağlıdır; sistem yerel ağa açılmaz.
Veritabanını sıfırlarken `docker compose down -v` **kullanmayın**: model önbelleğini (~10 GB) de siler
(güvenli yol için `scripts/deneme.py` başındaki nota bakın).

İlk fotoğrafta YOLOE-26 ağırlıkları ve metin kodlayıcısı, DINOv2 ve Depth Anything modelleri indirilir (bir kez).

### Docker olmadan geliştirme

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,vision]"
pytest                       # GPU ve veritabanı gerektirmeyen testler
uvicorn app.main:app --reload
rq worker visroom            # ayrı terminalde
```

## Örnek akış

```bash
curl -X POST localhost:8000/rooms -H 'Content-Type: application/json' -d '{"name":"çalışma odası"}'
curl -X POST localhost:8000/rooms/1/anchors -H 'Content-Type: application/json' \
     -d '{"name":"çalışma masası","detector_prompt":"desk"}'
curl -X POST localhost:8000/rooms/1/anchors -H 'Content-Type: application/json' \
     -d '{"name":"kitaplık","detector_prompt":"bookshelf","shelf_levels":5}'

# "Bu benim termosum, çalışma masamın üstünde"
curl -X POST localhost:8000/items -F name=termos -F detector_prompt=thermos \
     -F room_id=1 -F 'where=çalışma masamın üstünde' -F image=@termos.jpg

# Kitap yığını (üstten alta)
curl -X POST localhost:8000/stacks -H 'Content-Type: application/json' -d '{"name":"yığın","room_id":1,
  "titles":["Oblomov","Devlet","10 Kişiydiler","Karamazov Kardeşler"],"where":"kitaplığın en alt rafında"}'

# Oda fotoğrafı
curl -X POST localhost:8000/observations -F room_id=1 -F image=@oda.jpg

# Soru
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' -d '{"question":"Karamazov Kardeşler nerede?"}'
```

## Yol haritası

- [x] **Aşama 1, iskelet:** API, şema, elle konum bildirme, kitap yığını, soru cevap, fotoğraf işleme hattı.
- [ ] **Aşama 1, gerçek fotoğraflarla ayar:** 30-50 oda fotoğrafıyla `spatial.py` eşiklerini ve `MATCH_THRESHOLD`'u ayarlamak.
  Ölçüm aracı: `python -m app.degerlendir <klasör> [--vlm]` (etiketli fotoğraflar, DB'ye yazmaz).
  Şu an: oda seti 13/13; 9 farklı masanın yakın çekimleri geometriyle %56, geometri + VLM ile %84 (27/32).
  Dokunulmamış test seti (`data/test1`, başka bir oda, 8 foto, ayar yapılmadan): konum 15/17 (%88); 2 hata da masanın
  hiç tespit edilmediği fotoğrafta (hutch'lı masa önden "shelf" görünüyor). Tespit: mikrofon 0/6 (hiçbir istemle).
- [x] **Aşama 2:** Yerel Qwen3-VL ile raf şeritlerinde ve yığınlarda kayıtlı kitapları sırt yazısından tanımak.
  - `spatial.py` kitaplıkta (`shelf=True`) düzlem aramaz. Örtüşen parçanın ve güncel birleşik maskenin
    ortanca derinlikleri arasındaki fark, görüntünün derinlik aralığının %25'ini aşmıyorsa parçalar birleşir.
    Derinlik veya kullanılabilir maske eksikse kutuların örtüşmesi yeterlidir.
  - Yerel model, katalog başlıklarını görmeden okunaklı sırtları açık OCR ile okur
    (`num_predict=512`, `repeat_penalty=1.2`). Ardından `textmatch.match_spine_titles` Türkçe harfleri
    katlar (örneğin `ş → s`, `ı → i`) ve kayan kelime pencereleriyle yazar veya yayınevi eklenmiş
    başlıkları katalogda arar. Birbirine çok yakın puan alan farklı kitaplar elenir.
  - [x] Raf katını ve yığın sırasını ölçmek. `python -m app.degerlendir_kitaplik /data/kitaplik [--no-draw]`
    komutu `beklenen.json` etiketlerini okur, veritabanına yazmadan `kitaplik_ozet.json` ve çizimleri üretir.
    Beşinci dokunulmamış set `data/test_kitaplik`, Instagram'dan gönderi kimliğine göre `seed=42` ile
    ayrılmış 3 gönderiden 20 fotoğraf içerir. Geliştirme setiyle ortak gönderi yoktur. Yalnızca son
    genelleme ölçümünde kullanılır (bkz. `data/test_kitaplik/_DOKUNMA.txt`).
  - [x] Emin olunmayan "üstünde" ilişkilerinde yerel VLM'e (Qwen3-VL 4B, Ollama) danışmak.
- [ ] **Aşama 3:** Ses: faster-whisper ile "bu benim termosum, masamın üstünde" ve "termosum nerede" sesli komutları.
- [ ] **Aşama 4:** Video: ffmpeg ile anahtar kareler, ByteTrack ile aynı nesneyi tekrar saymamak.
- [ ] **Aşama 5:** Toplanan fotoğraflarla kendi YOLO modelini ince ayar (fine-tune) etmek.
- [ ] **Aşama 6:** Mobil uygulama (aynı API üzerine).
