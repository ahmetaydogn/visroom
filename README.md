# Visroom

Oda fotoğraflarından ve videolarından önemli eşyaları tanıyıp **en son nerede** ve **en sık nerede** görüldüklerini kaydeden,
sonra "termosum nerede?" sorusuna doğal Türkçe cevap veren yerel bir sistem.

> Varsayılan ayarlarda her şey senin bilgisayarında çalışır. LLM ve VLM için Ollama kullanılır.
> Bulut sağlayıcısını yalnızca paylaşmayı onayladığın veriler için açabilirsin.
> Hedef donanım: RTX 4060 (8 GB VRAM).

## Nasıl çalışır

```
fotoğraf ─► API (FastAPI) ─► kuyruk (Redis/RQ) ─► GPU worker
                                                   │ 1. YOLOE-26: çapalar (masa, koltuk, kitaplık) + eşyalar
                                                   │    İsteğe bağlı H2+ takviyesi (defter, mikrofon, kulaklık kutusu)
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
| Görülme (sighting) | termos, masa, üstünde, 14:05 | Fotoğraftan, videodan, elle bildirimden veya sesli konum notundan oluşturulur. |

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

### İsteğe bağlı bulut sağlayıcısı

`.env` içinde iki ayarı bağımsız seçebilirsin. İkisi de varsayılan olarak `ollama` değerindedir.

- `LLM_PROVIDER=openai_compat` ile soru metni (sesli sorularda yazıya dökülen metin) ve ilgili eşya bilgileri gönderilir.
- `VLM_PROVIDER=openai_compat` ile konum doğrulaması için işaretli fotoğraf veya video karesi, kitap okuma için
  yalnızca kırpılan bölge gönderilir. Görüntü kabul eden bir model seç. Ses kaydı ve video dosyası yerelde kalır.

OpenRouter örneği için [`.env.example`](.env.example) dosyasına bak. `CLOUD_API_KEY` değerini yalnızca `.env`
dosyasına yaz. Dış sunucularda HTTPS zorunludur. Ayarları uygulamak için `docker compose up -d api worker` çalıştır.

### H2+ hibrit zayıf sınıf takviyesi

Fotoğraf ve video karelerinde taban YOLOE-26s-seg bir gruptan hiç tespit yapamazsa H2+ o grubu
yerel bir modelle tekrar arar. İki model de varsayılan olarak kapalıdır. Etkinleştirmek için
`.env` dosyasına worker'ın erişebildiği ağırlık dosyasının yolunu yazıp `docker compose up -d worker` çalıştır.

- `NOTEBOOK_SPECIALIST_WEIGHTS` defter uzmanını açar. Modelin `notebook` çıktısı istenen ilk defter
  adıyla eşleşir (`notebook`, `open notebook`, `spiral notebook`). Varsayılan güven eşiği `0.25`.
- `WEAK_OPENVOCAB_WEIGHTS` mikrofon ve kulaklık kutusu için açık sözlüklü modeli açar.
  `earbuds` istemi `earbuds case` aramasını tetiklemez. Varsayılan güven eşiği `0.50`.

Dosya bulunamazsa worker uyarı verip ilgili modeli atlar. Taban dedektör boşaltıldıktan sonra
önce defter uzmanı, ardından açık sözlüklü model yalnızca gereken kareleri işler. Her model bir
sonraki yüklenmeden önce boşaltılır. `app.degerlendir` aynı sırayı izler. Karşılaştırma için
`--no-specialist` ile iki takviyeyi de o ölçümde kapatabilirsin.

### İsteğe bağlı eksik eşya taraması

`VLM_MISSING_ITEMS_ENABLED=false` varsayılan ayardır. Bu durumda tarama ek çağrı yapmaz ve ek maliyet oluşturmaz.
`.env` içinde `true` seçersen worker, YOLOE'nin hiç bulamadığı eşyaları fotoğraf başına tek bir JSON isteğinde
seçilen görsel modele sorar. Geçersiz yanıtta bir kez daha dener. Yalnızca raf dışı bir çapanın üstünde
açıkça görülen eşyaları kaydeder. Referans fotoğrafı olan eşyalar, kitaplar, yığın üyeleri ve ortak istemli
adaylar taramaya girmez. Bu ayar, konum doğrulamasını ve kitap okumayı yöneten `VLM_ENABLED` ayarından bağımsızdır.

`VIDEO_MAX_MISSING_VLM_FRAMES=5` taramayı video başına en net beş uygun kareyle sınırlar. `0` yalnızca videodaki
eksik eşya taramasını kapatır. Bulut VLM seçtiysen tarama sırasında küçültülmüş tam fotoğraf veya video karesi
ile aday eşya ve çapa istemleri sağlayıcıya gönderilir. Ayar değişince `docker compose up -d worker` çalıştır.

### Oda videosu tarama (Seçenek A+)

Önce odayı seçin. Web arayüzünün 4. bölümünde MP4, MOV, WebM, MKV, AVI veya M4V dosyası seçip
**Videoyu yükle ve tara** düğmesine basın. Varsayılan ayarlarda boyut sınırı 100 MB ve tarama
süresi videonun ilk 30 saniyesiyle sınırlı. Çekim sırasında kamerayı yavaşça hareket ettirin.

1. `POST /observations/video` formdaki `room_id` ve `video` alanlarını alır. Video yerelde saklanır.
   FFmpeg saniyede 2 kare örnekler. İlk 60 adaydan bulanık ve birbirine çok benzeyenler elenir,
   en fazla 10 anahtar kare seçilir. Geçici JPEG'ler hata durumunda da silinir.
2. Worker 8 GB VRAM için her modeli tüm karelerde sırayla kullanır. Önce Ollama boşaltılır.
   YOLOE tüm kareleri tarayıp boşaltılır. Gerekirse H2+ takviyeleri sırayla çalışıp boşaltılır.
   Derinlik modeli yalnızca tespit olan kareleri işleyip boşaltılır.
   Geometri ve DINOv2 eşleştirmesi bitince `Vision.unload()` çağrılır. Ardından gerekirse seçilen VLM
   belirsiz konumları doğrular. Kitap sırtları, kitaplık ve kitapların en geniş alanı kapladığı en fazla
   üç karede okunur. Alanlar eşitse daha net kareye öncelik verilir.
3. Her eşya için en çok oy alan konumun en güvenilir tespiti kaydedilir. Konumu belirsiz tespitler
   oylamaya katılmaz. Birincilikte eşitlik varsa o eşya için kayıt oluşturulmaz.

Arayüz, `GET /observations/{id}` ile işi izler. Tamamlanınca `GET /observations/{id}/sightings`
sonucunda her eşyanın konumunu ve bu konumu destekleyen kare sayısını gösterir.
Örneğin **3/5 kare**, taranan beş anahtar karenin üçünde aynı konumun bulunduğunu gösterir.
Bu sayılar `detail.video_frames` ve `detail.video_total_frames` alanlarında saklanır.
Docker imajında FFmpeg hazırdır. Docker dışında video işlemek için worker'ın `ffmpeg` komutuna erişmesi gerekir.

### Sesli soru ve konum notu

Web arayüzünün 5. bölümünde **Mikrofonla sor** veya **Sesli konum notu** düğmesine basın.
Konuşmanız bitince aynı düğmeye tekrar basın. Mikrofon kapanır ve algılanan metin sonuçla birlikte gösterilir.
Mikrofon yerine en fazla 20 MB boyutunda WAV, MP3, M4A, OGG, WebM, FLAC, Opus, AAC veya MP4 dosyası seçebilirsiniz.

- `POST /voice/ask` ile “Termosum nerede?” gibi bir soru mevcut `/ask` akışında yanıtlanır.
- `POST /voice/note` ile “Termosum çalışma masasının üstünde” gibi bir bildirim kayıtlı eşyanın konumunu günceller.
  Web arayüzü 1. bölümde seçilen odayı gönderir. API'de `room_id` verilmezse önce oda adına, sonra çapanın
  bulunduğu odaya bakılır. Tek oda varsa o kullanılır. Eşya, oda, çapa veya ilişki belirlenemezse
  API 422 döndürür ve kayıt oluşturmaz.

API ses dosyasını geçici olarak kaydeder ve Redis kuyruğuna yalnızca dosya yolunu gönderir.
Yalnızca worker imajı `EXTRAS="[vision,speech]"` ile kurulur. `backend/app/worker/speech.py`,
`faster-whisper medium` modelini `visroom:gpu_lock` altında Türkçe için çalıştırır. CUDA öncesi yüklü
Ollama modeli boşaltılır. Otomatik seçimde GPU'da `int8_float16`, CUDA yoksa veya çalıştırma hatası
olursa CPU'da `int8` kullanılır. İş bitince model bellekten boşaltılır. API başarı, hata ve zaman aşımında
geçici dosyayı siler.

İlk kullanımda model kalıcı `models` birimindeki `/root/.cache/whisper` klasörüne indirilir.
İlk indirme veya kuyruk beklemesi API'nin varsayılan 120 saniyelik süresini aşarsa tekrar deneyin.
Bekleme süresini `.env` içindeki `WHISPER_TIMEOUT` ile saniye cinsinden ayarlayabilirsiniz.

### Docker olmadan geliştirme

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"      # API ve testler
pytest                       # GPU ve veritabanı gerektirmeyen testler
uvicorn app.main:app --reload
# Ayrı terminalde, worker ortamında
pip install -e ".[vision,speech]"
rq worker visroom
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

# Oda videosu
curl -X POST localhost:8000/observations/video -F room_id=1 -F video=@oda.mp4

# Soru
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' -d '{"question":"Karamazov Kardeşler nerede?"}'

# Sesli soru ve sesli konum notu
curl -X POST localhost:8000/voice/ask -F audio=@soru.webm
curl -X POST localhost:8000/voice/note -F audio=@konum.wav -F room_id=1
```

## Yol haritası

- [x] **Aşama 1, iskelet:** API, şema, elle konum bildirme, kitap yığını, soru cevap, fotoğraf işleme hattı.
- [ ] **Aşama 1, gerçek fotoğraflarla ayar:** 30-50 oda fotoğrafıyla `spatial.py` eşiklerini ve `MATCH_THRESHOLD`'u ayarlamak.
  Ölçüm aracı: `python -m app.degerlendir <klasör> [--no-specialist] [--vlm] [--vlm-missing]` (etiketli fotoğraflar, DB'ye yazmaz).
  `--vlm-missing` worker ayarından bağımsız olarak eksik eşya taramasını çalıştırır. Etiketsiz adayları da
  sorar, olası yanlış pozitifleri ve tespit edilemeyenler dahil tüm beklenen eşyalar üzerinden doğruluğu gösterir.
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
- [x] **Aşama 3 (Ses)** — Yerel Türkçe konuşma tanıma, mikrofon veya dosyayla soru sorma ve konum notu ekleme.
- [x] **Aşama 4 (Video)** — Seçenek A+ ile akıllı anahtar kare seçimi, toplu GPU işleme ve çoklu kare konsensüsü.
- [x] **Görev 4.4** — LLM ve VLM için ayrı ayrı seçilebilen OpenAI uyumlu bulut desteği.
- [x] **Görev 4.5** — Fotoğraf ve videoda seçmeli VLM eksik eşya taraması.
- [x] **Aşama 5 (Görev 5.5)** — Fotoğraf, video ve değerlendirme akışlarında H2+ hibrit zayıf sınıf takviyesi.
- [ ] **Aşama 6:** Mobil uygulama (aynı API üzerine).
