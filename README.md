# Visroom

Visroom, oda fotoğraflarından ve videolarından eşyaları tanır, konumlarını kaydeder ve “Termosum nerede?” gibi soruları Türkçe yanıtlar. Bir eşyanın **en son nerede** ve **en sık nerede** görüldüğünü kayıt geçmişinden bulur.

**Varsayılan olarak tüm işlemler yereldir.** Metin ve görsel modeller için bulut kullanımını ayrı ayrı açabilirsiniz.

## Özellikler

- Eşyaları masa, koltuk ve kitaplık gibi sabit nesnelere göre konumlandırır.
- Referans fotoğraflarıyla kişisel eşyaları aynı türdeki diğer nesnelerden ayırt eder.
- Kitap sırtlarını okur, raf katını ve kitapların yığındaki sırasını belirler.
- Videodan net ve birbirinden farklı kareler seçer, aynı eşyaya ait konumları tek kayıtta birleştirir.
- Web arayüzünden yazılı veya sesli soru sormayı, elle ya da sesli notla konum eklemeyi destekler.
- Tarama sonuçlarında ve soru yanıtlarında işaretli kanıt karesini gösterir. HEIC ve HEIF dahil referans fotoğraflarını tarayıcıda JPEG olarak açar.

## Teknoloji Yığını ve 8 GB VRAM Bütçesi

| İşlev | Teknoloji |
| --- | --- |
| Web ve API | FastAPI, tek sayfalık web arayüzü |
| Kayıt ve vektör depolama | PostgreSQL + pgvector |
| Veritabanı göçleri | SQLAlchemy + Alembic |
| İş kuyruğu ve GPU erişimi | Redis/RQ, tek GPU worker |
| Nesne tespiti ve maskeleme | YOLOE-26s-seg, isteğe bağlı H2 defter uzmanı |
| Göreli derinlik | Depth Anything V2 Small |
| Kişisel eşya eşleştirme | DINOv2-small + `pad_square` |
| Yerel dil modeli (LLM) | Ollama · `qwen3:4b-instruct-2507-q4_K_M` |
| Yerel görsel dil modeli (VLM) | Ollama · `qwen3-vl:4b-instruct` |
| Ses ve video | Yerel `faster-whisper medium`, FFmpeg |
| İsteğe bağlı bulut | OpenAI uyumlu LLM ve VLM sağlayıcıları |

Hedef donanım **RTX 4060 (8 GB VRAM)**. Bellek planında YOLOE-26s için yaklaşık 1 GB, Depth Anything ve DINOv2 için toplam yaklaşık 1 GB, Whisper için yaklaşık 2 GB, yerel LLM için yaklaşık 3 GB ve VLM için yaklaşık 3,5 GB VRAM öngörülür. Worker, bir sonraki modeli yüklemeden önce önceki modeli bellekten çıkarır.

Worker ile yerel `/ask` istekleri GPU'yu sırayla kullanmak için Redis'teki `visroom:gpu_lock` kilidini paylaşır. Worker, görüntü işleme veya CUDA ile ses tanıma öncesinde Ollama'da yüklü model varsa boşaltır. Ollama aynı anda tek model tutar (`OLLAMA_MAX_LOADED_MODELS=1`) ve boşta kalan modeli iki dakika sonra bellekten çıkarır (`OLLAMA_KEEP_ALIVE=2m`). Bulut LLM çağrıları GPU kilidi almaz.

## Nasıl çalışır

1. **Kuyruk.** FastAPI, seçilen odanın fotoğrafını veya videosunu yerelde saklar ve gözlemi Redis/RQ kuyruğuna ekler.
2. **Tespit.** YOLOE-26s-seg, odanın sabit nesnelerini ve takip edilen eşyaları bulur. H2+ açıksa defter, mikrofon ve kulaklık kutusu gruplarından istenen ancak bulunamayanları yeniden arar.
3. **Derinlik ve kimlik.** Depth Anything V2 Small, hangi nesnenin önde veya arkada olduğunu anlamak için göreli derinlik haritası çıkarır. `pad_square`, uzun ve ince eşyaların uçlarını korumak için kırpılan görüntüyü gri dolguyla kareye tamamlar. DINOv2-small, görüntüyü bir vektöre dönüştürür. Sistem bu vektörü pgvector ile saklanan referans vektörleriyle kosinüs mesafesine göre karşılaştırır (`MATCH_THRESHOLD=0.35`).
4. **Konum.** `spatial.py`, “üstünde” ilişkisini nesne maskeleri, yüzey düzlemi ve destek zinciriyle değerlendirir. Örneğin klavye masanın arka kenarını örtüyorsa masa → klavye → dizüstü bilgisayar zincirini kullanabilir. “Altında”, “yanında” ve raf konumlarını da değerlendirir.
5. **Görsel doğrulama.** Geometri “üstünde” ilişkisini doğrulayamazsa ve eşya raf dışı bir çapayla görüntüde örtüşüyorsa VLM, işaretli görüntü üzerinden evet/hayır sorusunu yanıtlar. Geometrinin doğruladığı ilişki için tekrar soru sorulmaz.
6. **Kayıt ve yanıt.** Sistem konumu belirlenen eşyaları PostgreSQL'deki `sightings` tablosuna kaydeder. Soru geldiğinde `textmatch.py` eşya adını bulur, `whereabouts.py` son ve en sık görülen konumları getirir. `llm.py` bu bilgileri Türkçe bir yanıta dönüştürür. Dil modeline ulaşılamazsa kayıt bilgileri doğrudan gösterilir.

### Görsel kanıt ve referanslar

Tarama sonuçlarında yeşil çerçeve eşyayı, turkuaz çerçeve çapayı gösterir. Eksik eşya taraması kutu vermediyse yalnızca çapa ve eşya adı işaretlenir. Videoda her eşya için en çok oy alan konumun en güvenilir karesi kullanılır. Görsele tıklayarak yeni sekmede açabilirsiniz.

`/ask` ve `/voice/ask` yanıtlarındaki `evidences` listesi, son konumu bilinen her eşya için `evidence_url` ve `reference_urls` içerir. Son kayıt elle veya sesle girildiyse ya da kanıtı yoksa `evidence_url` boştur. Bu görseller ve adresleri LLM'e gönderilmez.

- `GET /sightings/{sighting_id}/evidence` yerelde saklanan işaretli JPEG'i sunar. Uzun kenar en fazla 960 pikseldir.
- `GET /items/{item_id}/references/{ref_id}/image` EXIF yönü düzeltilmiş, en fazla 480 piksellik JPEG önizlemesi sunar. Referans listesindeki `image_url` bu adrese gider.

### Kitaplık ve kitap sırtı okuma

Kitaplıkta (`shelf=True`) yatay düzlem aranmaz. `spatial.py`, örtüşen bir parçanın maskesiyle mevcut birleşik maskenin ortanca derinliklerini karşılaştırır. Fark, görüntünün derinlik aralığının %25'ini aşmıyorsa parçaları birleştirir. Derinlik veya kullanılabilir maske yoksa kutuların örtüşmesi yeterlidir. Yakın çekimde kitaplığın yalnızca üst kısmı tespit edilirse sistem `imgsz=640` ile tespiti yeniden dener.

VLM, katalog başlıklarını görmeden raf şeritlerindeki ve yığınlardaki kitap sırtlarını okur (OCR). Yerel modelde `num_predict=512` ve `repeat_penalty=1.2` kullanılır. `textmatch.match_spine_titles` Türkçe harfleri sadeleştirir (`ş → s`, `ı → i`). Metnin tamamını ve kayan kelime pencerelerini katalogdaki adlarla ve takma adlarla karşılaştırır. Böylece yazar veya yayınevi adıyla birlikte okunan başlıkları da arar. En yüksek puanı alan iki farklı kitabın puan farkı 0,05'ten küçükse eşleşmeyi eler.

## Temel kavramlar

| Kavram | Örnek | Açıklama |
| --- | --- | --- |
| Oda (`room`) | Çalışma odası | Çapaların ve gözlemlerin ait olduğu mekân. |
| Çapa (`anchor`) | Çalışma masası (`desk`), beş raflı kitaplık (`bookshelf`) | Konumu tarif etmek için odada bir kez tanımlanan sabit nesne. Raflar alttan başlayarak 1’den itibaren numaralanır. |
| Eşya (`item`) | Termos (`thermos`) | Takip edilen nesne. Kimliğini ayırt etmek için referans fotoğrafları eklenebilir. |
| Yığın (`stack`) | 1. Oblomov, 2. Devlet | Üstten alta sıralanan kitaplar. İlk sıradaki kitap en üsttedir. |
| Görülme (`sighting`) | Termos, çalışma masasının üstünde, 14.05 | Fotoğraf, video, elle bildirim veya sesli konum notundan oluşturulan kayıt. |

## Çalıştırma

Docker Compose, NVIDIA sürücüsü ve [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) gerekir. Proje kökünde ilk kurulum için aşağıdaki komutları çalıştırın. Mevcut bir `.env` dosyanız varsa kopyalama adımını atlayın.

```bash
cp .env.example .env
docker compose up -d --build
docker compose exec ollama ollama pull qwen3:4b-instruct-2507-q4_K_M  # Türkçe yanıtlar, yaklaşık 2,5 GB
docker compose exec ollama ollama pull qwen3-vl:4b-instruct           # Görsel doğrulama ve OCR, yaklaşık 3,3 GB
```

[Web arayüzünü açın](http://localhost:8000) · [API belgelerini inceleyin](http://localhost:8000/docs)

İlk fotoğraf işlenirken YOLOE-26s-seg ağırlıkları ve metin kodlayıcısı indirilir. Depth Anything ve DINOv2 de ilk kullanıldıklarında indirilir. Model dosyaları sonraki işler için önbellekte kalır.

Compose yalnızca `127.0.0.1` üzerinden port yayımlar. Redis'e API ve worker, Docker iç ağından `redis:6379` adresiyle erişir. Redis için ana makinede port açılmaz.

> [!WARNING]
> Veritabanını sıfırlamak için `docker compose down -v` kullanmayın. Bu komut yaklaşık 10 GB'lık model önbelleğini de siler. Yalnızca veritabanını sıfırlamak için [`scripts/deneme.py`](scripts/deneme.py) dosyasının başındaki adımları izleyin.

### Veritabanı göçleri

API her açılışta `init_db()` ile Alembic göçlerini en son sürüme (`head`) kadar uygular. Boş veritabanında ilk göç pgvector eklentisini etkinleştirir, sekiz tabloyu ve iki indeksi oluşturur.

Eski `create_all` kurulumundan geçerken API ve worker imajlarını `docker compose up -d --build api worker` ile yenileyin. API, `rooms` tablosu bulunan ve `alembic_version` tablosu bulunmayan veritabanını `0001_initial` olarak işaretler. Böylece mevcut tabloları yeniden oluşturmadan sonraki göçleri uygular. İlk geçişte elle damgalama veya veritabanını sıfırlama gerekmez.

`0002_sighting_evidence` göçü `sightings.evidence_path` sütununu ekler. Eski kayıtlar korunur ve bu sütun `NULL` kalır. Worker yeni taramalarda kanıt karelerini `MEDIA_DIR/evidence/` dizinine yazar. `0003_fk_indexes` göçü sık sorgulanan üç yabancı anahtara indeks ekler.

Geçerli sürümü `docker compose exec api alembic current` ile kontrol edebilirsiniz. Bağlantı adresi uygulamanın `DATABASE_URL` ayarından gelir. `backend/alembic.ini` içindeki `sqlalchemy.url` boş kalır.

Yeni şema değişikliklerinde modelleri güncelledikten sonra bir göç taslağı oluşturun. Çalışan konteynerler kodu salt okunur bağladığı için komut `backend/` klasörünü ayrı bir yola yazılabilir bağlar:

```bash
docker compose run --rm -v ./backend:/taslak -w /taslak api alembic revision --autogenerate -m "değişikliğin açıklaması"
```

Uygulamadan önce `backend/alembic/versions/` altındaki dosyanın her iki yönünü inceleyin. **`downgrade base` uygulama tablolarını ve içlerindeki verileri siler.**

### İsteğe bağlı bulut sağlayıcısı

`.env` içinde `LLM_PROVIDER` ve `VLM_PROVIDER` varsayılan olarak `ollama` değerindedir. `OLLAMA_URL` yalnızca yerel adresleri kabul eder. OpenAI uyumlu bir sağlayıcı kullanmak için yalnızca paylaşmayı onayladığınız veriye karşılık gelen ayarı değiştirin.

| Ayar | Sağlayıcıya gönderilen veriler |
| --- | --- |
| `LLM_PROVIDER=openai_compat` | Soru metni ve ilgili konum bilgileri. Sesli sorularda yazıya dökülen metin kullanılır. |
| `VLM_PROVIDER=openai_compat` | Konum doğrulaması için işaretli fotoğraf veya video karesi, kitap okumak için yalnızca ilgili kırpım. Eksik eşya taraması da açıksa küçültülmüş tam görüntü ile eşya ve çapa istemleri gönderilir. |

**Ses kaydı ve video dosyası yerelde kalır.** VLM için görüntü kabul eden bir model seçin. Dış sunucularda HTTPS zorunludur. `CLOUD_API_KEY` değerini yalnızca `.env` içinde tutun. OpenRouter örneğini [`.env.example`](.env.example) dosyasında bulabilirsiniz. Değişiklikleri `docker compose up -d api worker` ile uygulayın.

### H2+ hibrit zayıf sınıf takviyesi

YOLOE-26s-seg, fotoğrafta veya video karesinde istenen bir gruptan hiç nesne bulamazsa H2+ o grubu yerel bir modelle yeniden arar. İki takviye de varsayılan olarak kapalıdır.

| Ağırlık ayarı | Görev | Varsayılan güven eşiği |
| --- | --- | --- |
| `NOTEBOOK_SPECIALIST_WEIGHTS` | Defter uzmanı, `notebook` çıktısını istenen ilk defter adıyla eşleştirir (`notebook`, `open notebook`, `spiral notebook`). | `0.25` |
| `WEAK_OPENVOCAB_WEIGHTS` | Açık sözlüklü model mikrofon ve kulaklık kutusu arar. `earbuds` istemi `earbuds case` aramasını tetiklemez. | `0.50` |

Önerilen yapılandırmada `NOTEBOOK_SPECIALIST_WEIGHTS` değerini worker'ın erişebildiği `visroom-notebook-seg.pt` dosyasının yoluna ayarlayın. `NOTEBOOK_SPECIALIST_CONF=0.30` kullanın ve `WEAK_OPENVOCAB_WEIGHTS` değerini boş bırakın. Ayarları `.env` içine kaydedip `docker compose up -d worker` çalıştırın.

Worker, ağırlık dosyasını bulamazsa uyarı verip ilgili modeli atlar. Temel dedektör boşaltıldıktan sonra önce defter uzmanı, ardından etkinse açık sözlüklü model yalnızca gereken kareleri işler. Her model bir sonraki yüklenmeden önce boşaltılır. `app.degerlendir` aynı sırayı izler. `--no-specialist` o ölçümde her iki takviyeyi de kapatır.

### İsteğe bağlı eksik eşya taraması

Varsayılan `VLM_MISSING_ITEMS_ENABLED=false` ayarında tarama ek çağrı veya maliyet oluşturmaz. `.env` içinde `VLM_MISSING_ITEMS_ENABLED=true` seçildiğinde worker, dedektörlerin hiç bulamadığı uygun eşyaları fotoğraf veya kare başına tek bir JSON isteğinde VLM'e sorar. Yanıt geçersizse bir kez daha dener.

- Yalnızca raf dışı bir çapanın üstünde açıkça görülen eşyalar kaydedilir.
- Referans fotoğrafı bulunan eşyalar, kitaplar, yığın üyeleri ve aynı tespit istemini paylaşan adaylar taramaya girmez.
- Tarama, konum doğrulamasını ve kitap okumayı yöneten `VLM_ENABLED` ayarından bağımsızdır.
- `VIDEO_MAX_MISSING_VLM_FRAMES=5` taramayı video başına en net beş uygun kareyle sınırlar. `0` yalnızca videodaki eksik eşya taramasını kapatır.

Değişiklikleri `docker compose up -d worker` ile uygulayın.

### Oda videosu tarama (Seçenek A+)

Odayı seçin. Web arayüzünün 4. bölümünde MP4, MOV, WebM, MKV, AVI veya M4V dosyasını seçip **Videoyu yükle ve tara** düğmesine basın. Varsayılan yükleme sınırı **100 MB**. Tarama videonun ilk **30 saniyesini** kapsar. Çekim sırasında kamerayı yavaşça hareket ettirin.

1. **Kare seçimi.** `POST /observations/video`, `room_id` ve `video` form alanlarını alır. Video yerelde saklanır. FFmpeg saniyede 2 kare örnekler. İlk 60 adaydan bulanık veya birbirine çok benzeyen kareler elenir ve en fazla 10 anahtar kare seçilir. Geçici JPEG dosyaları hata durumunda da silinir.
2. **Toplu işleme.** Worker, yüklü Ollama modelini boşaltır. YOLOE tüm kareleri tarar. Ardından gerekirse H2+ modelleri sırayla çalışır. Derinlik modeli yalnızca tespit yapılan kareleri işler. Her aşamanın sonunda ilgili model boşaltılır. Geometri ve DINOv2 eşleştirmesi tamamlandığında `Vision.unload()` çağrılır.
3. **Görsel doğrulama.** VLM gerekirse belirsiz konumları kontrol eder. Kitap sırtlarını okumak için kitaplık ve kitapların en geniş alanı kapladığı en fazla üç kare seçilir. Alanlar eşitse daha net kareye öncelik verilir.
4. **Oylama.** Her eşya için en çok oy alan konumun en güvenilir tespiti kaydedilir. Konumu belirsiz tespitler oylamaya katılmaz. En yüksek oy sayısında eşitlik varsa o eşya için kayıt oluşturulmaz.

Arayüz, işi `GET /observations/{obs_id}` ile izler ve sonuçları `GET /observations/{obs_id}/sightings` ile alır. **3/5 kare**, taranan beş anahtar karenin üçünde aynı konumun bulunduğunu gösterir. Bu sayılar sırasıyla `detail.video_frames` ve `detail.video_total_frames` alanlarında saklanır.

### Medya saklama ve temizleme

İki seçenek de varsayılan olarak kapalıdır. `.env` değişikliklerini `docker compose up -d api worker` ile uygulayın.

- `VIDEO_DELETE_RAW_AFTER_PROCESS=true` ise worker, video taramasını başarıyla kaydettikten sonra ham videoyu siler. Fotoğraflar, başarısız taramaların videoları ve JPEG kanıtları bu adımdan etkilenmez.
- `MEDIA_RETENTION_DAYS=0` elle çalıştırılan temizlik komutunun varsayılan gün sayısıdır. Sıfırda temizlik yapılmaz. `--days` o çalıştırma için ayarı geçersiz kılar.

Önce silinecek dosya sayısını ve toplam boyutu kontrol edin. İkinci komut 30 günden eski, tamamlanmış veya hatalı gözlemlerin dosyalarını ve artık güncel olmayan eski kanıtları kalıcı olarak siler.

```bash
docker compose exec api python -m app.medya_temizle --days 30 --dry-run
docker compose exec api python -m app.medya_temizle --days 30
docker compose exec api python -m app.medya_temizle --orphans --dry-run   # hiçbir kayda bağlı olmayan dosyalar
```

Komut yalnızca `MEDIA_DIR` içindeki dosyaları temizler. Referanslar, `references/` dizini, kuyruktaki dosyalar ve her eşyanın son bilinen konumuna ait kanıt yaşı ne olursa olsun korunur. Aynı dosyayı kullanan tek bir korumalı kayıt bile silmeyi engeller. Gözlem ve konum geçmişi saklandığı için en sık görülen yerlerin sayıları değişmez.

Süresi dolmuş bir kaydın dosyası diskte zaten yoksa komut yalnızca kayıttaki kırık yolu boşaltır. `--orphans`, yarıda kesilen işlerden `voice/` ve `evidence/` altında kalan, hiçbir kaydın kullanmadığı ve bir saatten eski dosyaları da siler. `--days` olmadan da çalışır.

### Sesli soru ve konum notu

Web arayüzünün 5. bölümünde **Mikrofonla sor** veya **Sesli konum notu** düğmesine basın. Konuşmanız bitince aynı düğmeye tekrar basın. Mikrofon kapanır ve algılanan metin sonuçla birlikte görünür. Mikrofon yerine en fazla **20 MB** boyutunda WAV, MP3, M4A, OGG, WebM, FLAC, Opus, AAC veya MP4 dosyası seçebilirsiniz.

- `POST /voice/ask`, “Termosum nerede?” gibi soruları `/ask` ile aynı akışta yanıtlar.
- `POST /voice/note`, “Termosum çalışma masasının üstünde” gibi bir bildirimden yeni konum kaydı oluşturur. Arayüz, 1. bölümde seçilen odayı gönderir. `room_id` verilmezse API sırasıyla söylenen oda adını, çapaların işaret ettiği tek odayı ve varsa kayıtlı tek odayı değerlendirir. Tek bir eşya, oda, çapa ve ilişki belirlenemezse HTTP 422 döndürür ve kayıt oluşturmaz.

API sesi geçici olarak kaydeder. Redis kuyruğuna dosya yolunu ve varsa kayıtlı adlardan oluşturulan ipucunu gönderir. Başarı, hata ve zaman aşımı durumlarında geçici dosyayı siler.

Yalnızca worker imajı `EXTRAS="[vision,speech]"` ile kurulur. `backend/app/worker/speech.py`, Türkçe ses tanıma için `faster-whisper medium` modelini `visroom:gpu_lock` altında çalıştırır. Otomatik seçimde GPU'da `int8_float16` kullanılır. CUDA yoksa veya çalıştırma hatası verirse işlem CPU'da `int8` ile devam eder. İş bitince model bellekten çıkarılır.

İlk kullanımda Whisper modeli kalıcı `models` birimindeki `/root/.cache/whisper` klasörüne indirilir. İndirme veya kuyruk beklemesi API'nin varsayılan 120 saniyelik süresini aşarsa tekrar deneyin. Bekleme süresini `.env` içindeki `WHISPER_TIMEOUT` ile saniye cinsinden ayarlayabilirsiniz.

### Docker olmadan geliştirme

Python 3.11 veya üzeriyle `backend` dizininde sanal ortam oluşturun. Birim ve API testleri GPU, ağ bağlantısı veya çalışan bir PostgreSQL sunucusu gerektirmez.

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -W error
```

Uygulamayı çalıştırmak için pgvector destekli PostgreSQL, Redis ve yerel modeller için Ollama gerekir. Docker imajında FFmpeg hazırdır. Docker dışında ses ve video işlemek için worker'ın `ffmpeg` komutuna erişebilmesi gerekir.

```bash
# API
uvicorn app.main:app --reload
```

```bash
# Ayrı bir terminalde, backend dizininde ve worker'ın sanal ortamında
pip install -e ".[vision,speech]"
rq worker visroom
```

## Örnek akış

Aşağıdaki örnek, UTF-8 destekli bir Bash terminali ve çalışma dizinindeki örnek medya dosyalarını kullanır. `POST /rooms` yanıtındaki `id` değeri `1` değilse çapa adreslerini ve `room_id` alanlarını dönen kimlikle güncelleyin.

```bash
# Odayı ve iki çapayı tanımlayın
curl -X POST http://localhost:8000/rooms -H 'Content-Type: application/json' -d '{"name":"çalışma odası"}'
curl -X POST http://localhost:8000/rooms/1/anchors -H 'Content-Type: application/json' \
     -d '{"name":"çalışma masası","detector_prompt":"desk"}'
curl -X POST http://localhost:8000/rooms/1/anchors -H 'Content-Type: application/json' \
     -d '{"name":"kitaplık","detector_prompt":"bookshelf","shelf_levels":5}'

# Termosu referans fotoğrafı ve ilk konumuyla kaydedin
curl -X POST http://localhost:8000/items -F name=termos -F detector_prompt=thermos \
     -F room_id=1 -F 'where=çalışma masamın üstünde' -F image=@termos.jpg

# Kitap yığını (üstten alta)
curl -X POST http://localhost:8000/stacks -H 'Content-Type: application/json' -d '{"name":"yığın","room_id":1,
  "titles":["Oblomov","Devlet","10 Kişiydiler","Karamazov Kardeşler"],"where":"kitaplığın en alt rafında"}'

# Oda fotoğrafı
curl -X POST http://localhost:8000/observations -F room_id=1 -F image=@oda.jpg

# Oda videosu
curl -X POST http://localhost:8000/observations/video -F room_id=1 -F video=@oda.mp4

# Soru
curl -X POST http://localhost:8000/ask -H 'Content-Type: application/json' -d '{"question":"Karamazov Kardeşler nerede?"}'

# Sesli soru ve sesli konum notu
curl -X POST http://localhost:8000/voice/ask -F audio=@soru.webm
curl -X POST http://localhost:8000/voice/note -F audio=@konum.wav -F room_id=1
```

## Doğrulanmış Ölçümler

Birim, API ve göç testlerinde `pytest -W error` sonucu **`1270 passed`**. Testler GPU veya ağ bağlantısı gerektirmez.

### 3B konum ve H2 defter uzmanı

Tablolarda okun solunda temel dedektörün, sağında H2 defter uzmanı (`visroom-notebook-seg.pt @ 0.30`) eklenmiş sistemin sonucu yer alır. Konum ölçümlerinde yalnızca 3B geometri kullanıldı (**0 VLM çağrısı**). VLM ile yapılan ayrı denemeler aşağıda yer alıyor.

**Konum doğruluğu** tespit edilen eşyalar, **toplam kapsama** ise tespit edilemeyenler de dahil tüm beklenen eşyalar üzerinden hesaplanır. YP, yanlış pozitif anlamına gelir.

| Geliştirme seti | Tespit | 3B konum |
| --- | --- | --- |
| `data/ornek` · 4 fotoğraf, 13 eşya | — | Konum doğruluğu **13/13 (%100)** |
| `data/daginik_masalar` · 10 fotoğraf, 50 eşya | 30/50 (%60) → 37/50 (%74), +1 olası YP | “Üstünde” kapsaması **19/50 (%38) → 24/50 (%48)**, +10 yüzde puan |
| `data/masalar` · 8 fotoğraf, 37 eşya | 30/37 (%81) → 32/37 (%86,5) | — |

Beş dokunulmamış test seti yalnızca genellemeyi ölçmek için kullanıldı. Defter satırlarında pay, en az bir defter tespit edilen fotoğraf sayısıdır.

| Dokunulmamış set | Ölçüt | Sonuç |
| --- | --- | --- |
| `data/test1` · 8 fotoğraf, 25 eşya | Konum doğruluğu | **15/17 (%88)**, +0 ek YP, 0 regresyon |
| `data/test2` · 20 masa fotoğrafı | Defter tespit edilen fotoğraf | 1/20 (%5) → 7/20 (%35), **7 kat** |
| `data/test_coklu_aci` · 9 masa fotoğrafı, farklı açılar | Defter tespit edilen fotoğraf | 0/9 → 6/9 (%67) |
| `data/test_odalar` · 50 oda fotoğrafı | Defter tespit edilen fotoğraf | 0/50 → 3/50 |
| `data/test_kitaplik` · 20 kitaplık fotoğrafı | Kitaplık tespiti | **20/20 (%100)**, parça birleştirme ve `imgsz=640` yedeğiyle ortalama kapsama 0,76, H2 etkisi %0 |

**VLM ile konum doğrulama ve eksik eşya taraması**

- `data/masalar` setinde VLM yedeğiyle (`--vlm`) konum doğruluğu **25/30 (%83)** oldu.
- `data/test1` setinde DeepSeek-V4.1-Flash ile konum doğrulama ve eksik eşya taraması (`--vlm --vlm-missing`) birlikte kullanıldığında konum doğruluğu **18/20 (%90)** oldu. Toplam kapsama **%60’tan %72’ye** yükseldi.

> **Görsel kutu denetimi** sırasında `visroom-weak-ov-seg.pt` bazı kutuları yanlış konumlandırdı. Bu nedenle model varsayılan olarak kapalıdır. H2+ için yalnızca kutuları gözle doğrulanan defter uzmanı `NOTEBOOK_SPECIALIST_CONF=0.30` ayarıyla önerilir.

### Görsel ÖNCE / SONRA Örnekleri (0 VLM, Saf 3B Geometri)

![Dağınık çalışma masasında H2 defter uzmanı ÖNCE/SONRA (daginik21)](docs/images/h2_once_sonra_daginik21.jpg)

**Solda** taban `yoloe-26s-seg` (3/4 tespit, 2/4 3B “üstünde”) · **Sağda** canlı `H2 @ 0.30` (4/4 tespit, 3/4 3B “üstünde”). Mor maske, `0,54` güven puanıyla tespit edilen spiralli açık defteri gösteriyor.

![Yoğun çalışma masasında H2 defter uzmanı ÖNCE/SONRA (daginik13)](docs/images/h2_once_sonra_daginik13.jpg)

**Solda** taban `yoloe-26s-seg` (3/5 tespit, 1/5 3B “üstünde”) · **Sağda** canlı `H2 @ 0.30` (4/5 tespit, 2/5 3B “üstünde”). H2, arka plandaki açık defteri `0,44` güven puanıyla tespit etti.

### Kişisel eşya eşleştirme

DINOv2 eşleştirmesi 8 geliştirme seti ve 1.454 negatif kutu üzerinde değerlendirildi. `pad_square` ile F1 skoru **0,718’den 0,800’e** yükseldi. Canlı doğrulamada sistem, siyah Stanley termosu gerçek 4K oda videolarının tamamında (**3/3**) sıfır yanlış pozitifle tanıdı.

### Kitap sırtı OCR

Ölçümde 3 gerçek ev kitaplığından 18 başlık ve 5 çeldirici kullanıldı.

| Model | F1 | Kesinlik | Halüsinasyon |
| --- | ---: | ---: | ---: |
| Qwen3-VL 4B (yerel) | 0,453 | 0,857 | 0 |
| DeepSeek-V4.1-Flash (bulut) | 0,519 | 0,933 | 0 |

### Ölçüm komutları

Değerlendirme araçları etiketleri `beklenen.json` dosyasından okur ve veritabanına yazmaz. İlgili veri klasörleri hazır olduğunda komutları worker içinde çalıştırın. Köşeli parantezler isteğe bağlı seçenekleri gösterir.

```bash
python -m app.degerlendir /data/masalar [--no-specialist] [--vlm] [--vlm-missing]
python -m app.degerlendir_kitaplik /data/kitaplik [--no-draw]
```

- `--no-specialist` temel dedektörü tek başına ölçmek için H2+ takviyelerini kapatır. `--vlm` belirsiz konumlarda görsel doğrulamayı açar.
- `--vlm-missing` worker ayarından bağımsız olarak eksik eşya taramasını açar. Araç etiketsiz adayları da sorar, olası yanlış pozitifleri ve tüm beklenen eşyalar üzerinden toplam kapsamayı raporlar.
- `app.degerlendir_kitaplik` raf katını ve yığın sırasını değerlendirir. `kitaplik_ozet.json` ve sonuç çizimlerini üretir. `--no-draw` çizimleri kapatır.

Dokunulmamış setler eşik, istem veya kural ayarlamak için kullanılmaz. `data/test_kitaplik`, Instagram'dan gönderi kimliğine göre `seed=42` ile ayrılan 3 gönderiye ait 20 fotoğraf içerir. Geliştirme setiyle ortak gönderi yoktur. Ayrıntılar yerel veri klasöründeki `data/test_kitaplik/_DOKUNMA.txt` dosyasındadır.

## Proje Yapısı

```text
.
├── backend/
│   ├── alembic/              # Göç ortamı ve sürüm dosyaları
│   ├── alembic.ini           # Alembic yapılandırması
│   ├── app/
│   │   ├── main.py           # FastAPI uç noktaları
│   │   ├── models.py         # Veritabanı modelleri
│   │   ├── spatial.py        # Konum ve destek ilişkileri
│   │   ├── media.py          # JPEG önizlemeleri ve işaretli kanıt kareleri
│   │   ├── medya_temizle.py  # Süresi dolan gözlem dosyaları ve eski kanıtların temizliği
│   │   ├── textmatch.py      # Türkçe ad ve kitap başlığı eşleştirme
│   │   ├── whereabouts.py    # Son ve en sık görülen konumlar
│   │   ├── llm.py            # Kayıtlara dayalı yanıtlar
│   │   └── worker/           # Görüntü, video ve ses işleme
│   └── tests/                # Birim ve API testleri
├── web/index.html            # Web arayüzü
├── docs/images/              # H2 defter uzmanının ÖNCE/SONRA görselleri
├── scripts/                  # Deneme ve soru betikleri
├── docker-compose.yml        # Yerel servisler
├── PLAN.md                   # Proje planı
└── REVIEW.md                 # Teknik inceleme
```

## Yol haritası

- [x] **Aşama 1, iskelet** — API, veritabanı şeması, elle konum bildirme, kitap yığınları, soru yanıtlama ve fotoğraf işleme.
- [x] **Aşama 1, gerçek fotoğraflarla ayar** — Oda fotoğrafları, 8 masanın yakın çekimleri ve dağınık masa görüntüleriyle konum kurallarının değerlendirilmesi. Kişisel eşya eşleştirmede `MATCH_THRESHOLD=0.35` ve `pad_square` kullanımı. Genellemenin 5 dokunulmamış test setinde ölçülmesi.
- [x] **Aşama 2, kitaplar ve görsel doğrulama** — Yerel Qwen3-VL ile raf ve yığınlardaki kitapları sırt yazısından tanıma, raf katı ve yığın sırasını ölçme, belirsiz “üstünde” ilişkilerini doğrulama.
- [x] **Aşama 3, ses** — Yerel Türkçe konuşma tanıma, mikrofon veya dosyayla soru sorma ve konum notu ekleme.
- [x] **Aşama 4, video** — Seçenek A+ ile anahtar kare seçimi, toplu GPU işleme ve kareler arasında konum oylaması.
- [x] **Görev 4.4** — LLM ve VLM için bağımsız seçilebilen OpenAI uyumlu bulut desteği.
- [x] **Görev 4.5** — Fotoğraf ve videoda isteğe bağlı VLM eksik eşya taraması.
- [x] **Aşama 5, görev 5.5** — Fotoğraf, video ve değerlendirme akışlarında H2+ hibrit zayıf sınıf takviyesi.
- [x] **Görev 6.1** — Alembic ile sürümlü şema kurulumu ve mevcut kayıtları koruyan geçiş.
- [x] **Görev 6.2 (D10)** — Tarama ve soru yanıtlarında kanıt karesi, HEIC dahil JPEG referans önizlemeleri.
- [x] **Görev 6.3** — İsteğe bağlı ham video temizliği ve süreye göre güvenli medya saklama.
- [x] **Görev 6.4** — README.md görsel ÖNCE/SONRA vitrini.
- [ ] **Aşama 6** — Mevcut API'yi kullanan mobil uygulama.
