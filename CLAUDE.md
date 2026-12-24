# Visroom: Claude için notlar

Kullanıcı Türkçe yazar; cevaplar, kod yorumları ve kullanıcıya dönük metinler Türkçe olsun. Kod tanımlayıcıları İngilizce.

## Kısıtlar (kullanıcının kararları)
- **Varsayılan %100 yerel (Ollama).** Yalnızca kullanıcının açık onayıyla `.env` içinde
  `LLM_PROVIDER=openai_compat` ve/veya `VLM_PROVIDER=openai_compat` seçilebilir.
  Örneğin OpenRouter üzerinden `deepseek/deepseek-v4.1-flash-1214` kullanılabilir.
  Eşya sorularını ayrı bir hizmete göndermek de açık onay gerektirir. Varsayılan `ITEM_VLM_MODEL=` boş kalır.
  Dış sunucularda HTTPS zorunludur. Ana hizmetin `CLOUD_API_KEY` ve eşya hizmetinin `OPENROUTER_API_KEY`
  anahtarlarını yalnızca `.env` içinde tut. Her anahtarı yalnızca kendi adresine gönder. Günlüğe, hataya,
  yanıta veya `repr` içine anahtar yazma.
  Bulut LLM'e soru metni ve konum olguları, bulut VLM'e işaretli fotoğraf, video karesi veya
  kitap sırtı kırpımı gönderilir. Bulut VLM raf listesini temizlemek için okunan sırt metinlerini de alır.
  Kurulum denetimi varsayılan olarak kapalıdır. Açık onayla etkinleştirilirse her önerinin türü
  ve kırmızı kutulu kesiti kullanıcı önerileri onaylamadan önce bulut hizmetine gider.
  Eksik eşya taraması açıksa bulut VLM'e küçültülmüş tam görüntü
  ile eşya ve çapa istemleri de gönderilir. Referansla arama açıksa eşya türü, referans fotoğraflarından
  kesitler, küçültülmüş tam görüntü ve aday kesiti gönderilir. Yerel tespitte eşya bulunamazsa kaydedilen
  kesit referans fotoğrafının tamamını kapsar. Ayrı hizmet açıksa kurulum kesitleri, eşya görselleri ve istemleri ona,
  yedek sorular ve kitap verileri ana hizmete gider. Ses kaydı ve video dosyası yerelde kalır.
- **GPU: RTX 4060, 8 GB VRAM.** Modeller aynı anda bellekte tutulmaz: tek GPU worker işleri sırayla yapar,
  aşama aşama boşaltır (taban tespit → `unload_detector()` → gerekiyorsa sırayla H2+ dedektörleri
  → derinlik → `unload_depth()` → gömme → `Vision.unload()`),
  Ollama `OLLAMA_KEEP_ALIVE=2m` ile modeli boşaltır. `backend/app/gpulock.py`: worker işleri ve yerel `/ask`
  Redis kilidi `visroom:gpu_lock` altında çalışır; worker başlamadan Ollama'nın `/api/ps`'ine bakar, yalnızca
  yüklü model varsa `keep_alive: 0` ile boşaltır. Redis yoksa uyarıyla kilitsiz devam eder.
  Yerel `/ask` kilidi `gpu_lock(required=True)` ile en çok 10 sn bekler. `GpuBusyError` gelirse LLM çağrılmaz,
  yanıt doğrudan olgulardan hazırlanır. Dolu GPU'ya ikinci bir model yüklenmez.
  Yeni model eklerken VRAM bütçesini hesapla: YOLOE-26s ~1 GB, DINOv2-small + Depth-Anything-small ~1 GB,
  Whisper (`faster-whisper medium`, CUDA `int8_float16`) ~2 GB, yerel LLM (3-4B Q4) ~3 GB,
  yerel VLM (`qwen3-vl:4b-instruct`) ~3,5 GB. Toplam 8 GB'ı aşar, sığmasının tek yolu sırayla yükleyip boşaltmaktır.
- **Ağ:** docker-compose'daki yayımlanan portlar `127.0.0.1`'e bağlı (şifresiz Postgres yerel ağa açılmasın).
  Redis'in host portu HİÇ yok: api/worker iç ağdan `redis:6379` kullanır (WSL `wslrelay` 6379 çakışması da biter);
  hata ayıklama `docker compose exec redis redis-cli`. `OLLAMA_URL` yalnızca yerel host kabul eder, telemetri kapalı.
  API `TrustedHostMiddleware` ile yalnızca `localhost` ve `127.0.0.1` için yanıt verir (DNS rebinding koruması).
  `CrossSiteGuardMiddleware`, GET/HEAD/OPTIONS dışındaki isteklerde yabancı `Origin` veya
  `Sec-Fetch-Site: cross-site` görürse 403 döner. Bu yüzden veri değiştiren bir ucu GET yapma.
  Ollama'ya giden her `httpx.Client` `trust_env=False` ile açılır: ortamdaki `HTTP_PROXY` soruyu veya fotoğrafı
  dışarı yönlendirmesin.
- Önce web, sonra mobil. Python ağırlıklı.

## Yapı
- `backend/app/main.py` FastAPI uçlarını, `ui_reads.py` arayüz sorgularını içerir. `GET /items/overview`
  son konumu ve referans sayılarını, `GET /stacks` sıralı üyeleri verir. `GET /items/{id}/sightings` ve
  `GET /observations` en yeni önce `limit` (1–200, varsayılan 20) ve `offset` (varsayılan 0) alır.
  Gözlemler `room_id` ve `scans_only` ile süzülür. `GET /observations/{id}/image` yalnızca fotoğrafta
  JPEG önizleme sunar. Geçmiş ve konum sayıları yalnızca bilinen konumları içerir.
  `GET /observations/{id}/sightings` konumu belirsiz tespitleri de gösterir.
  `GET /observations` listesindeki `preview_url` fotoğrafta JPEG önizlemesine, videoda bilinen konumlar
  arasındaki en yüksek güven puanlı mevcut kanıta gider. Önizleme yoksa `null` döner.
  Konum, geçmiş, gözlem sonucu, sesli not ve soru kanıtlarındaki `title` arayüzün çekimli başlığıdır.
  `text` kısa konum metnidir. `PlaceOut.shelf_level` rafı alttan 1'den başlayarak verir, bilinmiyorsa `null` olur.
- `GET /status` kayıt ve tarama sayılarını, yükleme sınırlarını, sağlayıcıları, özellik ayarlarını,
  kuyrukları ve `media_bytes` değerini döndürür. Redis yoksa `redis_ok=false` ve
  `queue_visroom`, `queue_voice`, `workers` alanları `null` olur. Anahtar, adres veya yerel yol döndürme.
  `video_max_seconds` değeri `video_max_candidates / video_sample_fps` ile hesaplanır.
  Kurulum ve Tara ekranları süre ve boyut sınırlarını bu uçtan okur.
- `PATCH /rooms/{id}` adı değiştirir. Ad çakışması 409 döner. `PATCH /anchors/{id}` ad, istem ve
  `shelf_levels` alır. Yalnızca raf sayısı `null` ile kaldırılabilir. `PATCH /items/{id}` ad, istem ve
  `aliases` metin listesi alır. Takma adlar `name_key` ile tekilleştirilir. Boş gövde 422 döner.
  Yalnızca gönderilen alanları yaz. Eşya istemi değiştiğinde referansları commit sonrası yeniden
  gömme kuyruğuna ekle. Eski gömmeleri koru. İlk RedisError veya OSError sonrasında döngüyü durdur,
  kuyruğa girmeyen referans sayısını tek uyarıda yaz. Düzenlemeyi geri alma.
- Tarama durumları `queued` → `processing` → `done` veya `failed`. Worker ağır işten önce `processing`
  durumunu kaydeder. `models.is_stalled` oluşturulalı altı saati aşan aktif gözlemleri belirler.
  `ObservationOut.stalled` ve silme koruması aynı hesabı kullanır. Durum değişmez, otomatik tekrar yoktur.
- `backend/app/removal.py` silmeleri tek commit ile tamamlar. `DELETE /rooms/{id}`, `/anchors/{id}`,
  `/items/{id}` ve `/stacks/{id}` için herhangi bir süren tarama, `/observations/{id}` için yalnızca
  hedefin süren taraması 409 `scan_active` döndürür. `stalled=true` engel olmaz.
  Bağlı kayıt varsa `cascade=true` olmadan 409 `has_dependents` ve yalnızca
  pozitif `counts` döner. Oda silmede çapa veya gözlem üzerinden bağlı konumları bir kez say.
  Çapa ve gözlem kendi konumlarını, eşya ayrıca referanslarını ve yığın üyeliklerini siler.
  Yığın sırasını 1'den başlat, boşalan yığını sil. `DELETE /stacks/{id}` için `cascade` gerekmez.
  `POST /items/{id}/merge` gövdesi `{"into": id}`: referans, konum, yığın üyeliği ve ad hedefe geçer, kaynak silinir.
  Ortak gözlemde güveni yüksek konum kalır. Süren taramada 409, kitap ile kitap olmayan eşyada 422 döner.
  Kitaplar ve konum geçmişi kalır, `stack_id` boşalır. `IntegrityError` durumunda geri al ve 409 döndür.
  Tek konum ve referans silme dahil dosyaları commit sonrası ortak yardımcıyla kaldır. `resolve_media_path`
  ile doğrula, paylaşılan dosyaları koru. Referans fotoğrafını yalnızca kendi kaydı silindiğinde kaldır.
- `backend/app/models.py` sekiz tablonun SQLAlchemy modellerini tanımlar. API açılışında
  `backend/app/db.py` içindeki `init_db()` Alembic göçlerini tek bağlantıda uygular.
  Eski `create_all` veritabanında `rooms` varsa ve `alembic_version` yoksa mevcut şemayı
  `0001_initial` olarak damgalar. Ardından hem yeni hem mevcut veritabanlarında `upgrade head` çalıştırır.
  Şema değişiklikleri için `backend/alembic/versions/` altında yeni göç ekle. Bağlantı adresini
  uygulama ayarlarından al ve `alembic.ini` içindeki `sqlalchemy.url` alanını boş bırak.
  Bütün göçler tek işlemde çalışır. PostgreSQL'de ilk ifade `pg_advisory_xact_lock` olduğundan aynı anda açılan
  API süreçleri göçleri sırayla uygular. Göçte veya `env.py` içinde ara commit yapma, kilit erken düşer.
  `0003_fk_indexes` göçü `sightings.observation_id`, `item_references.item_id` ve `anchors.room_id` indekslerini ekler.
  `0004_reference_bbox` ile `item_references.bbox`, `0005_book_candidates` ile `observations.book_candidates`
  boş kalabilen JSON sütunlarıdır. Adaylar yalnızca gerektiğinde yüklenir.
- `backend/app/jobs.py`: iki RQ kuyruğu. Worker kuyrukları `voice visroom` sırasıyla dinler ve sıra önceliktir:
  kullanıcının beklediği ses işleri fotoğraf, video ve referans işlerinden önce alınır. Süren iş bölünmez.
  `rq` her işi ayrı süreçte (fork) çalıştırır: `pipeline._vision` dahil modeller işler arasında bellekte kalmaz,
  her fotoğrafta yeniden yüklenir (ilk ölçümde ~8–12 sn/foto). Modül düzeyindeki önbellek sonraki işe taşınmaz.
  Toplu hız gerekiyorsa işi video akışındaki gibi tek iş içinde birleştir.
- `backend/app/spatial.py`: konum ilişkisi kuralları (numpy, testli). Geometri eşikleri dosyanın başında.
  "Üstünde" maskeyle bulunur, üç katman:
  1. `surface_mask` maskenin yüksekliğine göre %0–35, %30–70, %50–90 ve %60–100 bantlarını sırayla dener.
     En az 50 pikselden hesaplanan ilk geçerli yatay düzlem seçilir. Ters derinlikte `by = b·H/span > 1e-9`
     aranır. Eşik yalnızca yuvarlama payıdır. X eğimi sınırlanmaz. Sabit derinlikte yön aranmaz.
     Üst bantta `by <= 1e-9` ve o bantta en az %50 uyum varsa duvar pikselleri sonraki bantlardan çıkarılır.
     Normalde tüm maskenin en az %20'si düzleme uymalıdır (oda1'de tabla %21). Duvar çıkarıldıysa
     hem kalan piksellerin en az %50'si hem tüm maskenin en az %12'si de yeterlidir.
     Düzlem yoksa `None` döner. Maske yalnızca duvar doğrulandıysa boşaltılır, aksi halde korunur.
  2. `support_score`: eşyanın taban noktaları yüzeyin dış bükey zarfında mı + taban derinliği düzleme uyuyor mu.
     Zarf içi oranı düşük ama düzlem uyumu çok iyiyse de kabul (örtülü köşe).
  3. `support_chain` + `contact_score`: masada duran şeyler (config `support_prompts`: klavye, kitap, şişe...)
     destek bölgesine eklenir; eşya bu bölgeye kısa boşlukla değiyorsa ve aradaki derinlik yolunda sıçrama
     yoksa (aynı yüzey) "üstünde". Duvar dibindeki laptop: masa → klavye → laptop.
  Tek kayıtlı çapa için worker, `app.degerlendir` ve `app.kesfet` aynı `select_anchor_parts` işlevini kullanır.
  Masa ve sehpada ilk aday maskesizse diğer maskeli adaylar da incelenir. Geçerli yatay düzlemi olan en güvenli aday seçilir.
  Örtüşen parçaların yeni piksellerinde ana düzleme göre ortanca hata en çok derinlik aralığının %8'i
  olmalı ve yeterli piksel varsa yatay yüzey bulunmalı. Böylece duvar ve ayrı sehpa masaya katılmaz.
  Destek zinciri birleşik maskeden yüzeyi yeniden çıkarır.
  Kitaplıkta (`shelf=True`) düzlem aranmaz. Örtüşen parçanın maskesi ile güncel birleşik maskenin
  ortanca derinlik farkı görüntünün derinlik aralığının en çok %25'i olabilir. Derinlik yoksa veya
  maskelerden biri eksik ya da boşsa kutuların örtüşmesi yeterlidir.
  Yakın çekimde yalnızca kitaplığın üst yarısı tespit edilirse worker `unload_detector` öncesinde `imgsz=640` yedeğini dener.
  Destek istemleri eşyalarla AYNI geçişte tespit edilmez (YOLOE kutuya tek sınıf verir; "bottle" "water bottle"ı çalar).
  Maske yoksa eski kutu kuralları. Bilinen sınır: masanın ARKASINDA kalan nesne (görünen alt kenarı masanın
  arka kenarı) 2B'de masanın arka kenarında duran nesneden ayırt edilemez.
  **Ölçülerek elenen fikirler (tekrar denenmemeli):** temas şeridinin masa pikseli olması (dağınık masada çöküyor),
  düzlemi bütün masaya uydurup uzak uca uzatmak (yatık açıda doğrusal değil), temas noktasında yerel düzlem
  (dağınık yüzey düzlemsel değil), satır genişliğiyle ayakları kesmek (dağınıklık deliklerinde tetikleniyor),
  piksellerin üst yarısına düzlem uydurmak (büyük halı düzlemi çekiyor), "altında / üstünde" ayrımını
  ters derinliğin işaretiyle yapmak (işaret tutarsız).
- VLM yedeği (`backend/app/worker/vlm.py`): geometri "üstünde" demediyse ve eşya çapanın kutusuyla 2B'de
  örtüşüyorsa (`spatial.vlm_candidate`), seçilen görsel modele kırmızı kutulu fotoğrafla evet/hayır
  sorulur. Önce worker'ın GPU modelleri boşaltılır; Ollama `OLLAMA_MAX_LOADED_MODELS=1` ile tek model tutar.
  Geometri "üstünde" dediyse VLM'e sorulmaz (oda setinde geometri %100).
  Bir gözlemdeki bütün VLM çağrıları `VLM_BUDGET_SECONDS=300` süresini paylaşır. Süre dolunca kalan çağrılar atlanır.
- Ayrı eşya modeli yalnızca `VLM_PROVIDER=openai_compat` ve dolu `ITEM_VLM_MODEL` ile etkindir.
  `/status` yalnızca `item_vlm_enabled` bayrağını verir. Model doluysa `OPENROUTER_API_KEY` gerekir.
  `ITEM_VLM_BASE_URL` varsayılanı `https://openrouter.ai/api/v1`. `ask_on`, `find_missing_items` ve `check_suggestion` ilk
  denemede eşya modelini, hata olursa ikinci denemede ana modeli kullanır. `find_reference` içinde
  aramayı eşya modeli, bulunan kutunun onayını her zaman ana model yapar. Onayı eşya modeline verme: aynı 14 doğru
  karede beş turda 11-13, ana model beşinde de 14 bildi. Aramada ağ veya HTTP hatası, zaman aşımı ya da bozuk
  yanıt gelirse aramayı ana model yapar. İstemler iki düzende aynıdır. Yalnızca eşya modeline giden oda fotoğrafını
  `item_photo` ile kısa kenarı 1024 olacak şekilde 32'nin katlarına küçült. 768'de termos kaçtı, ana modelin görselleri değişmez. Geçerli ret veya boş sonuç hataları sıfırlar. `JobTimeoutException` aynen yükselir.
  Eşya isteği en çok 30 sn ve kalan bütçe kadar bekler. Aynı `vlm_budget` içinde art arda iki eşya sorusu
  başarısız olursa bir kez uyar ve gözlem veya taslak sonuna kadar ana modeli kullan. `VlmPool` her işe
  `copy_context()` ile aynı bütçeyi taşır. Uyarı ve hata sayacını kilitle koru. İki hata sonrasında geç
  gelen başarılı bir yanıt eşya modelini yeniden açmaz. `JobTimeoutException` ana iş parçacığında yükselir,
  bekleyen işleri iptal et. Kitap okuma, liste temizleme ve
  metin yanıtlarında eşya modelini kullanma. Geri dönüş için `ITEM_VLM_MODEL=` değerini boş bırakıp
  `docker compose up -d api worker` çalıştır.
- Eksik eşya taraması `VLM_MISSING_ITEMS_ENABLED=false` ile kapalıdır ve ek çağrı maliyeti yoktur.
  `VLM_ENABLED` ayarından bağımsızdır. Açıldığında YOLOE'nin hiç bulamadığı adaylar fotoğraf başına
  tek JSON isteğinde sorulur. Referanslı eşyalar, kitaplar, yığın üyeleri ve ortak istemli adaylar hariçtir.
  `_missing_items` son bilinen konumu başka odada olanları (`catalog.elsewhere`) da eler.
  Hiç görülmemiş veya son yeri bu oda olan eşyalar aynı kurallarla sorulur.
  `VIDEO_MAX_MISSING_VLM_FRAMES=5` taramayı en net beş uygun kareyle sınırlar. `0` yalnızca videoda taramayı kapatır.
- Referansla arama varsayılan olarak kapalıdır. `VLM_REFERENCE_SEARCH_ENABLED=true`, `VLM_PROVIDER=openai_compat`
  ve pozitif süre bütçesi birlikte gerekir. `/status` bu koşulların sonucunu `vlm_reference_search_enabled` ile verir.
  `Vision.unload()` sonrasında ortak `vlm_budget` içinde, konum doğrulamasından önce çalışır. İki arama ve
  `VLM_ENABLED` bağımsızdır. Kitap olmayan, gömmesi olan ve hiçbir karede tespit edilmeyen eşyalar adaydır.
  Çapa yoksa sorma. Videoda eşya başına en net `VIDEO_MAX_MISSING_VLM_FRAMES` kareyi sırayla dene.
  İlk kabulde dur. `0` videoda iki aramayı da kapatır. `_find_references` en çok altı farklı eşyayı
  paralel arar. Oturum, ORM nesneleri ve referans kesitlerinin hazırlanması ana iş parçacığında kalır.
  Örtüşme denetimi, `_locate`, `sightings` ve `uncertain` yazımları ana iş parçacığında artan eşya
  kimliğiyle yapılır. Örtüşme varsa yalnızca o eşyanın sonraki karesinden devam et.
  `worker/vlm.py` içindeki iki ölçülmüş istemi koru. Kimlik sırasından eşit aralıklarla en çok dört referans
  kesiti seç. Önce oda görüntüsünde bul (en az 80/100 ve özgün görüntüde en az 8×8 piksel), sonra her yanda
  %15 payla alınan kesiti aynı referanslarla doğrula. Başka bir eşya veya çapayla IoU ≥ 0,50 ise reddet.
  `with_depth`, `_locate`, konum doğrulaması ve video oylaması ortak kalır. Konum belirsizse kaydetme.
  Konum doğrulansa da `detail.source=vlm_reference` ve güven 0,70 kalır. Kanıt kutusu özgün koordinattadır.
- Kitap sırtları için `worker/vlm.py` VLM'e katalog göndermeden açık OCR uygular
  (Ollama'da `num_predict=512`, `repeat_penalty=1.2`). Boş katalogda yerel okuma ve yığın okuması yapılmaz.
  `textmatch.match_spine_titles`
  Türkçe harfleri katlar, tam metni ve kayan kelime pencerelerini ad ve takma adlarla karşılaştırır.
  Eşiği geçen iki farklı kitabın puan farkı 0,05'ten küçükse eşleşme elenir.
  Dikey sırtlarda (`gx/gy >= 1.15`) yalnızca raf şeridi OCR öncesinde saat yönünün tersine 90° döndürülür.
  Aranan kitap varsa ve bu yön hiçbir kayıtlı kitapla eşleşmezse ters yön de denenir.
  Aynı kitap aynı çapa ve ilişkide iki bantta okunursa tek konum tut, kat yazma. Çapalar çelişirse ele.
- Yalnızca `VLM_ENABLED=true` ve `VLM_PROVIDER=openai_compat` birlikteyken, aranan kitap olmasa da
  bulunan rafların bantlarını oku. `pipeline.read_shelf_bands` aynı okumadan ham satırları ve eşleşmeleri alır.
  Masadaki yığınları listeye katma. Videoda en çok üç kareyi kullan. Gözlem başına ilk 300 satırı
  aynı `vlm_budget` içinde tek metin isteğiyle `cloud_vlm_model` modeline gönder. Yalnızca bozuk yanıtı
  bir kez yinele. `book_candidates.py` içindeki istemi koru. Raf katı özgün fotoğrafta `MIN_BAND_HEIGHT` (600 px)
  altındaysa hiçbir kitap hazır seçilmez (`readable=false`): sırtlar okunmayınca model gerçek kitap adları uyduruyor.
  Kesik kitaplıkta görünen kat sayısı bilinmediği için `MIN_CLIPPED_WIDTH` (1600 px genişlik) de yeterlidir. Başlığın her kelimesi bildirilen satırlarda
  geçmeli. Aynı adlı farklı yazarları ayır. Aynı rafta kat çelişirse katı, raflar çelişirse konumu boş bırak.
- `GET /observations/{id}/books` adayları güncel çapa adıyla verir. Kayıtlı ad ve takma adlarla
  `spine_key` üzerinden tam eşleşenleri gösterme. `books.js` emin olunanları seçili sunar.
  Aynı yola POST ile 1–200 farklı anahtar ve düzenlenmiş ad gönderilir. `observation_books.py`
  gözlemi kilitler, adları tekrar kontrol eder ve eklenen anahtarları `added` ile işaretler.
  Çapa yoksa yalnızca eşya oluştur. Varsa gözleme bağlı `inside` konumu aynı işlemde yazılır.
- Tespit istemleri virgülle eşanlamlı alabilir (`textmatch.prompt_list`): "bottle, plastic bottle". Kelime seçimi
  çok önemli: "water bottle" 3/6, "bottle" 6/6; "notebook" laptop ile karışıyor, "open notebook" daha iyi.
- `backend/app/textmatch.py`: Türkçe ad eşleştirme (ekler, ünsüz yumuşaması) ve "üstünde / en alt rafta" ayrıştırma.
  `parse_placement` cümledeki asıl çapayı, ilişkiyi ve komşuları bulur, belirsizse `None` döner.
  Elle bildirim, sesli not, eşya ve yığın eklerken verilen `where` aynı `main._manual_sighting` yolundan yazılır.
  Çapa veya ilişki belirsizse 422 döner. `room_mentions` tam oda adlarını bulur, daha uzun eşya ve mobilya
  adlarının içindeki sözcükleri ayırır. Birden çok farklı oda geçerse 422 `multiple_rooms` döner.
  Mesaj odaları ilk geçtikleri sırayla listeler. Bu kontrol sesli notta oda seçiminden önce de uygulanır.
  Söylenen tek oda seçili odadan farklıysa 422 `room_mismatch` döner. Yanıtta iki odanın adı ve kimliği bulunur.
  Her iki hatada da hiçbir kayıt oluşmaz. Sesli notta eşya adının tamamı geçmelidir,
  kısmi ad eşleşmesi yalnızca `/ask` içindir.
- `backend/app/whereabouts.py`: son görüldü / en sık görüldü sorguları ve LLM'e giden olgu metni.
  `last_seen` ve `most_frequent` yalnızca `relation` ve `anchor_id` alanları dolu kayıtları okur
  (`anchor_id.is_not(None)`): konumu eksik bir kayıt önceki doğru konumu gölgelemez.
  Birden çok oda varsa hızlı yanıt ve olgularda son yer ve her sık görülen yer odasıyla yazılır.
  `locative` ek üretemezse oda adı paranteze alınır. Tek odada eski metin korunur.
- `backend/app/llm.py` içinde `prepare_answer` olguları getirir. API oturumu kapatıp `complete_answer` çağırır.
  LLM yalnızca kayıtlı olgulara dayanmalı, konum uydurmamalı.
  `POST /ask` ve `POST /voice/ask` tek eşyanın son konumunu soran basit sorularda LLM'siz `quick=true`
  döner. Metni `POST /ask` ile `use_llm=true` göndererek modele sorabilirsin. “Masanın üstünde ne var?”
  gibi çapa sorguları her zaman LLM'sizdir ve `quick=false` döner. Oda belirtilirse yalnızca o oda aranır.
  Oda belirtilmezse farklı odalardaki adaş çapalar (`name_key`) oda oda yanıtlanır. Kanıtlar da bu sıradadır.
  Aynı odadaki adaşlar veya farklı adlı birden fazla aday belirsiz kalır.
  Bulut LLM çağrısı GPU kilidi almaz. LLM ve VLM için ortak bulut istemcisi `backend/app/cloud_ai.py` dosyasındadır.
- `backend/app/worker/`: GPU işleri (`vision.py` modeller, `pipeline.py` akış, `matching.py` eşleştirme).
  `pipeline._detect_frame` fotoğraf ve seçilen her video karesi için ana geçiş, destek geçişi, mobilyaya ikinci bakış,
  kesik kitaplık yedeği ve TV ünitesi sırasını izler. `vision.second_look` raflı çapaların ve eşyaların istemleri
  çıkarıldıktan sonra kalan tüm çapa gruplarını tek geçişte arar. Uygun istem yoksa geçişi atla.
  `detect_furniture` uzun kenarı en çok `LOW_RES_SIDE` olan görüntüde `imgsz=640` ile çalışır.
  `carpet` ve `rug` yalnızca çeldiricidir. Kutular ve maskeler `_enlarge` ile çalışma boyutuna döner.
  `merge_furniture` her çapanın eşanlamlıları içinde `box_iou >= SAME_OBJECT_IOU` ise güveni yüksek kutuyu,
  eşitlikte ilk geçişi tutar. Farklı çapalara ait adayları `_match_frame` ayırır. Yatak onayı yalnızca
  `bed` ikinci geçişe girdiyse uygulanır. `app.degerlendir` ve `app.kesfet` masa modunda `desk, table`,
  `app.kesfet --oda` raf dışındaki çapa grupları için aynı `second_look` işlevini kullanır.
  Yığın sayısı eşleşmesi için tek aday gerekir. Çok odada `stack_matches_room` ayrıca tüm üyelerin
  yarısından fazlasının son bilinen konumunun taranan odada olmasını arar. Eşitlik veya yetersiz bilgi
  durumunda uyarı yazılır ve kitaplar sırt okumaya kalır. Katalog `latest_rooms` ile üye odalarını tek
  sorguda alır. `last_seen` ile aynı `KNOWN_LOCATION` ve `NEWEST_FIRST` kullanılır.
  H2+ takviyeleri fotoğraf, video ve `app.degerlendir` için varsayılan olarak kapalıdır.
  `NOTEBOOK_SPECIALIST_WEIGHTS` defter uzmanını (eşik 0.25), `WEAK_OPENVOCAB_WEIGHTS` mikrofon ve kulaklık
  kutusu için açık sözlüklü modeli (eşik 0.50) açar. Boş yol ilgili modeli kapatır. Dosya yoksa uyarıyla atlanır.
  `needed_specialist_prompts` yalnızca ana istemlerde istenen ve karede hiç bulunmayan grupları seçer.
  `earbuds` ve `earbuds case` ayrıdır. Defter ilk istenen defter adıyla eklenir. Bağlam tespitleri eklenmez.
  `Vision.supplement_weak_frames` önce defter uzmanını, sonra açık sözlüklü modeli gereken karelerde çalıştırır.
  Her model ve metin gömmeleri sonraki model yüklenmeden önce boşaltılır. İki dedektör aynı anda bellekte tutulmaz.
  **Görsel denetim kararı:** canlıda yalnızca kutuları gözle doğrulanan `visroom-notebook-seg.pt` önerilir
  (`NOTEBOOK_SPECIALIST_CONF=0.30`, kod varsayılanı 0.25). `WEAK_OPENVOCAB_WEIGHTS` boş kalır: model puanı artırsa da
  yanlış yeri işaretliyordu (masa ayağı veya telefon → mikrofon, kapak → kulaklık kutusu).
  `box_iou >= 0.5` (`spatial.SAME_OBJECT_IOU`) olan kutular tek nesnedir ve birlikte tüketilir. Aynı nesne iki istemle
  bulunsa da iki eşyaya veya iki çapaya yazılmaz. Aynı istemi paylaşan çapalardan birinin bile gömmesi eksikse
  ayırt edilemezler, grup uyarıyla atlanır.
  `seen_at` işleme anı değil çekim zamanıdır (`pipeline._capture_time`): fotoğrafta EXIF, videoda `creation_time`,
  yoksa `obs.created_at`. 2000 öncesi ve 5 dakikadan fazla gelecekteki zamanlar geçersiz sayılır.
  `embed_reference` önce `imgsz=640` veya ayar daha düşükse o değeri dener ve kutuları güven, alan ve merkeze yakınlığa göre puanlar.
  Gömme ile birlikte özgün koordinattaki kutuyu yazar. Tespit yoksa tüm görüntünün kutusunu yazar.
  `bbox` boşsa bilgi satırı yaz ve o referansı buluta gönderme. Eski referansları `app.referans_kutulari` ile kuyruğa al.
  Aynı eşyada SHA-256 özeti aynı dosya ikinci kez kaydedilmez (`reference_files.py`): uç var olan referansı döndürür, kurulum
  onayı kesiti atlar. Eski kopyaları `app.referans_tekille` siler, gömmesi olan küçük kimlik kalır.
  DINOv2 gömmesinde uzun ince eşyaların uçları kesilmesin diye `vision.pad_square` kırpmaları gri dolguyla kareye tamamlar.
- `backend/app/worker/speech.py` Türkçe sesi yerel `faster-whisper medium` ile yazıya döker.
  Yalnızca worker `EXTRAS="[vision,speech]"` ile kurulur. CUDA'da model `visroom:gpu_lock` altında çalışır,
  öncesinde Ollama boşaltılır. İş sonunda Whisper bellekten çıkarılır. Otomatik seçimde CUDA
  `int8_float16` için yaklaşık 2 GB VRAM planlanır. CUDA yoksa veya çalışma hatası verirse CPU `int8` kullanılır.
  Baştan CPU seçilirse kilit alınmaz ve Ollama boşaltılmaz.
  Ağırlıklar kalıcı `/root/.cache/whisper` klasöründedir.
- `POST /voice/ask` metni `/ask` ile aynı akışta yanıtlar. `POST /voice/note` kayıtlı tek eşya, oda, çapa ve ilişki
  belirlenirse `ObservationSource.voice` ile konum ekler. Oda seçiminde `room_id`, söylenen oda adı,
  çapaların işaret ettiği tek oda ve kayıtlı tek oda sırasıyla değerlendirilir. API geçici ses dosyasını
  hata ve zaman aşımı dahil her durumda siler. Web arayüzü mikrofon veya ses dosyası kabul eder.
- `POST /observations/video` seçili odanın videosunu yerel diske kaydeder (varsayılan 100 MB).
  Seçenek A+ için `worker/video.py` FFmpeg ile saniyede 2 kare örnekler. İlk 60 adaydan netlik ve
  görüntü farkına göre en fazla 10 anahtar kare seçer. Geçici JPEG'ler hata durumunda da silinir.
  `select_keyframes` netlik eşiği için en az 5 karede 90. yüzdeliği, daha az karede veya yüzdelik sıfırsa en yüksek puanı kullanır.
  `pipeline._process_video` GPU kilidi altında Ollama'yı bir kez boşaltır. Tüm karelerde `_detect_frame`
  → `unload_detector()` → isteğe bağlı H2+ → tespitli karelerde derinlik → `unload_depth()`
  → tüm karelerde geometri ve DINOv2 → `Vision.unload()` → gerekirse seçilen VLM sırasını izler.
  Kitap sırtları için kapsama alanına, eşitlikte netliğe göre en fazla 3 kare okunur.
  Oylamadan sonra `video_twins` ortak istemli iki eşya aynı çapa ve ilişkideyse ve hiçbir karede iki ayrı kutuyla
  birlikte görülmediyse yalnızca birini tutar (kare sayısı, güven, küçük kimlik). Kitaplar ve kutusuz kayıtlar hariçtir.
  `consolidate_video_sightings` konumu belirsiz tespitleri ve en çok oyu eşit alan çelişkili
  konumları eler. Her eşya için en fazla bir kayıt üretir (`video_frames`, `video_total_frames`).
- `0002_sighting_evidence` göçü `sightings.evidence_path` sütununu ekler. Eski kayıtlar `NULL` kalır.
  Worker VLM ve video oylamasından sonra her eşyanın kendi karesini PIL ile `MEDIA_DIR/evidence/` altına çizer.
  Eşya kutusu orijinal ölçektedir. Yalnızca çapa kutusunu `frame.to_orig` ile ölçekle.
  Çizim hatasında konumu koru. İşlem geri alınırsa yalnızca yeni JPEG'leri sil.
- `backend/app/media.py` EXIF ve HEIC okumayı, JPEG önizlemeyi ve medya dizini denetimini paylaşır.
  API yalnızca yerel görsel adreslerini döndürür. `/ask` ve `/voice/ask` için `evidences` son konumla aynı
  kayda aittir. Görseller ve adresleri LLM istemine eklenmez.
- `VIDEO_DELETE_RAW_AFTER_PROCESS=false` varsayılandır. Açılırsa worker yalnızca `done` kaydı
  başarıyla tamamlandıktan sonra ham videoyu siler. Temizlik hatası durumu ve kanıtları değiştirmez.
- `app.medya_temizle` elle çalıştırılır. `--days` verilmezse `MEDIA_RETENTION_DAYS` kullanılır (0 kapalı).
  Yolları `resolve_media_path` ile denetle. Referansları, kuyruktaki dosyaları, her eşyanın son bilinen
  konum kanıtını ve bunlarla paylaşılan dosyaları koru. Satırları silmeden yalnızca dosya yollarını boşalt.
- `web/index.html` arayüz kabuğudur. FastAPI yalnızca `/` yanıtına CSP ekler. `/assets` altında
  `web/assets/app.css` ve ES modüllerini doğru MIME türü, ETag ve `Cache-Control: no-cache` ile sunar.
  Derleme, CDN ve satır içi betik veya stil yoktur. Sunucu metinlerini `textContent` ile yaz.
  Görseller için yalnızca `format.js` içindeki yerel adres denetiminden geçen yolları kullan.
- `app.js` hash yönlendirmesini, ekran başına AbortController ve sistem durumunu yönetir.
  Ekranlar `home.js`, `item.js`, `scans.js`, `scan.js`, `rooms.js` ve `room.js` dosyalarındadır.
  Ortak istek, form, hata ve silme davranışları `api.js`, `forms.js`, `dom.js` ve `format.js` içindedir.
  Eşya eklerken ortak istemli kayıtlı eşya varsa fotoğrafları ona ekleme veya yeni eşya seçimi zorunludur, hazır seçim yapma.
  `voice.js` ekran kapanırken mikrofonu bırakır. Gizlilik metni `/status` gelmeden sağlayıcı varsaymaz.
  Tara ekranında birden çok oda varsa her ziyarette yeniden seçim gerekir. Tek oda seçili gelir.
  Sesli notta “Söylediğim oda” varsayılanı `room_id` göndermez. Yalnızca `room_mismatch` için söylenen odayı
  seçip yeniden gönderme düğmesi çıkar. `multiple_rooms` mesajı konum cümlesi alanında, bu alan yoksa form sonunda görünür.
- Yaşayan oda için `places.js` DOM kullanmadan son konumları gruplar. Raf katını `PlaceOut.shelf_level` verir.
  Kitaplığın bütün katlarında toplam 8'den fazla ayrı kitap varsa (`crowdedShelf`) her kat tek sıra ince, bağlantısız
  sırtla çizilir, sırtlar raf genişliğine göre daralır ve 60'tan sonra yeni sıraya geçer. Bağlantılar
  "Kitapların adları" listesindedir. `drawings.js` SVG çizimlerini, `scene.js` bağlantıları ve bulucu çerçeveyi üretir. Yeşil eşya,
  camgöbeği çapa anlamındadır. Hareket azaltma seçiminde çerçeve doğrudan hedefte görünür.
- `#/odalar/kur` ve `#/odalar/kur/{taslak}` ekranları `setup.js` içindedir. `POST /room-drafts`
  1–3 `images` veya tek `video` alır. Mevcut odaya eklerken `room_id` gerekir. `drafts.py` yüklemeleri,
  kareleri ve atomik yazılan `draft.json` dosyasını `MEDIA_DIR/setup/<uuid4 hex>/` altında tutar. 30 dakikayı geçen
  etkin taslakta `stalled=true` döner. Yeni yükleme ve `medya_temizle` 24 saatten eskileri temizler.
- API videoyu çözmez. Taslakta `video` yerel dosya adıdır, eski taslaklarda `None` olur. Yanıtta
  yalnızca `video` bayrağı bulunur. `photos` videoda kareler hazır olana kadar boştur. `discover_room`
  GPU kilidinden önce `worker/video.py` içindeki ortak `keyframe_options` ve `extract_keyframes(stream=True)`
  ile en çok `min(video_max_frames, 10)` kare seçer. Her kareyi tek tek JPEG kalitesi 92 ile yaz ve bırak.
  Yarım kalan kareleri sil. İptal edilmiş taslağı yeniden oluşturma. Seçilen karelerin tamamını işle.
  `photos/{n}` için arayüz yalnızca 0–9 kabul eder. Önerisi olan kareleri özgün numarayla göster.
- TV ünitesi kendi adıyla neredeyse bulunmaz. `vision.find_tv_stand` görüntüyü 1280 px'e küçültüp `imgsz=640` ile `tv`
  arar ve hemen altındaki geniş mobilyayı ünite sayar (`spatial.furniture_under_tv`). `tv` bilgisayar ekranını da bulur:
  üstünde klavye veya fare, önünde sandalye duran mobilya elenir. Tarama bunu yalnızca odada tek bir TV ünitesi
  kayıtlıysa yapar. Ayarda kullanılmayan 160 karede 5 öneriden 3'ü doğruydu, bu yüzden öneri hazır işaretli gelmez.
  Eşikler 1280 px'te ölçüldü, 2048 px'ten doğrudan geçişte kareler kaçtı. Televizyon kadrajda değilse ünite bulunamaz
  ve üstündeki eşya yandaki mobilyaya yazılabilir.
- Referanssız eşyanın son bilinen yeri başka bir odaysa yeni odaya ancak tespit güveni en az 0,50 ise yazılır
  (`MOVE_ROOM_CONFIDENCE`). Aynı odada veya ilk görülüşte eşik değişmez.
- `worker/discovery.py` GPU kilidi altında yalnızca yerel YOLOE çalıştırır. Kilit altında derinlik,
  gömme veya VLM çağrısı yapma. `kinds.py` ve `places.js` içindeki ad, tespit istemi ve çizim türünü eş tut.
  `detect_photo` ana geçişe ek olarak `vision.detect_furniture` ile raflar dahil tüm mobilyaları arar.
  Bu geçişte yalnızca `carpet` ve `rug` çeldiricilerini ekle. Eşya istemlerini ana geçişte tut.
  Mobilya kutularını aynı ölçeğe getir ve `unique_boxes` ile tekilleştir. Desenli halı büyük
  karede yatak sanılıyor: oradaki yatak küçük karede onay ister, küçük karedeki yatak tek başına yeterlidir
  (`vision.without_rug_beds`, 65 salon karesinde küçük geçiş hiç yanlış yatak vermedi). TV geçişi ayrıdır.
  Yatak başlığı 0,78 güvenle sandalye sanılıyor ve "headboard" istemi hiç puan almıyor. `spatial.is_headboard` yatağın üst
  kenarında biten ve en az 0,7'si kadar geniş "sandalyeyi" eler (`vision.without_headboards`, kurulum ve tarama ortak).
  `unique_boxes` mobilya ile eşyayı ayrı tekilleştirir: üstündeki çanta sandalyeyi eliyordu. Çeldiriciler ikisini de eler.
  Eşya karesini seçerken kutu sayısını `MAX_ITEMS` ile sınırla. Eşitlikte en yüksek güven puanını kullan.
  Kitap ve klavye yalnızca çeldiricidir. Liste ve hazır seçim eşikleri `kinds.py` içinde tür bazındadır.
  Varsayılan 0,35 / 0,50, kitaplık 0,25 / 0,40, koltuk 0,30 / 0,50. TV ünitesi 0,30 ve dolap 0,40
  puanla listeye girer, asla hazır seçilmez. Kitaplık için yalnızca `bookshelf, shelving unit` kullan.
  Orta sehpa (`coffee table`) ve sehpa (`stool`) ayrıdır. `matched_prompt` eşleşen kelimedir.
  Termos türünde yalnızca `thermos` eşleşmesi Termos adını alır, diğerleri Su şişesi olur.
  Kesik veya fotoğrafın binde birinden küçük eşyalar ve kayıtlı eşyalarla ortak istemli öneriler
  kullanıcı seçimini bekler. Kesik mobilya seçilebilir. Mobilyada tür başına en güvenli tek kutuyu
  göster. `seen_count` tek karedeki en yüksek sayıdır. Bu sayı başka kareye aitse `seen_photo_index` ver.
- `SETUP_CHECK_ENABLED=false` varsayılandır. Yalnızca `true` ve `VLM_PROVIDER=openai_compat` birlikteyken
  `/status` içinde `setup_check_enabled=true` olur. Yükleme ekranında kesitlerin onaydan önce gideceği
  hizmeti açıkça belirt. Kapalıysa kurulum buluta istek yapmaz. Denetim açıksa `discover_room` yalnızca
  öneriler hazır olduktan ve dedektör ile GPU kilidi bırakıldıktan sonra kesitleri gönderir. Taslağa özel 60 sn bütçeyi en çok
  sekiz paralel istek paylaşır. Öneri başına bir kez sor, yalnızca ayrı eşya modeli hata verirse ana modele dön.
  Özgün karede kutunun uzun kenarının %40'ı kadar her yanda pay bırak. Kesitin uzun kenarını 320–640 px
  aralığına getir, kırmızı kutu çiz ve JPEG 90 gönder. `kinds.CHECK_LABELS` ve `vlm.check_suggestion`
  istemini koru. Sıcaklık 0, `max_tokens=200`. Geçerli yanıtta `check_object` en çok 40 karakterdir.
  Karanlık kesitlerde tuhaf adlar üretebildiği için arayüzde gösterme, yalnızca genel notu yaz.
  `correct=false` ise `check=doubt` ve `selected=false` olur. Arayüzde grubun sonunda notla göster, seçime izin ver.
  `check=ok` yalnızca `kinds.CHECK_SELECTS` türlerini (sandalye, 10 zayıf kutunun 10'u doğruydu) işaretler.
  Denetim reddettiği mobilyaya başka bir ad verdiyse `kinds.renamed_kind` yalnızca `CHECK_RENAMES` içindeki ölçülmüş çiftleri
  kabul eder. Taslakta veya odada o tür yoksa `discovery.use_checked_names` öneriyi yeni türle işaretli sunar, eski adı
  `renamed_from` alanında tutar. Eski istemi çapaya ekleme: "chair, stool" gerçek videoda sandalyedeki çantayı kaybettirdi. İstek hatasında veya bütçe dolunca öneriyi koru ve taslağı tamamla. Eski taslaklarda
  iki alan da `None` olur. İptal edilmiş taslağı geri getirme.
- `similar_items` taslak anındaki `id`, `name` ve `reference_count` değerlerini taşır. İlk benzer eşya
  varsayılan referans hedefidir, işareti kullanıcı koyar. Onayda her eşya için yalnızca `name` veya
  `item_id` gönder. Kimliği o önerinin benzerleriyle karşılaştır ve mevcut hedefleri işlemde kilitle.
  Aynı hedefe farklı kesitler eklenebilir. `item_ids` yalnızca yeni eşyaları, `reference_ids` tüm yeni
  kesitleri verir. Düğme referansları yalnızca kayıtlı eşyalara eklenen kesitler için sayar.
- Kurulumda rozet konumlarını fotoğrafın ekrandaki boyutuyla hesapla. Onaydan sonra ana ekranda
  ilgili başlığa bir kez odaklan. Taramaları oda başlığında izle, yenilemede görünür odayı yerinde tut.
- `POST /room-drafts/{id}/confirm` öncesinde veritabanına yazma. `room_setup.py` istemi ve kutuyu
  taslaktan alır. Eşya kesitlerini fotoğraf veya kareden her yanda %12 payla al. Tarama açıksa özgün
  dosyaları `observations/` altına kopyala. Video için tek `ObservationSource.video` gözlemi oluştur.
  Çekim zamanı ve kare oylaması normal video akışından gelir. Onay ve silme aynı taslağı aynı anda
  kullanamaz. Referans ve tarama işleri bu sırayla
  tek RQ grubunda kuyruğa yazılır. PostgreSQL işlem kilidi sayesinde worker yalnızca commit veya
  rollback sonrasında satırları okur. Hata durumunda yeni dosyaları kaldır ve taslağı koru.

## Komutlar
GPU'suz tam test çalıştırması `backend` içinde `python -m pytest -q -W error -p no:cacheprovider` ile **2069 passed**.
Arayüz testlerini proje kökünde `node --test backend/tests/web.test.mjs` ile de çalıştırabilirsin.
Node bulunmazsa pytest yalnızca bu adımı atlar.

```bash
cd backend && pip install -e ".[dev]" && pytest     # GPU'suz testler
docker compose up -d --build                        # tüm sistem
python scripts/deneme.py data/ornek/*.webp          # uçtan uca: kayıt + foto yükle + sonuçları yazdır
python scripts/sor.py "Cüzdanım nerede?"            # soru sor
docker compose exec api python -m app.medya_temizle --days 30 --dry-run  # silmeden önce özet
# Oda önerilerini her fotoğraf için ayrı ölç. Taslağa veya veritabanına yazmaz, _DOKUNMA.txt olan seti reddeder.
python -m app.oda_kur_dene <klasör> [--limit N]
# Bulut VLM açıkken fotoğraf başına raf listesini ve token sayılarını yazdır. Dokunulmamış setleri reddeder.
python -m app.kitap_listesi_dene <klasör> [--limit N] --levels K
# Konum doğruluğunu ölç (DB'ye yazmaz; klasörde beklenen.json gerekir). Git Bash'te başa MSYS_NO_PATHCONV=1 ekle.
docker compose exec -w /root/.cache/weights worker python -m app.degerlendir /data/ornek     # oda seti (ayar)
docker compose exec -w /root/.cache/weights worker python -m app.degerlendir /data/masalar   # masa yakın çekim seti (ayar)
docker compose exec -w /root/.cache/weights worker python -m app.degerlendir /data/masalar --tek-bakis  # yalnızca mobilyaya ikinci bakış kapalı
docker compose exec -w /root/.cache/weights worker python -m app.degerlendir /data/masalar --no-specialist  # H2+ kapalı
docker compose exec -w /root/.cache/weights worker python -m app.degerlendir /data/masalar --vlm   # + VLM yedeği
docker compose exec -w /root/.cache/weights worker python -m app.degerlendir /data/masalar --vlm-missing  # eksik eşyalar ve kapsama
docker compose exec -w /root/.cache/weights worker python -m app.degerlendir /data/test1     # DOKUNULMAMIŞ: yalnızca sonucu raporla
# test2 (2. dokunulmamış set, 20 foto) için beklenen.json henüz yok; etiketlenince aynı komutla /data/test2
# Kutusu boş referansları say. --dry-run olmadan gömme kuyruğuna ekler.
python -m app.referans_kutulari --dry-run
# Aynı eşyadaki özdeş referans dosyalarını listele. --dry-run olmadan fazlalıkları siler.
python -m app.referans_tekille --dry-run
# İki kişisel eşya ölçümü de referans/ ve pozitif/ klasörlerini kullanır. negatif_zor/ isteğe bağlıdır.
# Açık bulut izniyle iki adımlı aramayı ölç. --limit toplam fotoğraf sınırıdır. Ölçülemeyenleri ayrı say.
python -m app.degerlendir_referans <klasör> --prompts "thermos, bottle, water bottle" [--limit N]
# Kişisel eşya (DINOv2) mesafe ve eşik ölçümü. Veritabanına yazmaz.
# Eşik AYARLAYAN araçtır: _DOKUNMA.txt içeren klasörleri reddeder. Dokunulmamış setleri (test1, test2, test_coklu_aci,
# test_odalar, test_kitaplik) verme.
docker compose exec -w /root/.cache/weights worker python -m app.degerlendir_esya /data/benim_esyam/stanley_termos \
    --prompts "thermos, bottle, water bottle" --neg /data/daginik_masalar --neg /data/pc_setup [--no-draw]
docker compose exec -w /root/.cache/weights worker python -m app.degerlendir_kitaplik /data/kitaplik [--no-draw]
# Keşif: beklenen.json'u olmayan klasörü DB'ye yazmadan tara -> kesif_ozet.json, kesif_gorsel/
# Masa modu (varsayılan) ayrıca beklenen_taslak.json yazar. --oda modunda beklenen_taslak.json ÜRETİLMEZ.
# _DOKUNMA.txt içeren klasörleri reddeder.
docker compose exec -w /root/.cache/weights worker python -m app.kesfet /data/daginik_masalar [--limit 10] [--vlm] [--ciz-hepsi]
docker compose exec -w /root/.cache/weights worker python -m app.kesfet /data/odalar --oda [--limit 15] [--vlm] [--ciz-hepsi]
# DB'yi sıfırlama: `docker compose down -v` KULLANMA (~10 GB model önbelleği gider). Güvenli yol: scripts/deneme.py başı.
```

## Ortam notları (Windows + Docker Desktop)
- api/worker `PYTHONPATH=/srv`: bağlanan kod imajdaki pip kopyasından önce bulunmalı (`rq --path` sona ekler).
- Worker çalışma klasörü `/root/.cache/weights` (kalıcı volume): YOLOE ve MobileCLIP ağırlıkları buraya iner.
- LLM `qwen3:4b-instruct-2507-q4_K_M`: `qwen3:4b` sadece-düşünen sürüm, `think:false`'u yok sayar.
- Dockerfile'a `# syntax=` satırı ekleme (frontend imajı çekerken derleme askıda kaldı).
- Git Bash'te Türkçe içeren `curl -d` bozuluyor; API'yi Python betikleriyle dene.

## Kurallar
- Geometri ve metin mantığını saf fonksiyonlarda tut, test yaz. GPU kodunu ince tut.
- Yığın sırası: `position` 1 = en üst. Raf katı: 1 = en alt.
- Emin olunmayan tespitleri kaydetme (ör. yığın kitap sayısı tutmuyorsa). Yanlış konum, hiç konum olmamasından kötü.
- **Eşik, kural ve istem yalnızca geliştirme / ayar setlerinde ayarlanır:** `data/ornek`, `data/masalar`,
  `data/daginik_masalar`, `data/pc_setup`, `data/calisma_masalari_coklu/gelistirme`, `data/odalar`,
  `data/kitaplik_ev`, `data/kitaplik_instagram`.
- **5 dokunulmamış holdout seti asla ayar için kullanılmaz:** `data/test1`, `data/test2`, `data/test_coklu_aci`,
  `data/test_odalar`, `data/test_kitaplik`. Görsellerine bakma, hatalarını tek tek ayıklayıp düzeltme. Geliştirme
  bittikten sonra yalnızca sonucu raporla, aksi halde sonuç genellemeyi ölçmez. Yeni ayar ihtiyacı görülürse yeni
  fotoğrafla ayrı bir set kur.
- `app.degerlendir_esya`, `app.degerlendir_referans` ve `app.kesfet`, klasörde veya üst dizinlerinden birinde
  `_DOKUNMA.txt` varsa çalışmayı reddeder (`kesfet.guard_holdout_dir`). Bu dosyayı yeni holdout setine ekle, hiçbirinden silme.
  `app.degerlendir` ve `app.degerlendir_kitaplik` son ölçümde de kullanıldığı için reddetmez.
- Kural değiştirirken `data/ornek` ve `data/masalar` setlerini `app.degerlendir` ile ölç (biri iyileşip diğeri
  bozulabiliyor: oda2 örneği). Değişiklik kesinleşince `data/test1` setini de ölç ve yalnızca sonucunu raporla.
- **`data/test1` dokunulmamış ölçüm setidir** (1. set).
- **`data/test2` de dokunulmamıştır** (2. set, aynı kural). `data/daginik_masalar` ve `data/pc_setup`'tan görsellere
  bakılmadan `seed=42` ile 10'ar foto TAŞINDI (ayrıntı: `data/test2/_DOKUNMA.txt`). Kalan 40+40 foto ayar/keşif
  setidir (`app.kesfet`); `beklenen_taslak.json` kullanıcı onaylamadan `beklenen.json` yapılmaz.
- **`data/test_coklu_aci` de dokunulmamıştır** (3. set, aynı kural): 3 bütün masa (masa7, masa9, masa10), 9 foto.
  Masa bazında bölündü (`seed=42`): aynı masanın açıları ayar ile test arasında paylaşılmaz. Kesinlikle ayar için
  kullanılmaz (ayrıntı: `data/test_coklu_aci/_DOKUNMA.txt`).
- **`data/test_odalar` da dokunulmamıştır** (4. set, aynı kural). Pinterest'ten 50 oda fotoğrafı
  `seed=42` ile ayrıldı. Ayar için kullanılmaz. Ayrıntılar `data/test_odalar/_DOKUNMA.txt` dosyasında.
- **`data/test_kitaplik` beşinci dokunulmamış settir.** Instagram'dan 3 benzersiz gönderiye ait 20 fotoğraf
  gönderi kimliğine göre `seed=42` ile ayrıldı. `data/kitaplik_instagram` ile ortak gönderi yoktur.
  Görsellere bakma, eşik, istem veya kural ayarlama. Yalnızca geliştirme bittikten sonra genelleme
  sonucunu raporla. Ayrıntılar `data/test_kitaplik/_DOKUNMA.txt` dosyasında.
- Kural değiştirirken önce gerçek fotoğrafta ölç (bkz. `data/ornek/maske_hata_ayikla.py`), sonra sentetik maskeyle test yaz.
- `AGENTS.md` ve `CLAUDE.md` ilk satır dışında bayt bayt aynı kalmalı: birini değiştirince diğerini de güncelle.
  `backend/tests/test_repo_guards.py` bunu, `.env.example` kapsamını (`Settings` alanlarının tamamı), compose
  güvenliğini ve göçlerin modellerle uyumunu denetler. `DEVIR.md` yalnızca tarihsel arşivdir.

## Yol haritası
README.md'deki "Yol haritası" bölümüne bak ve aşama bitince işaretle.

- [x] **Aşama 3 (Ses)** — Görev 3.1 ve 3.2 tamamlandı. Yerel sesli soru ve konum notu destekleniyor.
- [x] **Aşama 4 (Video)** — Seçenek A+ ile anahtar kare seçimi, toplu GPU işleme ve çoklu kare konsensüsü tamamlandı.
- [x] **Görev 4.4** — LLM ve VLM için ayrı ayrı seçilebilen OpenAI uyumlu bulut desteği.
- [x] **Görev 4.5** — Fotoğraf ve videoda seçmeli VLM eksik eşya taraması.
- [x] **Aşama 5 (Görev 5.5)** — Fotoğraf, video ve değerlendirme akışlarında H2+ hibrit zayıf sınıf takviyesi.
- [x] **Görev 6.1** — Alembic ile sürümlü şema kurulumu ve mevcut kayıtları koruyan geçiş.
- [x] **Görev 6.2 (D10)** — Tarama ve soru yanıtlarında kanıt karesi, HEIC dahil JPEG referans önizlemeleri.
- [x] **Görev 6.3** — İsteğe bağlı ham video temizliği ve süreye göre güvenli medya saklama.
- [x] **Görev 7.1** — Türkçe konum ayrıştırma ve belirsiz konumu reddeden sıkı yazma yolu.
- [x] **Görev 7.2** — GPU kilidi ve süre sınırları, yerel istek koruması, öncelikli ses kuyruğu, `0003_fk_indexes`.
- [x] **Görev 7.3** — Yanlış konum kapıları, gerçek çekim zamanı, video ve OCR düzeltmeleri.
- [x] **Görev A1 ve A2** — Arayüz için okuma uçları, tarama durumu, hızlı yanıt, kısmi düzenleme ve korumalı silme.
- [x] **Görev A3** — Derlemesiz web arayüzü, yaşayan oda, bulucu çerçeve ve tarama takibi.
- [x] **Görev A4** — Çekimli konum başlığı, sayısal raf katı ve video kanıtından önizleme.
- [x] **Görev A5** — Çok odalı konum kaydı, oda bazında yanıtlar, yığın doğrulaması ve taramada açık oda seçimi.
- [x] **Görev A6** — Birden çok farklı oda geçen konum cümlelerinde kaydı engelleme.
- [x] **Görev A7** — Fotoğraflardan yerel öneri, canlı oda önizlemesi, kullanıcı onayı ve isteğe bağlı tarama.
- [x] **Görev A8** — Ölçüme dayalı tür eşikleri, kayıtlı eşyaya referans ekleme ve kurulum sonrası oda takibi.
- [x] **Görev A9** — TV ünitesini televizyondan bulma, halıyı yataktan ayırma, eşyayı zayıf kanıtla oda değiştirmeme.
- [x] **Görev A10** — Videonun net ve farklı karelerinden oda kurma, iki çözünürlükte mobilya bulma ve onaydan sonra aynı videoyu tarama.
- [x] **Görev A11** — Fotoğraf ve video taramasında mobilyaya ikinci bakış, ölçümde `--tek-bakis` ile karşılaştırma.
- [x] **Görev A12** — Yerelde bulunamayan kişisel eşyayı bulut VLM ile referans kesitlerinden arama ve ikinci kesitle doğrulama.
- [x] **Görev A13** — Raftan okunan kitapları tarama sonucunda gözden geçirme ve seçilenleri tek onayla ekleme.
- [x] **Görev A14** — Eşya sorularını isteğe bağlı ayrı bir bulut modeline yönlendirme ve hata halinde ana modele dönme.
- [x] **Görev A15** — Kurulum önerilerini isteğe bağlı denetleme, eksik eşya taramasında son odayı koruma ve altı eşyaya kadar paralel referans araması.
- [x] **Görev A16** — Aynı nesneyi videoda tek eşyaya yazma, eşya birleştirme, eklerken benzer eşyayı sorma ve özdeş referansları tekilleştirme.
- [x] **Görev A17** — Yatak başlığını sandalye saymama ve üstünde çanta duran sandalyeyi kurulumda önerme.
- [x] **Görev A18** — Kurulumda denetimin söylediği doğru mobilya adını kullanma.
