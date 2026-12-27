# API, veri modeli ve sorular

Bu belge `AGENTS.md` ve `CLAUDE.md` içindeki kısa kuralların ayrıntısıdır. Kod değişince burayı da güncelle.

## Uçlar ve silme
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
  Yalnızca `media_bytes` süreç içinde beş dakika saklanır. Süre `time.monotonic()` ile ölçülür.
  Aynı anda gelen istekler kilit altında tek sayımı paylaşır. Medya dizini değişince yeniden sayılır.
- `CrossSiteGuardMiddleware` tüm HTTP yanıtlarına `Cross-Origin-Resource-Policy: same-origin` ekler.
  `/assets`, reddedilen istekler ve 500 yanıtları da kapsansın diye en dışta çalışır.
- `PATCH /rooms/{id}` adı değiştirir. Ad çakışması 409 döner. `PATCH /anchors/{id}` ad, istem ve
  `shelf_levels` alır. Yalnızca raf sayısı `null` ile kaldırılabilir. `PATCH /items/{id}` ad, istem ve
  `aliases` metin listesi alır. Takma adlar `name_key` ile tekilleştirilir. Boş gövde 422 döner.
  Yalnızca gönderilen alanları yaz. Eşya istemi değiştiğinde referansları commit sonrası
  `enqueue_references` ile tek işte yeniden gömme kuyruğuna ekle. Eski gömmeleri koru.
  RedisError veya OSError durumunda düzenlemeyi geri alma, kuyruğa girmeyen referans sayısını tek uyarıda yaz.
- Tarama durumları `queued` → `processing` → `done` veya `failed`. İlk kayıtta ve her geçişte `status_at` yazılır.
  Worker ağır işten önce `processing` durumunu kaydeder. `models.is_stalled` son durumdan itibaren
  kuyrukta 6 saati, işlemde 20 dakikayı (900 saniyelik RQ sınırı ve 5 dakika pay) aşan gözlemleri belirler.
  `ObservationOut.stalled` ve silme koruması aynı hesabı kullanır. Otomatik tekrar yoktur.
- `POST /observations/{id}/retry` gözlemi kilitler. Yalnızca `failed` veya `stalled` fotoğraf ve video
  taramalarını kabul eder. Diğer durumlarda 409 `not_retryable`, `resolve_media_path` ile doğrulanamayan
  dosyada 409 `file_missing` döner. Liste ve ayrıntıdaki `retryable` için durum ve kaynak koşullarına ek
  olarak `image_path` dolu olmalıdır. Bu okumalarda dosya sistemine bakılmaz.
  Durumu `queued` yap, hatayı temizle, commit sonrası işi kuyruğa ekle. Yanıt `ObservationOut` olur.
  Redis hatasında dosya korunur, durum `failed` olur ve 503 döner. Oluşturma ve çekim zamanları korunur.
- `backend/app/removal.py` silmeleri tek commit ile tamamlar. `DELETE /rooms/{id}`, `/anchors/{id}`,
  `/items/{id}` ve `/stacks/{id}` için herhangi bir süren tarama, `/observations/{id}` için yalnızca
  hedefin süren taraması 409 `scan_active` döndürür. `stalled=true` engel olmaz. Süreler farklı olduğu
  için en yeni kayıt yarıda kalmış olsa bile diğer etkin kayıtları denetle.
  Bağlı kayıt varsa `cascade=true` olmadan 409 `has_dependents` ve yalnızca
  pozitif `counts` döner. Oda silmede çapa veya gözlem üzerinden bağlı konumları bir kez say.
  Çapa ve gözlem kendi konumlarını, eşya ayrıca referanslarını ve yığın üyeliklerini siler.
  Yığın sırasını 1'den başlat, boşalan yığını sil. `DELETE /stacks/{id}` için `cascade` gerekmez.
  `POST /items/{id}/merge` gövdesi `{"into": id}`: referans, konum, yığın üyeliği ve ad hedefe geçer, kaynak silinir.
  Ortak gözlemde güveni yüksek konum kalır. Süren taramada 409, kitap ile kitap olmayan eşyada 422 döner.
  Kitaplar ve konum geçmişi kalır, `stack_id` boşalır. `IntegrityError` durumunda geri al ve 409 döndür.
  Tek konum, çapa, oda ve referans silme dahil dosyaları commit sonrası ortak yardımcıyla kaldır. `resolve_media_path`
  ile doğrula, `Anchor.image_path` dahil paylaşılan dosyaları koru. Referans fotoğrafını yalnızca kendi kaydı silindiğinde kaldır.
- `GET /observations/{id}/books` adayları güncel çapa adıyla verir. Kayıtlı ad ve takma adlarla
  `spine_key` üzerinden tam eşleşenleri gösterme. `books.js` emin olunanları seçili sunar.
  Aynı yola POST ile 1–200 farklı anahtar ve düzenlenmiş ad gönderilir. `observation_books.py`
  gözlemi kilitler, adları tekrar kontrol eder ve eklenen anahtarları `added` ile işaretler.
  Çapa yoksa yalnızca eşya oluştur. Varsa gözleme bağlı `inside` konumu aynı işlemde yazılır.

## Veritabanı ve kuyruklar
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
  `0006_status_at` göçü saat dilimli `observations.status_at` sütununu ekler. Eski satırlar `NULL` kalır,
  süre hesabında bu satırların `created_at` değeri kullanılır.
  `0007_anchor_photo` göçü boş kalabilen `anchors.image_path` ve `anchors.bbox` JSON sütunlarını ekler.
  `0008_local_fallback` göçü `observations.local_fallback` ve `large_local_model` sütunlarını ekler. İlki bulut yanıt vermediği
  için yerel modelle yapılan taramada, ikincisi yüklerken büyük yerel model seçildiğinde (bulut hiç kullanılmaz) `true` olur. Eski satırlar `false` kalır.
  Gözlem listesi ve ayrıntısı iki alanı da döndürür. `POST /observations`, `POST /observations/video` ve taslak onayı isteğe bağlı
  `large_model` alır. `/status` içindeki `large_model_available` tuşun gösterilip gösterilmeyeceğini söyler.
- `backend/app/jobs.py`: iki RQ kuyruğu. Worker kuyrukları `voice visroom` sırasıyla dinler ve sıra önceliktir:
  kullanıcının beklediği ses işleri fotoğraf, video ve referans işlerinden önce alınır. Süren iş bölünmez.
  `rq` her işi ayrı süreçte (fork) çalıştırır: `pipeline._vision` dahil modeller işler arasında bellekte kalmaz,
  her fotoğrafta yeniden yüklenir (ilk ölçümde ~8–12 sn/foto). Modül düzeyindeki önbellek sonraki işe taşınmaz.
  Toplu hız gerekiyorsa işi video akışındaki gibi tek iş içinde birleştir.
  `enqueue_references(ids)` boş listede iş açmaz; dolu listede kimlikleri `300 + 30 * len(ids)` saniyelik süre sınırıyla
  tek `embed_references` işinde sıraya ekler. `enqueue_reference(id)` tek referans için kalır.
  `enqueue_setup` referansları tek iş olarak ilk sıraya, gözlemleri arkasına koyar.

## Metin, konum ve yanıtlar
- `backend/app/textmatch.py`: Türkçe ad eşleştirme (ekler, ünsüz yumuşaması) ve "üstünde / en alt rafta" ayrıştırma.
  `parse_placement` cümledeki asıl çapayı, ilişkiyi ve komşuları bulur, belirsizse `None` döner.
  Elle bildirim, sesli not, `POST /items` ve `POST /stacks` ile verilen `where` aynı `main._manual_sighting` yolundan yazılır.
  `POST /items` ve `POST /stacks` uçlarında `where` boşluk dışında metin içeriyor ve `room_id` yoksa hiçbir kayıt veya dosya
  oluşturulmadan 422 `room_required` (`field="room_id"`) döner; yalnızca boşluktan oluşan `where` yok sayılır.
  Bir yığının konumları tek `Observation(source=manual)` satırında toplanır.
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
- Adı "Zemin" veya "Duvar rafı" olan çapada `on` ilişkisi `describe` ve `place_title` içinde "yerde" ve "duvar rafında"
  diye yazılır (`spatial.surface_phrase`). Çapanın adı değişirse genel kural geçerlidir. "Zeminde ne var?" sorusu çalışır.
  Konum cümlesinde "yerde" sözcüğü tanınmaz, "zeminin üstünde" yazılmalıdır.
- `backend/app/llm.py` içinde `prepare_answer` olguları getirir. API oturumu kapatıp `complete_answer` çağırır.
  LLM yalnızca kayıtlı olgulara dayanmalı, konum uydurmamalı.
  `POST /ask` ve `POST /voice/ask` tek eşyanın son konumunu soran basit sorularda LLM'siz `quick=true`
  döner. Metni `POST /ask` ile `use_llm=true` göndererek modele sorabilirsin. “Masanın üstünde ne var?”
  gibi çapa sorguları her zaman LLM'sizdir ve `quick=false` döner. Oda belirtilirse yalnızca o oda aranır.
  Oda belirtilmezse farklı odalardaki adaş çapalar (`name_key`) oda oda yanıtlanır. Kanıtlar da bu sıradadır.
  Aynı odadaki adaşlar veya farklı adlı birden fazla aday belirsiz kalır.
  Bulut LLM çağrısı GPU kilidi almaz. LLM ve VLM için ortak bulut istemcisi `backend/app/cloud_ai.py` dosyasındadır.
- `POST /voice/ask` metni `/ask` ile aynı akışta yanıtlar. `POST /voice/note` kayıtlı tek eşya, oda, çapa ve ilişki
  belirlenirse `ObservationSource.voice` ile konum ekler. Oda seçiminde `room_id`, söylenen oda adı,
  çapaların işaret ettiği tek oda ve kayıtlı tek oda sırasıyla değerlendirilir. API geçici ses dosyasını
  hata ve zaman aşımı dahil her durumda siler. Web arayüzü mikrofon veya ses dosyası kabul eder.

## Kanıt görselleri ve medya temizliği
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
  Yolları `resolve_media_path` ile denetle. Referansları, mobilya karelerini (`anchors/` ve `Anchor.image_path`),
  kuyruktaki dosyaları, her eşyanın son bilinen konum kanıtını ve bunlarla paylaşılan dosyaları koru.
  Satırları silmeden yalnızca dosya yollarını boşalt.
