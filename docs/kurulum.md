# Fotoğraf veya videodan oda kurma

Bu belge `AGENTS.md` ve `CLAUDE.md` içindeki kısa kuralların ayrıntısıdır. Kod değişince burayı da güncelle.

## Taslak ve kareler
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

## Öneriler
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
- `similar_items` taslak anındaki `id`, `name` ve `reference_count` değerlerini taşır. İlk benzer eşya
  varsayılan referans hedefidir, işareti kullanıcı koyar. Onayda her eşya için yalnızca `name` veya
  `item_id` gönder. Kimliği o önerinin benzerleriyle karşılaştır ve mevcut hedefleri işlemde kilitle.
  Aynı hedefe farklı kesitler eklenebilir. `item_ids` yalnızca yeni eşyaları, `reference_ids` tüm yeni
  kesitleri verir. Düğme referansları yalnızca kayıtlı eşyalara eklenen kesitler için sayar.

## Onay
- Kurulumda rozet konumlarını fotoğrafın ekrandaki boyutuyla hesapla. Onaydan sonra ana ekranda
  ilgili başlığa bir kez odaklan. Taramaları oda başlığında izle, yenilemede görünür odayı yerinde tut.
- `POST /room-drafts/{id}/confirm` öncesinde veritabanına yazma. `room_setup.py` istemi ve kutuyu
  taslaktan alır. Eşya kesitlerini fotoğraf veya kareden her yanda %12 payla al. Tarama açıksa özgün
  dosyaları `observations/` altına kopyala. Video için tek `ObservationSource.video` gözlemi oluştur.
  Çekim zamanı ve kare oylaması normal video akışından gelir. Onay ve silme aynı taslağı aynı anda
  kullanamaz. Referans ve tarama işleri bu sırayla
  tek RQ grubunda kuyruğa yazılır. PostgreSQL işlem kilidi sayesinde worker yalnızca commit veya
  rollback sonrasında satırları okur. Hata durumunda yeni dosyaları kaldır ve taslağı koru.
