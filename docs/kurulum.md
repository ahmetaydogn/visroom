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
  `photos/{n}` numarası öneri kaldırılsa da değişmez. Önerisi olan kareleri özgün numarayla göster.
- **Video kurulum boyunca bir kez çözülür:** 4K videoyu açmak ~14 sn sürüyor ve eskiden öneri, konuşma, tarama için
  üç kez yapılıyordu. `sample_frames` öneri ve konuşma karelerini tek FFmpeg çağrısında çıkarır. Seçilen karelerin
  özgün JPEG baytları ve `keyframe_options` değerleri videonun yanındaki `.frames` dosyasında (zip) durur
  (`media.frames_file`). Onay bu dosyayı `observations/` altına, yeni videonun adıyla kopyalar.
  Tarama taslaktaki kopyaları kullanmaz, onlar yeniden sıkıştırılmıştır.
- Tarama `take_keyframes` ile `.frames` dosyasını bir kez okur ve her durumda siler. Ayar değiştiyse, dosya yoksa veya
  bozuksa videoyu yeniden çözer. Dosya taslakla, geri alınan onayla, silinen gözlemle ve `medya_temizle --orphans` ile
  de silinir. Yeni bir silme yolu eklersen bu dosyayı da kaldır.
- Gerçek videoda 60 öneri, 120 konuşma karesi bayt bayt, 10 tarama karesi piksel piksel aynı çıktı. Kurulum ve tarama
  toplamı 159 sn'den 118 sn'ye indi.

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

## Videodaki konuşma
- `POST /room-drafts` isteğinde `use_speech=true` yalnızca videoda ve `setup_note_active` iken geçerlidir, yoksa 422.
  Cümleler zamanlarıyla `Draft.speech` içinde, hata `speech_failed` bayrağında tutulur. İkisi de geçici taslaktadır.
- `discover_room` kareleri kaydettikten sonra, YOLOE yüklenmeden önce `speech.transcribe_sentences` çalıştırır.
  Yalnızca taranan süreyi dinle. Whisper hatası taslağı düşürmez.
- Nesneyi yalnızca söylendiği andaki karelerde ara: `[start-0.4, end+0.6]`, saniyede 4 kare, en çok 4 net kare.
  Görünmüyorsa bir kez `[start-1.6, end+1.8]` ve 6 kare. Gerçek videoda 11 nesnenin 11'i bulundu, konuşma 1 saniye
  kaysa da sonuç değişmedi. Seçilmiş 10 anahtar karede 7'si doğruydu: iki yatağı ve iki masayı karıştırıyordu.
- Karenin sol üstündeki numarayı kaldırma. Numarasız denemede model doğru kutuyu yanlış kare numarasıyla verdi.
- Yazılı not ve konuşma toplam 24 nesneyi paylaşır, önce yazılı not. Sınır 12 iken gerçek
  bir videoda ikinci masa ve komodin sessizce kesilmişti.
  Aynı türde ve aynı adla (`name_key`) yeniden söylenen nesne tektir: sözleri sırayla dene, denetimin onayladığı
  ilk sonucu kullan (`group_mentions`). Bulunan kare anahtar kare değilse
  `photos` sonuna eklenir (en çok 10 + 24). `photos/{n}` için arayüz 0–33 kabul eder.
- Nottan gelen eşya hiçbir öneriyle eşleşmediyse aynı türdeki diğer önerilerin hazır seçimi kalkar.
- Konuşmada nesne yoksa bu hata değildir: videoda yalnızca arkadaki sohbet olabilir.

## Fotoğraf veya video notu
- `POST /room-drafts` isteğinde isteğe bağlı `note` alanının boşluklarını sadeleştir. Boş not `None` olur.
  500 karakteri aşan not veya `setup_note_active` kapalıyken gönderilen dolu not 422 döndürür.
  Not, `note_missing` ad listesi ve `note_failed` bayrağı yalnızca geçici taslakta tutulur. Eski taslaklarda
  bunlar sırasıyla `None`, `[]` ve `False` olur. Paylaşım ayrıntıları `docs/bulut.md` içindedir.
- `discover_room` GPU kilidini bıraktıktan, öneri denetimi ve ad düzeltmesi bittikten sonra `worker/notes.py`
  çalışır. Yerel öneri olmasa da notu işle. En fazla 24 geçerli nesne al. Oda, duvar ve köşe gibi
  yerleri (`NoteObject.is_place`) sessizce atla: “burası odamız” sözü eşya olarak kaydolmuştu. Kitap, bilinmeyen mobilya ve
  80 karaktere sığmayan eşya istemlerini eksiklere yaz. Geçerli nesne yoksa veya aramaların
  hepsi hata verirse `note_failed=true` ile özgün önerileri koru. Tek nesnedeki hatayı eksiklere yaz, diğerlerini
  uygula. Denetim yanıt vermezse `check=None` kalır. FIND ve TIGHT içinde görseller sorudan önce gelir. Taslak `done` olur. `JobTimeoutException` aynen yükselir.
- FIND için her kareyi uzun kenarı 1024 px olacak şekilde boyutlandır. Kutuları taslak sırasına göre
  1'den numarala. `visible=false` için bir kez daha sor. TIGHT için özgün kareden kutunun uzun kenarının
  %60'ı kadar payla kes ve uzun kenarı 896 px yap. Kutuyu çizme. Her iki aşamada JPEG kalitesi 88.
  Görülmeyen nesneyi, bozuk veya boş son kutuyu ve özgün karede 8×8 pikselden küçük kutuyu eksiklere yaz.
- **İkinci bakış (`_locate_mentions`):** Ana model nesneyi tanıyıp yerini kaydırabiliyor: elle kutulanan 67 nesnenin
  32'sinde kaba kutu gerçek kutuyla yarıdan az örtüştü, küçük eşya yakın kesitin dışında kalıp "yok" sayıldı.
  Önce bütün sözlere ana modelle bak. Hiçbiri bulunamaz veya denetim hepsini reddederse kaba yeri eşya modeli gösterir,
  son kutuyu yine ana model çizer. O da olmazsa modelin aynı nesne dediği, aynı türdeki tek dedektör kutusunu kullan
  (yalnızca eşyada, denetim reddetmediyse). İlk bakışta bulunan nesneye dokunma. Ayrı eşya modeli yoksa tek bakış yapılır.
  | Denetimle birlikte | Doğru | Yanlış | Şüpheli | Yok |
  | --- | --- | --- | --- | --- |
  | 47 eşya, kural seçilirken görülmeyen 5 fotoğraf: tek bakış | 27 | 7 | 8 | 5 |
  | aynı eşyalar, iki bakış | **37** | 6 | 2 | 2 |
  | 67 eşya, kuralın seçildiği 9 fotoğraf: tek bakış | 49 | 3 | 6 | 9 |
  | aynı eşyalar, iki bakış | **57** | 3 | 3 | 4 |

  İkinci bakış `odam2` videosunda not adımına 10 sn ekledi, `_small_frame` ile geri kazanıldı (18,8 → 29,3 → 19,7 sn): 4K
  kareler her nesne için baştan açılıp küçültülüyordu. Önbellekteki kopyaya çizme.
  Denenip elenenler (67 eşyada IoU ≥ 0,50 kutu): kaba yer ve kutu ana modelden 51, ikisi de eşya modelinden 50, kaba yer
  ana modelden kutu eşya modelinden 46, kaba yer eşya modelinden kutu ana modelden 55.
- Eşleşmeleri özgün öneriler üzerinden yap. Aynı kategoride aynı karede IoU ≥ 0,50 veya bildirilen kutu
  numarası yeterlidir. Denetimin onayladığı farklı türe dokunma. Bir kutuyu yalnızca bir nesneye ver.
  Eşyada yeni istemle benzerleri baştan bul. `kinds.can_add_anchor` kuralı yalnızca `twin_anchors_active` açıkken,
  tür `kinds.TWIN_KINDS` içindeyken (kitaplık ve TV ünitesi hariç), odada o türden toplam en çok iki mobilya
  olacaksa ve kayıtlı olanın `image_path` alanı doluysa ikinci mobilyaya izin verir. Nottan gelmeyen önerilerde
  tür başına tek mobilya kalır. Notta kurala uyan ikinci mobilya kendi karesi, kutusu ve adıyla ayrı öneri olur.
  Biri kullanıcının, öbürü başkasının olmalıdır: model aynı masaya bir yerde "Masa", bir yerde "Masam" dediği için
  aynı sahibin aynı türü tek mobilya sayılır ve eksiklere yazılmaz.
  Dedektörün o türdeki tek önerisi IoU veya kutu numarası tutan nesneye, tutmuyorsa kullanıcınınkine verilir.
  Aynı karede IoU ≥ 0,50 olan ikinci mobilya nesnesi ve kurala uymayan kayıtlı/fazla mobilyalar eksiklere yazılır.
  Tek mobilyada aynı türün eski kutusunu yalnızca yeni kesit onaylandıysa değiştir.
  `skip`, başkasının eşyası ve denetimin reddettiği öneri (ikinci mobilya dahil) işaretsizdir. Başkasının mobilyası konum tarifine
  yarar. `mine` için benzer kayıt yoksa ve denetim reddetmediyse hazır seç. Adları `name_key` ile tekilleştir.

## Onay
- Kurulumda rozet konumlarını fotoğrafın ekrandaki boyutuyla hesapla. Onaydan sonra ana ekranda
  ilgili başlığa bir kez odaklan. Taramaları oda başlığında izle, yenilemede görünür odayı yerinde tut.
- `POST /room-drafts/{id}/confirm` öncesinde veritabanına yazma. `room_setup.py` istemi ve kutuyu
  taslaktan alır. Mevcut odada `scan=true` iken hiçbir öneri seçmeden de tara. Yeni oda için mobilya gerekir.
  Eşya kesitlerini fotoğraf veya kareden her yanda %12 payla al. Eklenen her mobilya için, ikinci mobilya ayarı
  kapalı olsa da, önerinin karesini EXIF yönü uygulanmış, uzun kenarı en çok 1280 px (büyütmeden), kutusuz JPEG 90
  olarak `MEDIA_DIR/anchors/` altına ayrı dosyada kaydet ve ölçekli kutuyu `anchors.bbox` alanında sakla.
  Kurala uymayan ikinci mobilyada veya odadaki başka bir mobilyayla `name_key` çakışmasında (`anchors.{i}.name`)
  409 döndür. Tarama açıksa özgün
  dosyaları `observations/` altına kopyala. Video için tek `ObservationSource.video` gözlemi oluştur.
  Çekim zamanı ve kare oylaması normal video akışından gelir. Onay ve silme aynı taslağı aynı anda
  kullanamaz. Referanslar tek toplu gömme işi olarak ilk sıraya, tarama işleri arkasına gelecek biçimde
  tek RQ grubunda kuyruğa yazılır. PostgreSQL işlem kilidi sayesinde worker yalnızca commit veya
  rollback sonrasında satırları okur. Hata durumunda yeni dosyaları kaldır, kuyruk işlerini iptal et ve taslağı koru.
