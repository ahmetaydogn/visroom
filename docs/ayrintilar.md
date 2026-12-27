# Visroom: ayrıntılı belge

Kısa tanıtım için [README](../README.md) dosyasına bak. Bu belge özelliklerin, API davranışının ve ölçümlerin tamamını içerir.

Visroom, oda fotoğraflarından ve videolarından eşyaları tanır, konumlarını kaydeder ve “Termosum nerede?” gibi soruları Türkçe yanıtlar. Bir eşyanın **en son nerede** ve **en sık nerede** görüldüğünü kayıt geçmişinden bulur.

**Varsayılan olarak tüm işlemler yereldir.** Metin ve görsel modeller için bulut kullanımını ayrı ayrı açabilirsiniz.

## Özellikler

- 1–3 fotoğraftan veya tek bir videodan mobilya ve eşya önerir. Yalnızca kullanıcının onayladığı kayıtları oluşturur.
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

Worker ile yerel dil modeli çağrıları GPU'yu sırayla kullanmak için Redis'teki `visroom:gpu_lock` kilidini paylaşır. Worker, görüntü işleme veya CUDA ile ses tanıma öncesinde Ollama'da yüklü model varsa boşaltır. Ollama aynı anda tek model tutar (`OLLAMA_MAX_LOADED_MODELS=1`) ve boşta kalan modeli iki dakika sonra bellekten çıkarır (`OLLAMA_KEEP_ALIVE=2m`). Hızlı yanıtlar ve bulut LLM çağrıları GPU kilidi almaz.

## Nasıl çalışır

1. **Kuyruk.** FastAPI, seçilen odanın fotoğrafını veya videosunu yerelde saklar ve gözlemi Redis/RQ kuyruğuna ekler.
2. **Tespit.** YOLOE-26s-seg, odanın sabit nesnelerini ve takip edilen eşyaları bulur. H2+ açıksa defter, mikrofon ve kulaklık kutusu gruplarından istenen ancak bulunamayanları yeniden arar.
3. **Derinlik ve kimlik.** Depth Anything V2 Small, hangi nesnenin önde veya arkada olduğunu anlamak için göreli derinlik haritası çıkarır. `pad_square`, uzun ve ince eşyaların uçlarını korumak için kırpılan görüntüyü gri dolguyla kareye tamamlar. DINOv2-small, görüntüyü bir vektöre dönüştürür. Sistem bu vektörü pgvector ile saklanan referans vektörleriyle kosinüs mesafesine göre karşılaştırır (`MATCH_THRESHOLD=0.35`).
4. **Konum.** `spatial.py`, “üstünde” ilişkisini nesne maskeleri, yüzey düzlemi ve destek zinciriyle değerlendirir. Örneğin klavye masanın arka kenarını örtüyorsa masa → klavye → dizüstü bilgisayar zincirini kullanabilir. “Altında”, “yanında” ve raf konumlarını da değerlendirir.
5. **Görsel doğrulama.** Geometri “üstünde” ilişkisini doğrulayamazsa ve eşya raf dışı bir çapayla görüntüde örtüşüyorsa VLM, işaretli görüntü üzerinden evet/hayır sorusunu yanıtlar. Geometrinin doğruladığı ilişki için tekrar soru sorulmaz.
6. **Kayıt ve yanıt.** Sistem konumu belirlenen eşyaları PostgreSQL'deki `sightings` tablosuna kaydeder. Soru geldiğinde `textmatch.py` eşya adını bulur, `whereabouts.py` son ve en sık görülen konumları getirir. `llm.py` bu bilgileri Türkçe bir yanıta dönüştürür. Dil modeline ulaşılamazsa kayıt bilgileri doğrudan gösterilir.

### Taramada mobilyaya ikinci bakış

YOLOE ilk geçişte masayı eksik tespit ederse üstündeki eşyaların konumu da yanlış çıkabilir. Bu yüzden ana ve destek geçişlerinden sonra odanın kayıtlı mobilyalarını her fotoğrafta ve seçilen her video karesinde bir kez daha arar. Görüntünün uzun kenarı en fazla 1280 piksele indirilir ve dedektör `imgsz=640` ile çalışır. Raflı çapalar ve eşyalarla paylaşılan istemler bu geçişe girmez. Uygun istem yoksa geçiş atlanır.

Kutular ve maskeler ilk geçişin boyutuna döner. Aynı çapaya ait kutular en az %50 örtüşüyorsa (IoU ≥ 0,50) güven puanı yüksek olan kalır. Puanlar eşitse ilk geçiş kazanır. Desenli halıların yatak sanılmasını önlemek için `carpet` ve `rug` çeldirici olarak kullanılır. İlk geçişte bulunan yatak küçük görüntüde aynı yerde doğrulanmalıdır. Küçük görüntüde ilk kez bulunan yatak da kabul edilir.

### Aynı eşyanın iki kez kaydolmaması

Aynı fare hem “Fare” hem “Farem” adıyla kayıtlıysa bir video iki kaydı farklı karelerde bulabilir. Kare oylamasından sonra ortak tespit kelimesi olan iki eşya aynı mobilyada aynı konumdaysa ve hiçbir karede iki ayrı kutuyla birlikte görülmediyse tek nesne sayılır. Daha çok karede görülen, eşitse güveni yüksek olan kalır. Gerçekten iki benzer eşyanız varsa ikisini aynı karede gösterin.

**Eşya ekle** formu aynı türden kayıtlı eşyayı gösterir ve fotoğrafları ona ekleyip eklemeyeceğinizi sorar. Yanlışlıkla iki kez kaydedilen eşyayı kendi sayfasındaki **Birleştir** ile tek eşyada toplayın (`POST /items/{id}/merge`). Fotoğraflar, konumlar ve eski ad kalan eşyaya geçer, eski ad takma ad olur. İşlem geri alınamaz.

### Görsel kanıt ve referanslar

Tarama sonuçlarında yeşil çerçeve eşyayı, turkuaz çerçeve çapayı gösterir. Eksik eşya taraması kutu vermediyse yalnızca çapa ve eşya adı işaretlenir. Videoda her eşya için en çok oy alan konumun en güvenilir karesi kullanılır. Görsele dokunarak büyütebilirsin.

`/ask` ve `/voice/ask` yanıtlarındaki `evidences` listesi, son konumu bilinen her eşya için `evidence_url` ve `reference_urls` içerir. Son kayıt elle veya sesle girildiyse ya da kanıtı yoksa `evidence_url` boştur. Bu görseller ve adresleri LLM'e gönderilmez.

- `GET /sightings/{sighting_id}/evidence` yerelde saklanan işaretli JPEG'i sunar. Uzun kenar en fazla 960 pikseldir.
- `GET /items/{item_id}/references/{ref_id}/image` EXIF yönü düzeltilmiş, en fazla 480 piksellik JPEG önizlemesi sunar. Referans listesindeki `image_url` bu adrese gider.

### Kitaplık ve kitap sırtı okuma

Kitap sayısıyla eşleştirme için aynı boyda tek bir kayıtlı yığın ve görüntüde tek bir aday gerekir. Birden çok oda varsa ayrıca kitapların yarısından fazlasının son bilinen konumu taranan odada olmalıdır. Örneğin dört kitapta en az üçü gerekir. Konumu bilinmeyen kitaplar toplam sayıya dahildir. Çoğunluk yoksa sistem uyarı yazar ve VLM açıksa kitapları sırt yazısından tanımayı dener.

Kitaplıkta (`shelf=True`) yatay düzlem aranmaz. `spatial.py`, örtüşen bir parçanın maskesiyle mevcut birleşik maskenin ortanca derinliklerini karşılaştırır. Fark, görüntünün derinlik aralığının %25'ini aşmıyorsa parçaları birleştirir. Derinlik veya kullanılabilir maske yoksa kutuların örtüşmesi yeterlidir. Yakın çekimde kitaplığın yalnızca üst kısmı tespit edilirse sistem `imgsz=640` ile tespiti yeniden dener.

VLM, katalog başlıklarını görmeden raf şeritlerindeki ve yığınlardaki kitap sırtlarını okur (OCR). Yerel modelde `num_predict=512` ve `repeat_penalty=1.2` kullanılır. `textmatch.match_spine_titles` Türkçe harfleri sadeleştirir (`ş → s`, `ı → i`). Metnin tamamını ve kayan kelime pencerelerini katalogdaki adlarla ve takma adlarla karşılaştırır. Böylece yazar veya yayınevi adıyla birlikte okunan başlıkları da arar. En yüksek puanı alan iki farklı kitabın puan farkı 0,05'ten küçükse eşleşmeyi eler.

### Raftan okunan kitapları ekleme

Bulut VLM açıksa (`VLM_ENABLED=true`, `VLM_PROVIDER=openai_compat`) raf sayısı tanımlanmış bir kitaplığı tarayın. Katalog boşken de liste çıkar. Tarama bittiğinde **Sonuçlar** altında **Raftan okunan kitaplar** bölümünü açın. Modelin emin olduğu başlıklar seçili gelir. **Emin olunamayanlar** bölümünü genişleterek diğer başlıkları inceleyin. Adları düzeltebilir, **Tümünü seç** veya **Seçimi temizle** ile işaretleri değiştirebilirsiniz. Ekleme düğmesi seçili kitap sayısını gösterir. Onay başına en fazla 200 kitap eklenir.

Yazar bilgisi başlıkları ayırt etmeye yardımcı olur. Aynı adlı iki kitabı eklemek için adlarını farklılaştırın. Kayıtlı eşya adları ve takma adlarıyla harfler ve aksanlar sadeleştirildikten sonra birebir eşleşen başlıklar gizlenir. Örneğin **Dune** kayıtlı olsa da **Dune Sapkınları** görünür. Yeni aday yoksa bölüm görünmez.

Worker raf bantlarını okurken aldığı satırları kullanır. Masadaki yığınlar listeye girmez. Videoda en fazla üç karenin okuması bir araya getirilir. İlk 300 satır, ortak süre bütçesinde tek metin isteğiyle aynı bulut VLM'e gönderilir. Bozuk yanıt bir kez yinelenir. Liste alınamazsa taramanın diğer sonuçları korunur. Başlığın her kelimesi modelin işaret ettiği satırlarda geçmelidir.

Aynı kitap aynı kitaplığın birden çok bandında okunursa kat belirtilmez. Farklı kitaplıklarda okunan veya kitaplığı silinen adaylar konumsuz eklenir. Onaylanan kitaplar eşya olarak kalır. Taramayı veya odayı bağlı kayıtlarıyla silmek, o taramanın önerilerini ve konumlarını kaldırır.

## Temel kavramlar

| Kavram | Örnek | Açıklama |
| --- | --- | --- |
| Oda (`room`) | Çalışma odası | Çapaların ve gözlemlerin ait olduğu mekân. |
| Çapa (`anchor`) | Çalışma masası (`desk`), beş raflı kitaplık (`bookshelf`) | Konumu tarif etmek için odada bir kez tanımlanan sabit nesne. Raflar alttan başlayarak 1’den itibaren numaralanır. |
| Eşya (`item`) | Termos (`thermos`) | Takip edilen nesne. Kimliğini ayırt etmek için referans fotoğrafları eklenebilir. |
| Yığın (`stack`) | 1. Oblomov, 2. Devlet | Üstten alta sıralanan kitaplar. İlk sıradaki kitap en üsttedir. |
| Görülme (`sighting`) | Termos, çalışma masasının üstünde, 14.05 | Fotoğraf, video, elle bildirim veya sesli konum notundan oluşturulan kayıt. |

## Web arayüzü

Visroom sayfası derleme gerektirmez. FastAPI kabuğu ve tüm CSS ve JavaScript dosyalarını yerelden sunar. Tarayıcı dış kaynaktan dosya yüklemez. Üst çubukta dil ve görsel modellerinin nerede çalıştığını görebilirsin. Ayrıntıları açarsan kuyrukları, işleyicileri ve medya alanını da görürsün.

1. **Odalar** (`#/odalar`) bölümünde **Fotoğraf veya videodan oda kur** ile başla. **Elle ekle** ile de oda açabilir ve mobilyalarını tanımlayabilirsin. Türkçe tür seçtiğinde tespit kelimesi doldurulur. Kitap yığınlarını Odalar sayfasına üstten alta yaz.
2. **Eşyalarım** (`#/`) bölümünde **Eşya ekle** ile ad, takma adlar, isteğe bağlı referans fotoğrafı ve ilk konumu kaydet. Bir eşyaya dokunarak geçmişini, en sık görüldüğü yerleri ve referanslarını aç. **Konum bildir** ile oda, çapa, ilişki ve varsa raf seç veya bir cümle yaz.
3. **Tara** (`#/tara`) bölümünde her odanın yanında mobilya sayısını görürsün. Tek oda varsa seçili gelir. Birden çok odan varsa her ziyarette odayı seç. Düğmedeki oda adını kontrol edip fotoğrafı veya videoyu yükle. Taramayı geçmişten yeniden açabilirsin. Yarıda kalmış işler ayrıca işaretlenir.
4. **Eşyalarım** sayfasında “Termosum nerede?” veya “Masanın üstünde ne var?” diye sor. Çizimde yeşil köşeler eşyaları, camgöbeği çerçeve çapayı gösterir. Çizim temsilidir. Eşyanın mobilyayla ilişkisi son konum kaydından gelir. En az yedi günlük kayıtların çizimleri yalnızca konturla ve yaş bilgisiyle gösterilir. Hatalı kaydı **Yeri yanlış** ile silebilirsin.

Eşya, oda ve tarama ayrıntılarının adresleri sırasıyla `#/esya/{id}`, `#/odalar/{id}` ve `#/tara/{id}` biçimindedir. Geri tuşunu kullanabilir veya sayfayı yenileyebilirsin. Bağlı kayıtları da silen işlemler için arayüz sayıları gösterip ikinci kez onay ister.

Eşya sayfasında **Son görüldüğü yer** bölümünde varsa o kaydın kanıt karesine dokunarak büyütebilirsin. Konum geçmişindeki küçük kare de yerinde kalır.

Elle bildirimde, sesli notta, eşya ve yığın eklerken yalnızca eşyanın şimdi bulunduğu odayı belirt. “Yatak odası kumandası” veya “salon sehpası” gibi kayıtlı eşya ve mobilya adlarının içindeki oda adları ayrıca sayılmaz.

- `POST /items` ve `POST /stacks` isteklerinde `where` boşluk dışında metin içeriyor ancak `room_id` verilmemişse API hiçbir eşya, yığın veya dosya kaydetmeden HTTP 422 ve `detail.code="room_required"` (`detail.field="room_id"`) döndürür. Yalnızca boşluktan oluşan `where` yok sayılır. Konum cümlesiyle eklenen bir yığının bütün konumları tek `manual` gözlemine bağlanır.
- Birden çok farklı oda belirtirsen API kayıt yapmadan HTTP 422 ve `detail.code="multiple_rooms"` döndürür. Bu kural oda seçmediğin sesli notlarda da geçerlidir. Mesaj odaları cümledeki sırayla listeler ve konum alanında, bu alan yoksa form sonunda görünür. Yeniden gönderme düğmesi çıkmaz.
- Tek bir oda belirtirsen ve bu oda seçtiğinden farklıysa API kayıt yapmadan HTTP 422 ve `detail.code="room_mismatch"` döndürür. Yanıtta iki odanın da adı ve kimliği bulunur. Oda alanındaki düğmeyle söylediğin odayı seçip tek dokunuşla yeniden gönderebilirsin.

### Fotoğraf veya videodan oda kur

1. `#/odalar/kur` ekranında odanın adını yazıp 1–3 fotoğraf veya bir video seç ya da sürükleyip bırak. Mevcut oda için **Fotoğraf veya videodan ekle** seçeneğini kullan. Fotoğrafı biraz geriden çek. Video çekerken odayı yavaşça gez, mobilyalar bütün görünsün. Varsayılan ayarlarla ilk 30 saniye işlenir. Güncel süre ve boyut sınırlarını burada ve **Tara** ekranında görebilirsin.
2. **Önerileri bul** ile yerel YOLOE çalışır. Videoda en net ve birbirinden farklı kareler otomatik seçilir. İşleyici seçilen karelerin tümünde öneri arar. Varsayılan ayarlarda kurulum yereldir. Öneri denetimini açtıysan her önerinin kesiti **onaydan önce** bulut hizmetine gider. `#/odalar/kur/{taslak}` adresini yenileyerek devam edebilirsin. **İptal et** taslağı ve geçici dosyalarını siler.
3. İlk önerinin bulunduğu görüntü açılır. Videoda yalnızca öneri içeren karelerin sekmeleri görünür. Camgöbeği kutular mobilyaları, yeşil kutular eşyaları gösterir. Numaraya dokunup ilgili satıra git. Kitaplığın raf sayısını girebilirsin. Yeni oda için en az bir mobilya seç. Not kullanmadığında her türden bir mobilya önerilir. Aynı sandalye iki karede görünürse bir kez sayılır.
4. Kayıtlı bir eşyayla ortak tespit kelimesi varsa ilk benzer eşya referans hedefi olarak gelir. **Kesiti kontrol et, doğru eşyayı seç ve satırı işaretle.** Aynı eşyaya birden çok kesit ekleyebilirsin. Ayrı bir eşya için **Yeni eşya olarak ekle** seçeneğini seçip adını yaz. Sayfayı yenilediğinde seçimlerin korunur.
5. **Odan böyle görünecek** çizimini ve düğmedeki sayıları kontrol et. **Kurduktan sonra bu videoyu tara** seçiliyse onaydan sonra aynı video tek taramada işlenir. Fotoğraflarda **Kurduktan sonra bu fotoğrafları tara** her fotoğraf için ayrı tarama başlatır. Bu aşamada etkin görsel sağlayıcının gizlilik ayarları geçerlidir. Taramayı kapatırsan medya dosyalarından yalnızca seçtiğin mobilyaların kareleri ve eşyaların referans kesitleri saklanır.
6. Ana ekran kurduğun odanın başlığına gider. Süren taramaları başlığın yanında izleyebilirsin. Her tarama bittiğinde çizim yenilenir ve o anda baktığın oda yerinde kalır.

#### Fotoğraf veya videoya not ekleme

`SETUP_NOTE_ENABLED=false` varsayılandır. Not ve görüntü paylaşımını onaylıyorsan `VLM_PROVIDER=openai_compat` ile birlikte `SETUP_NOTE_ENABLED=true` seç. `GET /status` yanıtında `setup_note_enabled=true` olduğunda kurulum ve **Tara** ekranlarında **Not (isteğe bağlı)** alanı görünür. Video seçersen **Videodaki konuşmamı kullan** kutusu da çıkar: çekerken “Bu benim masam, bu yatak arkadaşımın” diye anlat, her nesne söylediğin andaki karelerde aranır. Ses bu bilgisayarda yazıya dökülür. Konuşmanın yazısı ve o anki kareler buluta gider.

“Bu benim masam, köşedeki arkadaşımın yatağı, masadaki siyah saat benim” gibi bir not yazabilirsin. Önerileri onaylamadan önce notun, küçültülmüş tam kareler ve nesneleri yakından gösteren kesitler ana bulut hizmetine gider. Denetim açıksa bulunan kesitler de türleriyle birlikte eşya hizmetine gider. Ayrı eşya hizmeti yoksa ana hizmet kullanılır.

Notundaki nesneler, dedektörün kaçırdıkları da dahil, kendi gruplarının başında görünür. Başkasının eşyası ve eklenmesini istemediklerin işaretlenmez. Başkasının mobilyası konum tariflerinde kullanılabilir. Eklenemeyen adları listenin üstünde görürsün. **Tara** ekranında notu boş bırakırsan tarama doğrudan başlar. Not yazarsan önce önerileri gözden geçirirsin. Mevcut odada hiçbir öneri seçmeden **Yalnızca tara** diyebilirsin. Onayına kadar veritabanına kayıt yapılmaz.

#### İsteğe bağlı öneri denetimi

`SETUP_CHECK_ENABLED=false` varsayılandır. Yalnızca kesitlerin paylaşılmasını onaylıyorsan `VLM_PROVIDER=openai_compat` ile birlikte `SETUP_CHECK_ENABLED=true` seç. `GET /status` yanıtındaki `setup_check_enabled` iki ayarın birlikte etkin olup olmadığını gösterir. Yükleme ekranında hangi hizmete gönderim yapılacağını görebilirsin. Kurulumdan sonraki taramayı kapatman bu denetimi etkilemez.

İşleyici dedektörü ve GPU kilidini bıraktıktan sonra her mobilya ve eşya önerisi için tür açıklamasını ve kırmızı kutulu kesiti gönderir. Özgün görüntüden keserken kutunun uzun kenarının %40'ı kadar her yanda pay bırakır. Kesitin uzun kenarı 320–640 pikseldir. Aynı anda en çok sekiz istek çalışır. Taslağın 60 saniyelik ortak süresi, taramadaki `VLM_BUDGET_SECONDS` ve `VLM_ENABLED` ayarlarından bağımsızdır.

Model etiketi yanlış bulursa öneri kendi grubunun sonunda işaretsiz görünür. Örneğin Bardak satırında “Denetim: Bu, Bardak olmayabilir. Fotoğrafa bak.” yazar. Doğru olduğunu düşünüyorsan satırı seçebilirsin. Modelin onayı kendiliğinden seçim yapmaz. Süre dolarsa veya hizmetten geçerli yanıt alınamazsa ilgili öneri değişmeden kalır ve taslak tamamlanır.

#### Yerel tespit eşikleri

Geliştirme fotoğraflarında ölçülen puanlara göre oda kurulumunda şu eşikler uygulanır. Eşiğe eşit puan yeterlidir.

| Tür | Tespit kelimeleri | Listede | Hazır işaretli |
| --- | --- | ---: | ---: |
| Kitaplık | `bookshelf, shelving unit` | 0,25 | 0,40 |
| Koltuk | `sofa, couch` | 0,30 | 0,50 |
| TV ünitesi | `tv stand, tv cabinet` | 0,30 | Hiçbir zaman |
| Dolap | `closet, wardrobe` | 0,40 | Hiçbir zaman |
| Orta sehpa | `coffee table` | 0,35 | 0,50 |
| Sehpa | `stool` | 0,35 | 0,50 |
| Diğer türler | `backend/app/kinds.py` | 0,35 | 0,50 |

TV ünitesi kendi adından çok televizyondan bulunur: televizyonun hemen altındaki geniş mobilya ünite sayılır. Üstünde klavye veya fare, önünde sandalye duran mobilya çalışma masası kabul edilir. Aynı yöntem, odada tek bir TV ünitesi kayıtlıysa taramada da çalışır. Gerçek bir salonda kumandanın göründüğü 7 fotoğrafın 6'sında yer kendiliğinden doğru kaydedildi. Televizyonun kadraja girmediği karede kumanda yandaki mobilyaya yazıldı. Hepsi tek bir evden olduğu için başka evlerde sonuç farklı olabilir.

Kurulumda mobilyalar iki çözünürlükte aranır. Aynı nesnenin kutularından güven puanı daha yüksek olan kalır. Desenli halı büyük karede yatak sanıldığı için oradaki yatak küçük karede de görülmelidir. Yalnızca küçük karede görülen yatak önerilir. Eşyalar ana geçişte aranır. Her tür için en çok üç kesit önerilir. Kareler bu sınıra kadar kesit sayısına, eşitlikte en yüksek güven puanına göre sıralanır.

Referans fotoğrafı olmayan bir eşyanın son bilinen odasını değiştirmek için yerel dedektörün güven puanı en az 0,50 olmalıdır. Eksik eşya taraması bu eşyayı başka odada aramaz.

Kadrajdan taşan mobilyalar hazır işaretlenebilir. Kenardan kesik, fotoğrafın binde birinden küçük veya kayıtlı bir eşyayla ortak kelime taşıyan eşyaları kendin işaretlersin. Termos türünde eşleşen kelime `thermos` ise önerilen ad **Termos**, diğer durumlarda **Su şişesi** olur. Her iki ad için de `thermos, bottle, water bottle` kullanılır.

## API ile kayıt yönetimi

### Oda taslağı

| İstek | Sonuç |
| --- | --- |
| `POST /room-drafts` | Multipart `images` alanında 1–3 fotoğraf (her biri en çok 20 MB) veya `video` alanında tek video (varsayılan 100 MB). İki alanı birlikte göndermek, ikisini de boş bırakmak veya birden çok video göndermek 400 döndürür. Yeni oda için `room_name` isteğe bağlıdır. Mevcut oda için `room_id` gerekir. İsteğe bağlı `note` boşluklar sadeleştirildikten sonra en çok 500 karakterdir. Boş not yok sayılır. Fazla uzun veya özellik kapalıyken gönderilen dolu not 422 döndürür. `use_speech=true` videodaki konuşmayı not olarak kullanır, fotoğrafta veya özellik kapalıyken 422 döndürür. |
| `GET /room-drafts/{id}` | Durum, oluşturulma zamanı, `video` bayrağı, `photos`, `note`, eklenemeyen adlar (`note_missing`), işlem hatası bayrağı (`note_failed`) ve öneriler. Öneride `note` değeri `mine`, `other`, `skip` veya `null` olur. Videoda `photos` kareler hazır olana kadar boştur. 30 dakikayı geçen etkin taslakta `stalled=true` döner. |
| `GET /room-drafts/{id}/photos/{n}` | Sıfırdan başlayan fotoğraf veya kare numarasıyla en çok 1280 piksel JPEG önizleme. |
| `GET /room-drafts/{id}/suggestions/{key}/image` | Önerinin JPEG kesiti. |
| `POST /room-drafts/{id}/confirm` | Yeni oda için `room_name` ve en az bir mobilya, mevcut oda için taslaktaki `room_id` ve seçilen kayıtlar. Mevcut odada `scan=true` ile seçim yapmadan da tarama başlatılabilir. Yanıt `room_id`, `anchor_ids`, `item_ids`, `reference_ids` ve `observation_ids` içerir. |
| `DELETE /room-drafts/{id}` | Taslağı, yüklenen dosyaları ve çıkarılan kareleri siler. |

API videoyu çözmeden kaydeder. Video biçimleri ve yükleme sınırı `POST /observations/video` ile aynıdır. İşleyici GPU kilidinden önce taramanın kare seçicisini çalıştırır. Kurulumda en çok `min(VIDEO_MAX_FRAMES, 10)` kare kullanılır. Önizlemeler ve eşya kesitleri bu karelerden alınır.

Önerinin `matched_prompt` alanı kutuyla eşleşen kelimeyi verir. Mobilyada `seen_count` aynı türün tek fotoğraftaki en yüksek sayısıdır. En güvenli kutu başka bir fotoğraftaysa sayının geldiği kareyi `seen_photo_index` gösterir. `similar_items` ortak kelimesi olan kayıtlı eşyaların `id`, `name` ve `reference_count` değerlerini içerir.

Denetim sonucu `check` alanında `ok` veya `doubt`, modelin nesneye verdiği ad `check_object` alanında en çok 40 karakter olarak döner. `doubt` için `selected=false` olur. Sonuç yoksa veya taslak eskiyse iki denetim alanı da `null` olur.

Onayda her eşya satırında `key` ile birlikte yeni eşya için `name` veya kayıtlı eşya için `item_id` gönder. Örnekteki anahtarları ve 12 yerine kullanılacak kimliği kendi taslağından al.

```json
{
  "room_name": "Çalışma odası",
  "anchors": [{"key": "shelf-1", "name": "Kitaplık", "shelf_levels": 4}],
  "items": [{"key": "bottle-1", "name": "Mavi termos"}, {"key": "headphones-1", "item_id": 12}],
  "scan": true
}
```

Kimlik o önerinin `similar_items` listesinde bulunmalı ve eşya hâlâ kayıtlı olmalıdır. Aynı kimliği farklı önerilerde kullanabilirsin. Listede olmayan kimlik için 422, inceleme sırasında silinen eşya için 409 döner. Yanıtta `item_ids` yalnızca yeni eşyaları, `reference_ids` yeni ve kayıtlı eşyalara eklenen tüm kesitleri içerir.

Öneriler veritabanı dışında tutulur. Tespit kelimesi ve kutu yalnızca taslaktan okunur. Onayda eşya referansları her yanda %12 payla kesilir. `scan` varsayılan olarak açıktır. Özgün dosyalar yeniden kodlanmadan kopyalanır. Fotoğrafların EXIF çekim zamanı korunur. Video için tek bir `video` gözlemi oluşturulur. Çekim zamanı ve kare oylaması normal video taramasından gelir. Önce referansların toplu gömme işi, ardından taramalar kuyruğa girer. Kayıt veya kuyruk hatasında yeni dosyalar ve satırlar geri alınır. Taslağı yeniden onaylayabilirsin.

Geliştirme fotoğraflarında `python -m app.oda_kur_dene <klasör> [--limit N]` her kareyi ayrı bir oda gibi değerlendirir. Çizimler `oda_kur_gorsel/` altında, öneriler ve tür sayıları `oda_kur_ozet.json` dosyasındadır. Araç veritabanına veya taslaklara yazmaz. Klasörde ya da üst dizinlerde `_DOKUNMA.txt` varsa çalışmaz.

### Hızlı yanıt ve sistem durumu

Birden çok odan varsa hızlı yanıt ve dil modeline verilen olgular, son konumu ve en sık görülen her yeri odasıyla belirtir. İki odada da “masa” kayıtlıysa “Masanın üstünde ne var?” sorusuna “Salonda: anahtar. Yatak odasında: termos.” gibi bir yanıt alırsın. İki odanın kanıtları da gelir. “Salondaki masanın üstünde ne var?” yalnızca salonu getirir. Farklı adlı mobilyalar arasında tahmin yapılmaz.

`POST /ask` ve `POST /voice/ask`, “Termosum nerede?” gibi tek eşyanın son yerini soran basit soruları dil modeli çağırmadan yanıtlar. `quick=true` ise aynı soruyu `POST /ask` üzerinden `{"question":"Termosum nerede?","use_llm":true}` gövdesiyle dil modeline de sorabilirsiniz. “Masanın üstünde ne var?” gibi tek bir çapadaki eşyaları listeleyen sorularda her zaman son konum kayıtları kullanılır. Bu durumda `quick=false` döner ve `use_llm` sonucu değiştirmez.

`GET /status` kayıt ve tarama sayılarını, kuyruk uzunluklarını, worker sayısını, yükleme sınırlarını, etkin model ayarlarını ve medya klasörünün boyutunu bayt olarak döndürür. Yalnızca medya boyutu (`media_bytes`) beş dakika önbellekte tutulur. `video_max_seconds` videonun başından itibaren işlenen süreyi saniye cinsinden verir (`VIDEO_MAX_CANDIDATES / VIDEO_SAMPLE_FPS`). Redis'e ulaşılamazsa `redis_ok=false` olur. `queue_visroom`, `queue_voice` ve `workers` alanları `null` döner. Yanıtta anahtar, bağlantı adresi veya dosya yolu bulunmaz.

### Listeler ve tarama takibi

| İstek | Sonuç |
| --- | --- |
| `GET /rooms`, `GET /rooms/{id}/anchors` | Odalar ve seçilen odanın çapaları |
| `GET /items`, `GET /items/overview` | Eşya listesi veya son konum, konum sayısı, referans önizlemesi ve gömme bekleyen referans sayısıyla özet |
| `GET /items/{id}/whereabouts`, `GET /items/{id}/sightings` | Son ve en sık görülen yerler veya konumu bilinen kayıtların geçmişi |
| `GET /stacks` | Yığınlar ve üstten alta sıralı üyeleri |
| `GET /observations` | Son gözlemler, oda adı, bilinen konum sayısı ve `preview_url`. `room_id` odayı seçer, `scans_only=true` yalnızca fotoğraf ve videoları getirir. |
| `GET /observations/{id}`, `GET /observations/{id}/image` | Gözlem durumu veya yalnızca fotoğraflar için en fazla 960 piksellik JPEG önizlemesi |
| `POST /observations/{id}/retry` | Başarısız veya yarıda kalmış fotoğraf ya da video taramasını kayıtlı dosyayla tekrar sıraya alır. Gövde gerekmez. Yanıt güncel gözlemdir. |
| `GET /observations/{id}/sightings` | Konumu belirsiz tespitler dahil gözlemin sonuçları |
| `GET /observations/{id}/books` | Henüz eklenmemiş kitap adayları, yazar, güven, güncel çapa adı ve biliniyorsa raf katı |
| `POST /observations/{id}/books` | Örneğin `{"books":[{"key":"book-1","name":"Hobbit"}]}`. Yanıt eklenen eşyaları (`added`), atlanan adları (`skipped`) ve konumsuz eklenen sayısını (`unlocated`) içerir. |

Gözlem listesi ve eşya geçmişi en yeni kayıttan başlar. `limit` varsayılan olarak 20, izin verilen aralık 1–200'dür. `offset` atlanacak kayıt sayısıdır ve 0'dan başlar.

`preview_url` fotoğrafta JPEG önizlemesine gider. Videoda, konumu bilinen ve kanıtı bulunan kayıtlar arasından güven puanı en yüksek olanın `/sightings/{id}/evidence` adresine gider. Önizleme yoksa `null` döner.

Konumlarda, geçmişte, tarama sonuçlarında, sesli notta ve soru kanıtlarında `title` ekranda gösterilen “Masanın üstünde” gibi çekimli başlıktır. `text` kısa konum metnini korur. `last_seen` ve `most_frequent` içindeki `shelf_level` rafı alttan başlayarak 1’den itibaren belirtir. Kat bilinmiyorsa `null` döner.

Fotoğraf ve video yüklemeleri önce kuyrukta bekler (`queued`). Worker işi alınca `processing`, başarıyla bitirince `done`, hata olursa `failed` görünür. Hata açıklaması `error` alanındadır. Kuyrukta **6 saati** veya işlemde **20 dakikayı** aşan taramalarda liste ve ayrıntı `stalled=true` döndürür. Bu işaret otomatik yeniden deneme başlatmaz.

Tarama geçmişinde veya sonuç ekranında **Yeniden dene** düğmesini kullanabilirsiniz. Düğme, dosya yolu kayıtlı başarısız veya yarıda kalmış taramalarda görünür (`retryable=true`). Dosya ancak isteği gönderdiğinizde kontrol edilir. Dosya yoksa HTTP 409 `file_missing`, tarama artık uygun değilse HTTP 409 `not_retryable` döner. Yeniden deneme oluşturma ve çekim zamanlarını korur.

### Kısmi düzenleme

`PATCH` isteklerinde yalnızca değiştirmek istediğiniz alanları JSON olarak gönderin. Başarılı yanıt güncel kayıttır. Boş gövde, boş ad veya istem, bu iki alanda `null` ve tanımsız alanlar HTTP 422 döndürür. Kayıt bulunamazsa HTTP 404 döner.

| İstek | Alanlar ve etkileri |
| --- | --- |
| `PATCH /rooms/{id}` | `name`. Adı başka oda kullanıyorsa HTTP 409 döner. |
| `PATCH /anchors/{id}` | `name`, `detector_prompt`, `shelf_levels`. Raf sayısı en az 1'dir. `{"shelf_levels":null}` raf sayısını kaldırır. |
| `PATCH /items/{id}` | `name`, `detector_prompt`, `aliases`. Takma adları metin listesi olarak gönderin. Boş ve yinelenen adlar elenir. `{"aliases":[]}` listeyi temizler. |

Eşyanın tespit istemi değişince kayıt işleminden sonra referanslar tek işte yeniden gömme kuyruğuna alınır. Yeni gömmeler yazılana kadar eskileri kullanılır. Redis bağlantı hatasında düzenleme korunur ve kuyruğa girmeyen referans sayısı günlüğe yazılır.

### Silme

Başarıda `{"deleted":1}` gibi silinen kimlik döner. Kayıt yoksa HTTP 404 döner. Oda, çapa, eşya veya gözleme bağlı kayıtlar varsa API hiçbir satırı veya dosyayı değiştirmeden HTTP 409 döndürür. Örneğin bir eşyanın bağlı kayıtlarını aşağıdaki yanıttan kontrol edebilirsiniz.

```json
{"detail":{"code":"has_dependents","message":"Bağlı kayıtlar var. Birlikte silmek için cascade=true gönderin.","counts":{"sightings":3,"references":1,"stacks":2}}}
```

`counts` yalnızca sıfırdan büyük sayıları içerir. Bağlı kayıtları da silmek için aynı isteğe `?cascade=true` ekleyin. Örneğin `DELETE /items/1?cascade=true` eşyanın konumlarını, referanslarını ve yığın üyeliklerini de kaldırır.

| İstek | Silme kapsamı |
| --- | --- |
| `DELETE /rooms/{id}` | Oda, çapaları, gözlemleri ve bu çapalara veya gözlemlere bağlı tüm konumlar. Eşyalar kalır. |
| `DELETE /anchors/{id}` | Çapa ve ona bağlı konumlar. Gözlemler kalır. |
| `DELETE /items/{id}` | Eşya ve bağlı kayıtları. `stacks` üye olduğu yığın sayısıdır. Kalan üyeler 1'den başlayarak sıralanır, boşalan yığın silinir. |
| `DELETE /observations/{id}` | Gözlem, kendi medya dosyası ve konumları. |
| `DELETE /stacks/{id}` | Yığın ve üyelikler. Kitaplar ve konumlar kalır, `stack_id` boşalır. `cascade` gerekmez. |
| `DELETE /sightings/{id}` | Tek konum ve varsa kanıt karesi. Son konum silinirse önceki geçerli kayıt kullanılır. |
| `DELETE /items/{item_id}/references/{ref_id}` | Seçilen referans ve fotoğrafı. |

**Süren tarama** varsa oda, çapa, eşya ve yığın silme işlemleri `cascade=true` verilse bile HTTP 409 ve `detail.code="scan_active"` döndürür. Gözlem silmede yalnızca hedef gözlemin durumu kontrol edilir. İlgili süre sınırı aşılana kadar koruma sürer. `stalled=true` olan gözlem silmeyi engellemez.

Veritabanı değişiklikleri tek işlemde kaydedilir. Ardından yalnızca `MEDIA_DIR` içinde kalan ve hiçbir kaydın kullanmadığı dosyalar silinir. Referans fotoğrafı ancak kendi kaydı da silinirse kaldırılır. Dosya silinemezse kayıt işlemi geçerli kalır ve uyarı günlüğe yazılır.

## Çalıştırma

Docker Compose, NVIDIA sürücüsü ve [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) gerekir. Proje kökünde ilk kurulum için aşağıdaki komutları çalıştırın. Mevcut bir `.env` dosyanız varsa kopyalama adımını atlayın.

```bash
cp .env.example .env
docker compose up -d --build
docker compose exec ollama ollama pull qwen3:4b-instruct-2507-q4_K_M  # Türkçe yanıtlar, yaklaşık 2,5 GB
docker compose exec ollama ollama pull qwen3-vl:4b-instruct           # Görsel doğrulama ve OCR, yaklaşık 3,3 GB
# Bulutsuz eşya arama ve ikiz mobilya ayrımı için isteğe bağlı, yaklaşık 6,2 GB: ollama pull qwen3-vl:8b-instruct
```

[Web arayüzünü açın](http://localhost:8000) · [API belgelerini inceleyin](http://localhost:8000/docs)

İlk fotoğraf işlenirken YOLOE-26s-seg ağırlıkları ve metin kodlayıcısı indirilir. Depth Anything ve DINOv2 de ilk kullanıldıklarında indirilir. Model dosyaları sonraki işler için önbellekte kalır.

Compose yalnızca `127.0.0.1` üzerinden port yayımlar. Redis'e API ve worker, Docker iç ağından `redis:6379` adresiyle erişir. Redis için ana makinede port açılmaz.

> [!WARNING]
> Veritabanını sıfırlamak için `docker compose down -v` kullanmayın. Bu komut yaklaşık 10 GB'lık model önbelleğini de siler. Yalnızca veritabanını sıfırlamak için [`scripts/deneme.py`](../scripts/deneme.py) dosyasının başındaki adımları izleyin.

### Veritabanı göçleri

API her açılışta `init_db()` ile Alembic göçlerini en son sürüme (`head`) kadar uygular. Boş veritabanında ilk göç pgvector eklentisini etkinleştirir, sekiz tabloyu ve iki indeksi oluşturur.

Eski `create_all` kurulumundan geçerken API ve worker imajlarını `docker compose up -d --build api worker` ile yenileyin. API, `rooms` tablosu bulunan ve `alembic_version` tablosu bulunmayan veritabanını `0001_initial` olarak işaretler. Böylece mevcut tabloları yeniden oluşturmadan sonraki göçleri uygular. İlk geçişte elle damgalama veya veritabanını sıfırlama gerekmez.

`0002_sighting_evidence` göçü `sightings.evidence_path` sütununu ekler. Eski kayıtlar korunur ve bu sütun `NULL` kalır. Worker yeni taramalarda kanıt karelerini `MEDIA_DIR/evidence/` dizinine yazar. `0003_fk_indexes` göçü sık sorgulanan üç yabancı anahtara indeks ekler.

`0004_reference_bbox` göçü `item_references.bbox` sütununu ekler. Worker gömme sırasında eşya kutusunu özgün fotoğraf koordinatlarında kaydeder. Eski referanslar kutu hesaplanana kadar yerel eşleştirmede kullanılabilir ve buluta gönderilmez. Göçten sonra önce sayıyı kontrol edin, ardından gerekirse kutusu boş olanları yeniden gömme kuyruğuna alın.

```bash
python -m app.referans_kutulari --dry-run
python -m app.referans_kutulari
```

Bir eşyaya içeriği bire bir aynı fotoğraf ikinci kez eklenmez. Daha önce birikmiş kopyaları önce listeleyin, ardından silin. Süren tarama varken komut çalışmaz.

```bash
python -m app.referans_tekille --dry-run
python -m app.referans_tekille
```

`0005_book_candidates` göçü, taramadan çıkan kitap önerileri için `observations.book_candidates` JSON sütununu ekler. Eski gözlemlerde bu alan boş kalır.

`0006_status_at` göçü, son durum değişikliğinin zamanını tutan `observations.status_at` sütununu ekler. Eski kayıtlarda ilk durum değişikliğine kadar süre hesabında `created_at` kullanılır.

`0007_anchor_photo` göçü, kurulumda onaylanan mobilyaların karesini ve ölçekli kutusunu saklamak için `anchors.image_path` ve `anchors.bbox` sütunlarını ekler. Eski kayıtlarda bu iki alan boş kalır.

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
| `VLM_PROVIDER=openai_compat` | Konum doğrulaması için işaretli fotoğraf veya video karesi, kitap okumak için ilgili kırpım ve raf listesini temizlemek için okunan sırt metinleri gönderilir. Eksik eşya taraması da açıksa küçültülmüş tam görüntü ile eşya ve çapa istemleri gönderilir. |
| Ayrıca `VLM_REFERENCE_SEARCH_ENABLED=true` | Eşyanın türü, referans fotoğraflarından en çok dört kesit, küçültülmüş tam oda fotoğrafı veya video karesi ve doğrulama için aday eşyanın kesiti gönderilir. Yerel dedektör referansta kutu bulamadıysa kesit referans fotoğrafının tamamını kapsar. |
| Ayrıca `SETUP_CHECK_ENABLED=true` | Oda kurarken önerileri onaylamadan önce her önerinin türü ve fotoğraf veya video karesinden alınan kırmızı kutulu kesiti gönderilir. |
| Ayrıca `SETUP_NOTE_ENABLED=true` | Yalnızca not yazıldığında veya videodaki konuşma seçildiğinde, onaydan önce not metni, konuşmanın yazısı, küçültülmüş tam kareler ve yakın kesitler ana bulut hizmetine gönderilir. Denetim açıksa bulunan kesitler eşya hizmetine gider. Ayrı eşya hizmeti açıksa bulunamayan nesnenin tarifi ve küçültülmüş tam kareler ona da gönderilir. |
| Ayrıca `TWIN_ANCHORS_ENABLED=true` | Aynı türden iki mobilyası olan odanın taramasında mobilyaların saklanan kareleri ve taranan kareler küçültülmüş olarak ana bulut hizmetine gönderilir. |
| Ayrıca `SURFACE_CHECK_ENABLED=true` | Kayıtlı mobilyaların üstünde bulunamayan eşyanın işaretli fotoğrafı veya video karesi, yerde mi duvar rafında mı diye ana hizmete gönderilir. Ayrı eşya modeli açıksa önce ona gider, ana hizmete yalnızca olumlu cevabı doğrulamak için gönderilir. |

**Ses kaydı ve video dosyası yerelde kalır.** VLM için görüntü kabul eden bir model seçin. Dış sunucularda HTTPS zorunludur. `CLOUD_API_KEY` ve `OPENROUTER_API_KEY` değerlerini yalnızca `.env` içinde tutun. OpenRouter örneğini [`.env.example`](../.env.example) dosyasında bulabilirsiniz. Değişiklikleri `docker compose up -d api worker` ile uygulayın.

#### Bulut yanıt vermediğinde yerel modelle tarama (A30)

`VLM_LOCAL_FALLBACK_ENABLED=false` varsayılandır. Bulut kullanırken internet kesilince de tarama yapabilmek için önce yaklaşık 6,2 GB'lık modeli indirin:

```bash
docker compose exec ollama ollama pull qwen3-vl:8b-instruct
```

Ardından `.env` içine `VLM_LARGE_MODEL=qwen3-vl:8b-instruct` ve `VLM_LOCAL_FALLBACK_ENABLED=true` yazıp `docker compose up -d api worker` çalıştırın.

Yükleme ekranında **Güçlü yerel model (8B)** tuşu çıkar, tarayıcı seçimi hatırlar.

| | Bulut çalışıyor | Buluta ulaşılamıyor |
| --- | --- | --- |
| Tuş açık | 8B, taramada bulut kullanılmaz | 8B |
| Tuş kapalı | Bulut | `VLM_MODEL` ile seçilen 4B |

Tuş açıkken raftan kitap listesi çıkmaz. Oda kurarken kullanılan not, konuşma ve öneri denetimi tuştan etkilenmez.

- Her taramanın başında ana bulut hizmetine kullanıcı verisi içermeyen kısa bir deneme isteği gider. Hata gelirse 4 saniye sonra bir kez daha denenir.
- İki deneme de başarısızsa taramanın tamamı bu bilgisayarda yapılır. Bağlantının kopması, bakiyenin bitmesi ve anahtarın reddedilmesi aynı şekilde ele alınır.
- Sonuç ekranı ve tarama geçmişi taramanın yerel modelle yapıldığını gösterir.
- Bağlantı taramanın ortasında koparsa sorulamayan eşya boş bırakılır, yarıda yerele geçilmez.
- Oda kurma ekranındaki not, konuşma ve öneri denetimi bulut ister, yerele geçmez.

Aynı iki oda videosunda, canlı kaydın kopyasında ve RTX 4060 dizüstü ekran kartında ölçüldü:

| Video | Düzen | Yeri yazılan eşya | Süre | Tepe ekran kartı belleği |
| --- | --- | --- | --- | --- |
| `odam2` | Bulut kapalı, arama ve ikiz ayrımı kapalı (eski hal) | 1 | 71 sn | 5,0 GB |
| `odam2` | Bulut kapalı, 4B | 10 | 200 sn | 5,9 GB |
| `odam2` | **Bulut kapalı, 8B** | **10** | 264 sn | 7,5 GB |
| `odam2` | Hibrit | 11 | 78 sn | 1,8 GB |
| `odam` | Bulut kapalı, arama ve ikiz ayrımı kapalı (eski hal) | 1 | 59 sn | 5,0 GB |
| `odam` | Bulut kapalı, 4B | 8 | 255 sn | 6,1 GB |
| `odam` | **Bulut kapalı, 8B** | **9** | 361 sn | 7,4 GB |
| `odam` | Hibrit | 9 | 79 sn | 1,8 GB |

`odam2` satırındaki 11. eşya, adı yanlış kaydedilmiş bir eşyadır. Diğer bütün eşyalar iki düzende de aynı yere yazıldı. İki video da geliştirme verisidir, sonuç genellemeyi ölçmez.

Bulutu hiç kullanmadan aynı taramayı yapmak için `VLM_PROVIDER=ollama`, `VLM_REFERENCE_SEARCH_ENABLED=true` ve gerekiyorsa `TWIN_ANCHORS_ENABLED=true` seçin.

#### Eşya soruları için ayrı bir model (A14)

Varsayılan `ITEM_VLM_MODEL=` ayarında tüm görsel sorular seçtiğiniz VLM'e gider. Bulut VLM kullanıyorsanız maliyeti düşürmek için “üstünde mi?” sorularını, eksik eşya taramasını, referansla aramayı ve kurulum önerilerinin denetimini ayrı bir hizmete yönlendirebilirsiniz. Bu hizmet yukarıdaki tabloda ilgili işlem için belirtilen görüntüleri ve istemleri alır. Kitap sırtlarını ve raf listesini ana görsel model işler. Metin yanıtları için `LLM_PROVIDER` seçiminiz korunur.

**Ayrı modeli açmak için** önce bu hizmetle görüntü paylaşımını onayladığınızdan emin olun. `.env` içinde `VLM_PROVIDER=openai_compat` seçin. Ana hizmetin `CLOUD_API_BASE_URL`, `CLOUD_API_KEY` ve `CLOUD_VLM_MODEL` ayarlarını koruyun. Aşağıdaki örnekte `OPENROUTER_API_KEY` satırına ayrı hizmetin anahtarını yazın.

```dotenv
ITEM_VLM_MODEL=qwen/qwen3.7-flash
ITEM_VLM_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_API_KEY=
```

`docker compose up -d api worker` ile uygulayın. `GET /status` yanıtında `item_vlm_enabled` değeri `true` olur. Bu seçim kapalı tarama özelliklerini açmaz. Ollama seçiliyken görseller yerelde kalır.

Eşya modeline yapılan her isteğin süre sınırı 30 saniyedir. Gözlemin veya kurulum taslağının kalan süresi daha kısaysa o süre kullanılır. Ağ veya HTTP hatası, zaman aşımı ya da bozuk yanıtta aynı soru ve ilgili görseller bir kez ana hizmete gider. Referansla aramada eşyayı ayrı model arar, bulduğu kesiti her zaman ana model onaylar. Onay yalnızca bir aday bulununca gerekir. Geçerli “hayır” ve boş sonuçlar yeniden sorulmaz. Art arda iki hatadan sonra kalan soruları ana model yanıtlar. Yeni gözlemde veya taslakta eşya modeli tekrar denenir.

**Geri dönüş için** `.env` içinde model adını silerek satırı `ITEM_VLM_MODEL=` şeklinde bırakın ve `docker compose up -d api worker` çalıştırın. Ayrı hizmetin adresi ve anahtarı dosyada kalabilir.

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
- Son bilinen konumu başka bir odada olan eşya sorulmaz. Hiç görülmemiş veya son konumu taranan odada olan eşyalar diğer koşulları sağlıyorsa sorulur.
- Tarama, konum doğrulamasını ve kitap okumayı yöneten `VLM_ENABLED` ayarından bağımsızdır.
- `VIDEO_MAX_MISSING_VLM_FRAMES=5` taramayı video başına en net beş uygun kareyle sınırlar. `0` yalnızca videodaki eksik eşya taramasını kapatır.

Değişiklikleri `docker compose up -d worker` ile uygulayın.

### Referansla kişisel eşya arama

`VLM_REFERENCE_SEARCH_ENABLED=false` varsayılandır. Arama bu ayar açıkken ve süre bütçesi pozitifken çalışır. `GET /status` yanıtındaki `vlm_reference_search_enabled` bu iki koşulu birlikte gösterir. Soruları `VLM_PROVIDER` ile seçilen model yanıtlar. Yerelde `VLM_MODEL=qwen3-vl:8b-instruct` önerilir. `VLM_ENABLED` konum doğrulamasını ve kitap okumayı, `VLM_MISSING_ITEMS_ENABLED` referanssız eşya aramasını ayrı ayrı yönetir.

Worker yerel eşleştirmenin bulamadığı, gömmesi hazır kişisel eşyaları arar. Kitaplar ve yığın üyeleri kapsam dışıdır. Konumu belirsiz bir tespit de eşyanın görüldüğü anlamına gelir. Videoda tek bir karede bile tespit varsa o eşya yeniden aranmaz.

1. Çapa bulunan görüntüde eşya başına ayrı bir istek yapılır. Modelin güven puanı en az 80/100 ve kutunun her kenarı özgün fotoğrafta en az 8 piksel olmalıdır.
2. Model, kutunun her yanında %15 pay bırakılarak alınan kesiti aynı referanslarla karşılaştırır. İkinci onay gelmezse veya kutu başka bir eşya ya da çapayla çakışırsa (IoU ≥ 0,50) aday elenir.
3. Konum geometriyle ve açıksa mevcut VLM doğrulamasıyla belirlenir. Belirsiz konum kaydedilmez. Kanıt karesinde eşya kutusu çizilir. Kayıtta `detail.source=vlm_reference` ve güven 0,70 olur.

Bulutta aynı anda en çok altı farklı eşya aranır. Yerel model eşyaları sırayla arar. Yanıtlar hangi sırada gelirse gelsin kutular küçük eşya kimliğinden başlayarak değerlendirilir. Videoda her eşya için çapa görünen en net `VIDEO_MAX_MISSING_VLM_FRAMES` kare sırayla denenir. Kutu çakışırsa sıradaki kareye geçilir. İlk kabulde o eşya için arama durur. `0` iki aramayı da yalnızca videoda kapatır. Aramaya doğrudan ana modelle başlanırsa bozuk yanıt aynı adımda bir kez yinelenir. Tüm çağrılar gözlemin `VLM_BUDGET_SECONDS` süresini paylaşır.

Geliştirme setinde aramayı tek başına ölçmek için worker ortamında aşağıdaki komutu kullanın. Komut `VLM_PROVIDER` ile seçilen modeli kullanır, `openai_compat` seçiliyse fotoğraflar buluta gider. Referansları yerel dedektörle keser, ardından taramadaki iki adımı çalıştırır. Veritabanına yazmaz. `_DOKUNMA.txt` içeren setleri reddeder.

```bash
python -m app.degerlendir_referans <klasör> --prompts "thermos, bottle, water bottle" --limit 10
```

`referans/` ve `pozitif/` zorunlu, `negatif_zor/` isteğe bağlıdır. `--limit` pozitif ve zor negatif fotoğrafların toplamını sınırlar. İki gruptan sırayla birer fotoğraf alınır. Sınır verilmezse tümü ölçülür. Çıktıda doğru tespit, kaçan eşya, yanlış tespit, doğru ret ve sağlayıcının bildirdiği token sayıları yer alır. Ağ hatası, bozuk yanıt veya süre aşımı yüzünden ölçülemeyen fotoğraflar ayrı sayılır.

### Oda videosu tarama (Seçenek A+)

**Tara** sayfasında odayı seç. MP4, MOV, WebM, MKV, AVI veya M4V dosyasını seçip ya da alana sürükleyip **Yükle ve tara** düğmesine bas. Varsayılan yükleme sınırı **100 MB**. Tarama videonun ilk **30 saniyesini** kapsar. Çekim sırasında kamerayı yavaşça hareket ettir.

1. **Kare seçimi.** `POST /observations/video`, `room_id` ve `video` form alanlarını alır. Video yerelde saklanır. FFmpeg saniyede 2 kare örnekler. İlk 60 adaydan bulanık veya birbirine çok benzeyen kareler elenir ve en fazla 10 anahtar kare seçilir. Geçici JPEG dosyaları hata durumunda da silinir.
2. **Toplu işleme.** Worker, yüklü Ollama modelini boşaltır. YOLOE tüm kareleri tarar. Ardından gerekirse H2+ modelleri sırayla çalışır. Derinlik modeli yalnızca tespit yapılan kareleri işler. Her aşamanın sonunda ilgili model boşaltılır. Geometri ve DINOv2 eşleştirmesi tamamlandığında `Vision.unload()` çağrılır.
3. **Görsel doğrulama.** Açıksa önce referansla arama yapılır. VLM gerekirse belirsiz konumları kontrol eder. Kitap sırtlarını okumak için kitaplık ve kitapların en geniş alanı kapladığı en fazla üç kare seçilir. Alanlar eşitse daha net kareye öncelik verilir.
4. **Oylama.** Her eşya için en çok oy alan konumun en güvenilir tespiti kaydedilir. Konumu belirsiz tespitler oylamaya katılmaz. En yüksek oy sayısında eşitlik varsa o eşya için kayıt oluşturulmaz.

Arayüz, işi `GET /observations/{obs_id}` ile izler ve sonuçları `GET /observations/{obs_id}/sightings` ile alır. **3/5 kare**, taranan beş anahtar karenin üçünde aynı konumun bulunduğunu gösterir. Bu sayılar sırasıyla `detail.video_frames` ve `detail.video_total_frames` alanlarında saklanır.

### Medya saklama ve temizleme

İki seçenek de varsayılan olarak kapalıdır. `.env` değişikliklerini `docker compose up -d api worker` ile uygulayın.

- `VIDEO_DELETE_RAW_AFTER_PROCESS=true` ise worker, video taramasını başarıyla kaydettikten sonra ham videoyu siler. Fotoğraflar, başarısız taramaların videoları ve JPEG kanıtları bu adımdan etkilenmez.
- `MEDIA_RETENTION_DAYS=0` kayıtlı gözlem ve kanıtların yaşa göre temizliğini kapatır. `--days` o çalıştırma için ayarı geçersiz kılar. Oda taslaklarının ömrü bağımsızdır. Yeni taslak açılırken ve temizlik komutu çalıştığında `MEDIA_DIR/setup/` altındaki 24 saatten eski taslaklar silinir. `--dry-run` bunları ayrı sayar ve silmez.

Önce silinecek dosya sayısını ve toplam boyutu kontrol edin. İkinci komut 30 günden eski, tamamlanmış veya hatalı gözlemlerin dosyalarını ve artık güncel olmayan eski kanıtları kalıcı olarak siler.

```bash
docker compose exec api python -m app.medya_temizle --days 30 --dry-run
docker compose exec api python -m app.medya_temizle --days 30
docker compose exec api python -m app.medya_temizle --orphans --dry-run   # hiçbir kayda bağlı olmayan dosyalar
```

Komut yalnızca `MEDIA_DIR` içindeki dosyaları temizler. Referanslar, `references/` dizini, mobilya kareleri, kuyruktaki dosyalar ve her eşyanın son bilinen konumuna ait kanıt yaşı ne olursa olsun korunur. Aynı dosyayı kullanan tek bir korumalı kayıt bile silmeyi engeller. Gözlem ve konum geçmişi saklandığı için en sık görülen yerlerin sayıları değişmez.

Süresi dolmuş bir kaydın dosyası diskte zaten yoksa komut yalnızca kayıttaki kırık yolu boşaltır. `--orphans`, yarıda kesilen işlerden `voice/` ve `evidence/` altında kalan, hiçbir kaydın kullanmadığı ve bir saatten eski dosyaları da siler. `--days` olmadan da çalışır.

### Sesli soru ve konum notu

**Eşyalarım** sayfasında soru kutusundaki mikrofonu kullan. Not eklemek için **Ses dosyası veya konum notu** bölümünü aç. **Söylediğim oda** seçili gelir. **Sesli konum notu** düğmesine basıp “Anahtar salondaki masanın üstünde” gibi bir cümle söyle. Konuşman bitince aynı düğmeye tekrar bas. Mikrofon kapanır ve algılanan metin sonuçla birlikte görünür. Mikrofon yerine en fazla **20 MB** boyutunda WAV, MP3, M4A, OGG, WebM, FLAC, Opus, AAC veya MP4 dosyası seçebilirsin.

- `POST /voice/ask`, “Termosum nerede?” gibi soruları `/ask` ile aynı akışta yanıtlar.
- `POST /voice/note` varsayılan olarak `room_id` olmadan gönderilir. API sırasıyla söylenen oda adını, çapaların işaret ettiği tek odayı ve varsa kayıtlı tek odayı değerlendirir. Odayı listeden seçersen arayüz `room_id` gönderir. Tek bir eşya, oda, çapa ve ilişki belirlenemezse API HTTP 422 döndürür ve kayıt oluşturmaz.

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

Güncel Node kuruluysa Python paketi arayüzün DOM gerektirmeyen testlerini de çalıştırır. Node yoksa yalnızca bu adım atlanır. Ayrı çalıştırmak için proje kökünde `node --test backend/tests/web.test.mjs` komutunu kullan. Uygulamanın çalışması için Node gerekmez.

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

Birim, API, göç ve arayüz testlerinde Node kurulu ortamda `python -m pytest -q -W error -p no:cacheprovider` sonucu **`2415 passed, 1 skipped`**. Testler GPU veya ağ bağlantısı gerektirmez.

### Oda kurma önerilerinin denetimi

Gözle etiketlenen 75 öneride (oda videosu ve `data/odalar` içinden 14 fotoğraf, `qwen/qwen3.7-flash`) üç tur ölçüldü. 17 yanlış öneriden her turda **11'i** yakalandı, 58 doğru öneriden **0, 1 ve 1'i** elendi. Videodaki iki tuvalet kâğıdı rulosu üç turda da yakalandı. Kaçanlar çoğunlukla bardak biçimli mumlardı. 14 çeldirici kelimenin hiçbiri ruloyu yerel dedektörde ayıramadı. Bir kurulumun maliyeti yaklaşık 0,02 sent, süresi 3-6 saniyedir. Modelin Türkçe tarifleri karanlık kesitlerde tuhaf olabildiği için ekranda gösterilmez.

**Paralel referans araması.** Yerel tanıma kapatılıp 7 referanslı eşyanın hepsi buluta bırakıldığında aynı videonun taraması **142 saniyeden 85 saniyeye** indi. Olağan taramada 95 saniye yerine 68 saniye ölçüldü. Bulunan eşyalar ve çağrı sayısı pratikte aynı kaldı.

### Eşya soruları için ayrı model

`deepseek-flash` ana model, `qwen/qwen3.7-flash` eşya modeli iken ölçüldü. “Kendi eşyalar” satırı ayara girmeyen 14 doğru karedir:

| | Yalnız DeepSeek | Her iki adım Qwen | Qwen arar, DeepSeek onaylar |
| --- | --- | --- | --- |
| Kendi eşyalar, 5 tur | 14, 14, 14, 14, 14 | 11, 13, 13, 12, 12 | **14, 14, 14, 14, 14** |
| Hazırlık setleri, 5 turun ortalaması | 16,8/20 | 16,4/20 | 18,2/20 |
| “Üstünde mi?” (`data/masalar`) | 31/32 | 31/32 | 31/32 |
| Kitap adları, emin olunanların doğrusu | yaklaşık %94 | yaklaşık %79 | DeepSeek okur |

Bölünmüş düzen 263 tuzaklı tam sınavda 8 kez çalıştırıldı: 7 turda 13-14 doğru ve ortalama 2,4 yanlış, bir turda ise nedeni bulunamayan **0/14** çıktı (istekler aynıydı, hata dönmedi). Yalnız DeepSeek aynı sınavda 1-2 yanlış verdi. Qwen aynı görselleri yaklaşık iki kat token sayar, bu yüzden toplam maliyet liste fiyatındaki kadar değil yaklaşık yarı yarıya düşer ve tarama biraz uzar.

**Fotoğraf boyutu.** Eşya modeli görseli 32 px'lik karelerle sayar. Referansla aramada yalnızca ona giden oda fotoğrafı kısa kenarı 1024 olacak şekilde küçültülür, ana modele giden görseller değişmez:

| Kısa kenar | 3456 × 4608 fotoğrafın token'ı | Kendi eşyalar, 5 tur | Hazırlık (21 doğru, 210 tuzak) | 263 tuzakta yanlış |
| --- | --- | --- | --- | --- |
| 768 | 793 | 13, 14, 14, 12, 14 | 19 doğru, 2 yanlış | 4 |
| **1024** | **1401** | **14, 14, 14, 14, 14** | **20 doğru, 0 yanlış** | **3** |
| 1152 | 1753 | 14, 14, 14, 14, 14 | 19 doğru, 4 yanlış | 1 |
| 1536 (önceki) | 2519 | 14, 14, 14, 14, 14 | 18-19 doğru, 1-2 yanlış | ortalama 2,4 |

Tuzak sayılarındaki fark turlar arasındaki doğal oynama kadardır. Özgün boyutta gönderilen fotoğraf da 2519 token tuttu, yani hizmet büyük görseli kendisi küçültüyor.

### Raftan okunan kitap listesi

Aynı gerçek salon fotoğrafı (5 katlı raf, 3456 × 4608) küçültülerek `deepseek-flash` ile ölçüldü. Doğruluk, modelin emin olduğu adların fotoğrafta gözle görülen kitaplarla karşılaştırılmasıdır:

| Bir raf katının fotoğraftaki yüksekliği | Emin olunan | Doğru |
| --- | --- | --- |
| 1037 px (özgün fotoğraf) | 46 | **%91** |
| 675 px | 50 | %82 |
| 495 px | 47 | %70 |
| 203 px | 17 | %64 |

Sırtlar okunmayacak kadar küçükken model gerçek ama rafta olmayan kitap adları uydurabiliyor. Bu yüzden 600 px altında hiçbir kitap hazır işaretli gelmez ve ekran yaklaşıp yeniden çekmeyi önerir. Kitaplığın üstü veya altı kadraj dışındaysa kaç katın göründüğü bilinmez, orada en az 1600 px genişlik de yeterlidir. Tek fotoğrafla ayarlandı, başka kitaplıklarda sonuç değişebilir. Eklenen 44 kitabın 42'si aynı fotoğraf yeniden tarandığında kitaplıkta bulundu. Kitaplıkta toplam 8'den fazla kitap varsa oda çiziminde her kat tek sıra ince sırtla gösterilir, adlar başlığın altındaki listede yer alır. Bir tarama 12 çağrı ve yaklaşık 9 bin token kullandı.

### Referansla bulut araması

Bu sürümün koduyla, `data/benim_esyam` altındaki 7 geliştirme setinde ve `deepseek-flash` ile ölçüldü (231 fotoğraf ve eşya çifti, yaklaşık 263 bin token):

| | Doğru | Yanlış |
| --- | --- | --- |
| Yerel DINOv2 (eşik 0,35) | 13/21 | 0/210 |
| Yerel, kaçırınca referansla arama | **19/21** | 0/210 |

Yanıtlar her çalıştırmada birebir aynı değildir: aynı istemlerle yapılan ön denemede sonuç 20/21 doğru ve 1/210 yanlıştı. İkinci adım olmadan yanlışlar 14/210 oluyordu, çoğu birbirine benzeyen siyah farelerdi. İstemler bu setlerde ayarlandı. Ayara girmeyen kendi eşyalarımızla yapılan sınavda 14/14 doğru ve 1/263 yanlış çıktı, ancak üç eşyanın referansı aynı videodan geliyordu. Modelin kutusu yer hesabına yeter ama yerel dedektörünki kadar sıkı değildir, kanıt karesinde biraz kayabilir. Gerçek bir oda videosunda 18 çağrı ve 18 bin token kullanıldı.

### Mobilyaya ikinci bakış

| Set | Tek bakış | İki bakış |
| --- | --- | --- |
| `data/masalar` (ayar, geometri) | 18/32 | **24/32** |
| `data/masalar` (ayar, VLM ve eksik eşya taramasıyla toplam kapsama) | 28/37 | **33/37** |
| `data/ornek` (ayar) | 13/13 | 13/13 |
| `data/test1` (dokunulmamış) | 15/17 | 15/17 |

Kapsama satırı aynı birleştirmeyi yapan ön deneyle, diğerleri bu sürümün koduyla ölçüldü. `data/odalar` klasöründen rastgele seçilen 70 fotoğrafta yatak dışındaki her mobilya türü en az eskisi kadar bulundu (komodin 55 → 64, masa 51 → 55, sandalye 51 → 55 fotoğraf). Yatakta küçük karede onay kuralı 3 tespiti eledi: gözle bakıldığında 2'si gerçek yatak, 1'i yanlıştı. Ek süre kare başına yaklaşık 0,2 saniyedir.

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

![Dağınık çalışma masasında H2 defter uzmanı ÖNCE/SONRA (daginik21)](images/h2_once_sonra_daginik21.jpg)

**Solda** taban `yoloe-26s-seg` (3/4 tespit, 2/4 3B “üstünde”) · **Sağda** canlı `H2 @ 0.30` (4/4 tespit, 3/4 3B “üstünde”). Mor maske, `0,54` güven puanıyla tespit edilen spiralli açık defteri gösteriyor.

![Yoğun çalışma masasında H2 defter uzmanı ÖNCE/SONRA (daginik13)](images/h2_once_sonra_daginik13.jpg)

**Solda** taban `yoloe-26s-seg` (3/5 tespit, 1/5 3B “üstünde”) · **Sağda** canlı `H2 @ 0.30` (4/5 tespit, 2/5 3B “üstünde”). H2, arka plandaki açık defteri `0,44` güven puanıyla tespit etti.

### Kişisel eşya eşleştirme

DINOv2 eşleştirmesi 8 geliştirme seti ve 1.454 negatif kutu üzerinde değerlendirildi. `pad_square` ile F1 skoru **0,718’den 0,800’e** yükseldi. Canlı doğrulamada sistem, siyah Stanley termosu gerçek 4K oda videolarının tamamında (**3/3**) sıfır yanlış pozitifle tanıdı.

### Kitap sırtı OCR

Ölçümde 3 gerçek ev kitaplığından 18 başlık ve 5 çeldirici kullanıldı.

| Model | F1 | Kesinlik | Halüsinasyon |
| --- | ---: | ---: | ---: |
| Qwen3-VL 4B (yerel) | 0,453 | 0,857 | 0 |
| DeepSeek-V4.1-Flash (bulut) | 0,519 | 0,933 | 0 |

**İkinci okuyucu (PaddleOCR).** Görsel modelden sonra hâlâ yeri bulunamayan kayıtlı kitaplar `PP-OCRv5` ile raflarda yeniden aranır (`BOOK_OCR_ENABLED=true`). İşlemcide çalışır, ekran kartı belleği kullanmaz, görüntü dışarı gitmez. Aynı raf şeritlerinde ölçüldü, hiçbir satırda yanlış kitap yoktu:

| Okuyan | Aynı evin rafı, 4 fotoğraf, 86 kitap | Yabancı raflar, 32 kitap |
| --- | ---: | ---: |
| Qwen3-VL 4B (yerel) | 47 | 26 |
| DeepSeek (bulut) | 54 | 30 |
| **Qwen3-VL 4B + PaddleOCR (yerel)** | **55** | **30** |
| DeepSeek + PaddleOCR | 56 | 30 |

Kayıtlı 65 kitapla gerçek salon taramasında bulunan kitap sayısı yerelde 31'den 42'ye, bulut açıkken 38'den 44'e çıktı. Tarama 13-24 saniye uzadı.

Bulut VLM açıkken bir geliştirme klasöründeki kitap listelerini ölçmek için aşağıdaki komutu kullanın. `K` kitaplığın raf sayısıdır. Araç fotoğraf başına kitapları, emin olunanların sayısını ve okuma ile temizlemenin toplam token kullanımını yazdırır. Etiket gerekmez. Veritabanına yazmaz ve kendisinde veya üst dizinlerinde `_DOKUNMA.txt` olan klasörleri reddeder.

```bash
python -m app.kitap_listesi_dene <klasör> [--limit N] --levels K
```

### Ölçüm komutları

Değerlendirme araçları etiketleri `beklenen.json` dosyasından okur ve veritabanına yazmaz. İlgili veri klasörleri hazır olduğunda komutları worker içinde çalıştırın. Köşeli parantezler isteğe bağlı seçenekleri gösterir.

```bash
python -m app.degerlendir /data/masalar [--tek-bakis] [--no-specialist] [--vlm] [--vlm-missing]
python -m app.degerlendir_kitaplik /data/kitaplik [--no-draw]
```

- `app.degerlendir` ve `app.kesfet` masa modunda `desk` ile `table` için taramadaki ikinci bakışı kullanır. `app.kesfet --oda` raf dışındaki tüm çapa gruplarına bakar. Önceki davranışla karşılaştırmak için aynı ölçümü `app.degerlendir` ile bir kez de `--tek-bakis` ekleyerek çalıştır. Bu seçenek yalnızca mobilya geçişini kapatır.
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
│   │   ├── drafts.py         # Geçici oda taslakları ve temizlik
│   │   ├── kinds.py          # Mobilya ve eşya türleri
│   │   ├── room_setup.py     # Oda taslağından onaylı kayıtlar
│   │   ├── oda_kur_dene.py   # Bağımsız öneri denemesi
│   │   ├── ui_reads.py       # Arayüz listeleri ve sayaçları
│   │   ├── removal.py        # Bağlı kayıtlar, tarama koruması ve silme sonrası dosya temizliği
│   │   ├── models.py         # Veritabanı modelleri
│   │   ├── spatial.py        # Konum ve destek ilişkileri
│   │   ├── media.py          # JPEG önizlemeleri ve işaretli kanıt kareleri
│   │   ├── medya_temizle.py  # Süresi dolan gözlem dosyaları ve eski kanıtların temizliği
│   │   ├── textmatch.py      # Türkçe ad ve kitap başlığı eşleştirme
│   │   ├── whereabouts.py    # Son ve en sık görülen konumlar
│   │   ├── llm.py            # Kayıtlara dayalı yanıtlar
│   │   └── worker/           # Görüntü, video ve ses işleme
│   └── tests/                # Birim ve API testleri
├── web/index.html            # Arayüz kabuğu
├── web/assets/               # app.css, ekranlar, ortak ES modülleri ve oda çizimleri
├── docs/*.md                # Konu konu geliştirici notları (API, görüntü, bulut, kurulum, arayüz)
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
- [x] **Görev 7.1** — Türkçe konum ayrıştırma ve belirsiz konumu reddeden sıkı yazma yolu.
- [x] **Görev 7.2** — GPU kilidi ve süre sınırları, yerel istek koruması, öncelikli ses kuyruğu, `0003_fk_indexes`.
- [x] **Görev 7.3** — Yanlış konum kapıları, gerçek çekim zamanı, video ve OCR düzeltmeleri.
- [x] **Görev A1 ve A2** — Arayüz için liste ve durum uçları, hızlı yanıt, kısmi düzenleme ve bağlı kayıtları koruyan silme işlemleri.
- [x] **Görev A3** — Derlemesiz web arayüzü, yaşayan oda çizimi, bulucu çerçeve ve tarama takibi.
- [x] **Görev A4** — Çekimli konum başlıkları, sayısal raf katı ve video kanıtından önizleme.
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
- [x] **Görev A19** — Taramayı yeniden deneme, medya boyutunu önbelleğe alma, modelleri önce diskten açma, köken koruması ve GitHub Actions testleri.
- [x] **Görev A20** — Fotoğraf veya video notundan ad, sahiplik ve seçim önerme, kaçan nesneleri bulma ve onaydan sonra tarama.
- [x] **Görev A21** — Videodaki konuşmayı yerelde yazıya dökme ve her nesneyi söylendiği andaki karelerde bulma.
- [x] **Görev A22** — Odasız konum cümlesini `room_required` ile reddetme ve yığın konumlarını tek gözlemde toplama.
- [x] **Görev A23** — Kurulum, istem değişikliği ve kutu tamamlamada referans fotoğraflarını tek işte toplu gömme.
- [x] **Görev A24** — Aynı türden ikinci mobilyayı ekleme ve taramada ayırt etme.
- [x] **Görev A25** — Kurulumda videoyu üç kez yerine bir kez açma (159 sn → 118 sn, kareler aynı).
- [x] **Görev A26** — Yerde ve duvar rafında duran eşyaların yerini görsel modele sorarak yazma.
- [x] **Görev A27** — Notta veya konuşmada geçip bulunamayan eşyaya ikinci kez bakma.
- [x] **Görev A28** — Taramada bulunamayan eşyayı yerelde referans fotoğrafıyla arama.
- [x] **Görev A29** — Görsel modelin kaçırdığı kitapları PaddleOCR ile yerelde okuma.
- [x] **Görev A30** — Fotoğrafla eşya aramayı ve ikiz mobilya ayrımını yerel modelle de yapma, bulut yanıt vermezse yerele geçme.
- [ ] **Aşama 6** — Mevcut API'yi kullanan mobil uygulama.
