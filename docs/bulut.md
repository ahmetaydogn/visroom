# Görsel model (VLM) ve bulut

Bu belge `AGENTS.md` ve `CLAUDE.md` içindeki kısa kuralların ayrıntısıdır. Kod değişince burayı da güncelle.

## Konum doğrulama ve eşya modeli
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

## Yerde ve duvar rafında
- `SURFACE_CHECK_ENABLED=false` varsayılandır. `true`, `VLM_ENABLED=true` ve pozitif süre bütçesi birlikte
  `surface_check_active` ve `/status` içindeki `surface_check_enabled` değerini `true` yapar. Yerel modelle de çalışır.
- Geometri ve `ask_on` eşyaya "üstünde" veya "içinde" diyemezse `vlm.ask_surface` aynı kırmızı kutulu görselle
  eşyanın neyin üstünde durduğunu sorar: `floor`, `wallshelf`, `furniture`, `hanging`, `unsure`. Önce eşya modeli yanıtlar.
  `floor` veya `wallshelf` derse ana model de aynı cevabı vermelidir. Vermezse veya yanıtlamazsa yer yazılmaz, eşya
  modeli bu işte devre dışıysa hiç sorulmaz. İki modelin de onayı gerektiği için sıra kararı değiştirmez, eşya modeli
  soru başına üçte bir ücretle çalıştığı için önce gelir. Ayrı eşya modeli yoksa (tek bulut modeli veya yerel) yalnızca `floor` kabul edilir.
- `surface_question` metni ölçülmüştür, koru. `ask_on` sorusunu "floor" ile kullanma: 161 eşyanın 16'sına yanlış
  "yerde" dedi, çünkü masadaki eşya da "yerdeki bir şeyin üstünde" sayıldı.
- Ölçüm (25.12.2026): beş ayar setinden, geometrinin yer söyleyemediği 237 eşya. 76'sı yerde, 29'u duvar rafındaydı.

| Kural | Yerde: doğru | Yerde: yanlış | Rafta: doğru | Rafta: yanlış |
| --- | --- | --- | --- | --- |
| **DeepSeek ve Qwen aynı cevabı verirse** | 73/76 | 0/161 | 29/29 | 2/208 |
| Yalnızca DeepSeek | 73/76 | 0/161 | 29/29 | 5/208 |
| Yalnızca Qwen | 76/76 | 5/161 | 29/29 | 10/208 |
| Yerel `qwen3-vl:4b-instruct` | 62/76 | 1/161 | 29/29 | 15/208 |

- Modeller sıcaklık 0'da bile aynı soruya hep aynı cevabı vermiyor. Aynı eşyalar `ask_surface` ile yeniden sorulunca
  yerde 69/76 ve rafta 28/29 doğru çıktı, yanlışlar değişmedi (0 ve 2). Eşya modeli öne alınınca yerde 72/76 ve
  rafta 28/29 doğru, 1 ve 2 yanlış çıktı. Yeni yanlış kitaplığın en alt gözündeki karanlık bir kutuydu, iki model de ona
  5 sorunun 5'inde "yerde" dedi. Fark sıradan değil, modellerin değişen cevaplarından geliyor.
- Soru başına DeepSeek yaklaşık 580 (0,45 kuruş), Qwen 850 token (0,13 kuruş) harcar. Ana modele 237 eşyanın yaklaşık
  yarısında gitmek gerekiyor. Önbelleksiz hesapla 237 eşya yaklaşık 120 kuruş yerine 85 kuruş tutar.
- Sınırlar: kural birkaç seçenek arasından aynı fotoğraflarda seçildi, etiketleri tek kişi verdi, belirsiz 77 eşya
  ölçüme girmedi. Odada iki duvar rafı varsa hangisi olduğu bilinmez. Geometrinin yanlışlıkla "üstünde" dediği eşya
  (yerdeki 83 eşyanın 7'si) sorulmadığı için düzelmez.

## Eksik eşya ve referansla arama
- Eksik eşya taraması `VLM_MISSING_ITEMS_ENABLED=false` ile kapalıdır ve ek çağrı maliyeti yoktur.
  `VLM_ENABLED` ayarından bağımsızdır. Açıldığında YOLOE'nin hiç bulamadığı adaylar fotoğraf başına
  tek JSON isteğinde sorulur. Referanslı eşyalar, kitaplar, yığın üyeleri ve ortak istemli adaylar hariçtir.
  `_missing_items` son bilinen konumu başka odada olanları (`catalog.elsewhere`) da eler.
  Hiç görülmemiş veya son yeri bu oda olan eşyalar aynı kurallarla sorulur.
  `VIDEO_MAX_MISSING_VLM_FRAMES=5` taramayı en net beş uygun kareyle sınırlar. `0` yalnızca videoda taramayı kapatır.
- Referansla arama varsayılan olarak kapalıdır. `VLM_REFERENCE_SEARCH_ENABLED=true` ve pozitif süre bütçesi birlikte
  gerekir. `/status` bu iki koşulun sonucunu `vlm_reference_search_enabled` ile verir. `VLM_PROVIDER=ollama` iken soruları
  yerel model yanıtlar, farkları "Bulutsuz çalışma" bölümündedir.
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

## Kitap sırtları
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

- **İkinci okuyucu (`BOOK_OCR_ENABLED=true`, tamamen yerel):** `pipeline._read_shelves_by_ocr` görsel modelden ve onun süre
  bütçesinden sonra çalışır, görsel model kapalıyken de. Yalnızca hiçbir karede yeri bulunamayan kayıtlı kitapları yazar,
  bulunmuş kitaba dokunmaz. `worker/spine_ocr.py` resmî PP-OCRv5 ONNX modellerini (13 MB, sürümü sabit) işlemcide çalıştırır.
  Eşleştirme eşiği `MATCH_RATIO = 0.84`: 0,72'de "SARAN" Satranç'a, "Ca" Çan'a uydu.
  Dört harften kısa adlar aranmaz (`MIN_TITLE`): "Çarpık Aşk" sırtından yalnızca "AŞK" okundu. Kayıtlı 65 kitap, bulunmadıkları
  21 raf fotoğrafında (550 satır) bu iki kuralla hiç eşleşmedi. Bulunmuş kitaplar rakip olarak katalogda
  kalır. Buluta giden ham satır listesine (`lines`) OCR satırı eklenmez, etkisi ölçülmedi. Süre sınırı (`OCR_SECONDS`) yalnızca
  raflar arasında denetlenir: yarım okunan rafta kat çelişkisi görülmez.
  88 MB'lık `server_det` aynı salonu 72 sn'de okudu ve toplamda yalnızca bir kitap fazla buldu, `mobile_det` 15 sn sürüyor.

## Kurulum önerilerini denetleme
- `SETUP_CHECK_ENABLED=false` varsayılandır. Yalnızca `true` ve `VLM_PROVIDER=openai_compat` birlikteyken
  `/status` içinde `setup_check_enabled=true` olur. Yükleme ekranında kesitlerin onaydan önce gideceği
  hizmeti açıkça belirt. Denetim ve not kapalıysa kurulum buluta istek yapmaz. Denetim açıksa `discover_room` yalnızca
  öneriler hazır olduktan ve dedektör ile GPU kilidi bırakıldıktan sonra kesitleri gönderir. Taslağa özel 60 sn bütçeyi en çok
  sekiz paralel istek paylaşır. Öneri başına bir kez sor, yalnızca ayrı eşya modeli hata verirse ana modele dön.
  Özgün karede kutunun uzun kenarının %40'ı kadar her yanda pay bırak. Kesitin uzun kenarını 320–640 px
  aralığına getir, kırmızı kutu çiz ve JPEG 90 gönder. `kinds.CHECK_LABELS` ve `vlm.check_suggestion`
  istemini koru. Sıcaklık 0, `max_tokens=200`. Geçerli yanıtta `check_object` en çok 40 karakterdir.
  Karanlık kesitlerde tuhaf adlar üretebildiği için arayüzde gösterme, yalnızca genel notu yaz.
  `correct=false` ise `check=doubt` ve `selected=false` olur. Mobilyayı arayüzde grubun sonunda notla göster. Eşyayı
  kapalı “Elenenler” listesine koy, notta geçiyorsa listede bırak. Hepsinde seçime izin ver. 200 odadan rastgele örnekte
  48 eşya reddinin 1'i, 40 mobilya reddinin 3'ü kesin yanlıştı. Reddedilen mobilyaların yarısı yanlış adlı gerçek mobilyaydı.
  `check=ok` yalnızca `kinds.CHECK_SELECTS` türlerini (sandalye, 10 zayıf kutunun 10'u doğruydu) işaretler.
  Denetim reddettiği mobilyaya başka bir ad verdiyse `kinds.renamed_kind` yalnızca `CHECK_RENAMES` içindeki ölçülmüş çiftleri
  kabul eder. Taslakta veya odada o tür yoksa `discovery.use_checked_names` öneriyi yeni türle işaretli sunar, eski adı
  `renamed_from` alanında tutar. Eski istemi çapaya ekleme: "chair, stool" gerçek videoda sandalyedeki çantayı kaybettirdi. İstek hatasında veya bütçe dolunca öneriyi koru ve taslağı tamamla. Eski taslaklarda
  iki alan da `None` olur. İptal edilmiş taslağı geri getirme.
- Eşya modeli Türkçe adın içine Çince karakter karıştırabiliyor. `check_suggestion` adda yalnızca Latin harflerini
  bırakır. Hiç Latin harfi yoksa yanıt geçersizdir ve ana modele sorulur.

## Fotoğraf veya video notu
- `SETUP_NOTE_ENABLED=false` varsayılandır. Yalnızca açık onayla `true` seçildiğinde ve
  `VLM_PROVIDER=openai_compat` iken `/status` içinde `setup_note_enabled=true` olur. Denetimden bağımsızdır.
  Kurulum veya Tara ekranında not yazılırsa **öneri onayından önce** ana bulut hizmetine not metni,
  küçültülmüş tam fotoğraflar veya seçilen video kareleri ve kutuyu daraltmak için kesitler gider.
  Video dosyası yerelde kalır. Not boşsa bu isteklerin hiçbiri yapılmaz.
- `worker/notes.py` içindeki ölçülmüş PARSE, FIND ve TIGHT istemlerini koru. Üçü de ana
  `cloud_vlm_model` modeline, sıcaklık 0 ve sırasıyla 2000, 300, 150 yanıt token sınırıyla gider.
- **İkinci bakış:** Ana model nesneyi bulamazsa veya denetim kutuyu reddederse ve ayrı eşya hizmeti açıksa aynı FIND
  (konuşmada SPEECH_FIND) istemi eşya modeline de sorulur. Yani **nesnenin tarifi, konuşma cümlesi ve küçültülmüş
  tam kareler eşya hizmetine de gider.** Son kutuyu yine ana model çizer. Ayrı hizmet yoksa ikinci bakış yapılmaz.
  `SETUP_CHECK_ENABLED` de açıksa bulunan nesnelerin türü ve kırmızı kutulu kesiti `check_suggestion`
  ile eşya hizmetine gider. Ayrı hizmet yoksa veya yanıt alınamazsa ana hizmet kullanılır.
  Notun tüm aşamaları ve kesit denetimleri kendilerine ayrılan 60 saniyeyi paylaşır. Aynı anda
  en fazla altı istek çalışır. İptal edilen taslakta yeni istek başlatma.
- “Videodaki konuşmamı kullan” kutusu her ziyarette kapalı gelir. Açılırsa ses yerelde yazıya dökülür, ses kaydı ve
  video dosyası buluta gitmez. Ana hizmete cümlelerin tamamı, söylendikleri andaki küçültülmüş kareler ve yakın kesitler
  gider. Arkadaki konuşmalar da yazıya dökülebilir, bu uyarıyı arayüzden kaldırma.
  SPEECH_PARSE en çok 3500, SPEECH_FIND 300 yanıt token kullanır ve aynı 60 saniyeyi paylaşır. İstemler ölçülmüştür.

## Aynı türden ikinci mobilya
- `TWIN_ANCHORS_ENABLED=false` varsayılandır. `/status` içindeki `twin_anchors_enabled` bu ayarı verir.
- Açıkken ve `VLM_PROVIDER=openai_compat` iken aynı türden iki mobilyası olan odanın taramasında mobilyaların saklanan
  kareleri ve taranan kareler küçültülmüş olarak ana bulut hizmetine gider. `VLM_PROVIDER=ollama` iken dışarı çıkmaz.

## Bulutsuz çalışma ve kendiliğinden geçiş
- **Kendiliğinden geçiş:** `VLM_LOCAL_FALLBACK_ENABLED=false` varsayılandır ve yalnızca `VLM_PROVIDER=openai_compat` iken etkilidir.
  `pipeline._vision_provider` her taramanın başında, GPU kilidinden önce `cloud_ai.vision_available` ile ana hizmete sabit bir
  metin gönderir. Kullanıcı verisi gitmez. İlk hata 4 sn sonra bir kez daha denenir. Bağlantı hatası, 401, 402, 403, 5xx ve
  bozuk yanıt aynı sayılır. İkisi de başarısızsa `Settings.vlm_provider` iş bitene kadar `ollama` olur: ayrı eşya modeli, raf
  listesi ve bütün görsel sorular aynı anda yerele döner. Gözlem `local_fallback=true` ile işaretlenir.
  Tarama ortasında geçiş yapma, yarısı bulutta yarısı yerelde kalan sonuç karşılaştırılamaz. Kurulum (not, konuşma, denetim) kapsam dışıdır.
- **Model seçimi:** Yerel soruları `VLM_MODEL` (4B) yanıtlar. `VLM_LARGE_MODEL=qwen3-vl:8b-instruct` doluysa yükleme ve kurulum onayı
  ekranında "Güçlü yerel model (8B)" tuşu çıkar. Açıksa gözlem `large_local_model=true` ile kaydedilir ve o taramada bulut çalışsa da
  bütün görsel soruları büyük model yanıtlar: `_vision_provider` deneme isteği bile göndermez, `local_fallback` `false` kalır.
  Raf listesi bulut istediği için bu taramada çıkmaz. Yeniden denemede seçim korunur. Kurulumun notu, konuşması ve denetimi
  tuştan etkilenmez. Tarama içinde model değiştirme: iki model birlikte sığmaz.
- **Ölçüm:** 208 eşya sorusunda (104'ü odada var,
  RTX 4060'a sığan ayarla) 8B 80, bulut 87, 4B 58 eşya buldu, üçü de olmayan eşya uydurmadı. "Nerede duruyor" (305 soru) 4B 230,
  8B 228 ve kitap (118) 75, 74. `qwen3-vl:30b-a3b` 48'de kaldı: bulduklarının çoğunu onay adımında kendisi reddediyor.
- **Bağlam:** `LOCAL_CONTEXT = 8192`. Arama veya ikiz ayrımı açıkken bütün yerel istekler aynı `num_ctx` ile gider, yoksa Ollama
  modeli her değişimde yeniden yükler. Ollama her görseli en az yaklaşık 1000 token sayar. Bu yüzden en çok üç referans
  gönderilir (`LOCAL_REFERENCES`). Parçalar ayrı mesajlardır, sıraları korunur.
- **Arama:** Tek istek çalışır. Önce son yeri bu oda olan eşyalar, her eşya en net karede, sonra bulunamayanlar sıradaki karede
  aranır. Arama `VLM_BUDGET_SECONDS` süresinin %70'ini kullanır (`LOCAL_SEARCH_SHARE`). %50 iken `odam` videosunda parfüme
  sıra gelmedi. 8B bulamadığında JSON yerine düz `false` yazabiliyor, bu yerelde geçerli bir rettir. Bozuk yanıt yinelenmez.
- **İkiz mobilya:** Bütün kareleri birlikte soran istem 8192 bağlama sığmaz. Her kutu `SINGLE` istemiyle iki kez, referansların
  sırası değiştirilerek sorulur, iki cevap aynı mobilyayı göstermezse atanmaz. Bütün türler `LOCAL_SECONDS = 200` süresini paylaşır.
  Aynı 45 yatak kutusunda, çelişen kutular atıldıktan sonra:

| Referans karesi | Kutu | 8B: karar, doğru | 4B: karar, doğru |
| --- | --- | --- | --- |
| Yatağın çoğunu gösteriyor (üç düzen) | 69 | 61, **61** | 56, 52 |
| Yatak uzakta veya yalnızca kenarı görünüyor | 21 | 15, 8 | 14, 10 |

  Dört karelik toplu soru eklemek iyi referansta bir şey katmadı, kötü referansta da 18 kararın 12'sinde kaldı. Kötü referans
  bulutta da zayıftır (16'da 11). İki oda videosunun canlı kayıttaki gerçek referanslarıyla gerçek mobilyalara verilen 22 kararın 21'i doğruydu,
  yanlış tespit edilmiş iki kutuya da ad verildi. Hiçbiri eşya yerini bozmadı.
- **Uçtan uca (26.12.2026):** Canlı kaydın kopyasında, RTX 4060 dizüstü, 13 referanslı eşya, üç ikiz çift. Süre videonun
  tamamı içindir. İki videoda da yerel ve hibrit aynı eşyaya aynı yeri yazdı. Hibritin 11. eşyası adı yanlış kaydedilmiş "Kravatım"dır.

| Video | Düzen | Yeri yazılan eşya | Süre | Tepe ekran kartı belleği (Windows'un ~0,9 GB'ı dahil) |
| --- | --- | --- | --- | --- |
| `odam2` | Bulut kapalı, arama ve ikiz ayrımı kapalı (eski hal) | 1 | 71 sn | 5,0 GB |
| `odam2` | Bulut kapalı, 4B | 10 | 200 sn | 5,9 GB |
| `odam2` | **Bulut kapalı, 8B** | **10** | 264 sn | 7,5 GB |
| `odam2` | Hibrit | 11 | 78 sn | 1,8 GB |
| `odam` | Bulut kapalı, arama ve ikiz ayrımı kapalı (eski hal) | 1 | 59 sn | 5,0 GB |
| `odam` | Bulut kapalı, 4B | 8 | 255 sn | 6,1 GB |
| `odam` | **Bulut kapalı, 8B** | **9** | 361 sn | 7,4 GB |
| `odam` | Hibrit | 9 | 79 sn | 1,8 GB |

- Kazancın büyük kısmı özelliği yerel modele açmaktan gelir, 8B'nin bu iki videoda 4B'ye üstünlüğü tek eşyadır (`odam` içindeki
  parfüm, 4B süresi yettiği halde göremedi). Farkı 208 soruluk sınav gösterir: yalnızca 8B'nin bulduğu 25, yalnızca 4B'nin bulduğu 3 eşya.
- Süre soru sayısından gelir: soru başına 2-5 sn, tarama başına 53-74 soru. Süre dolarsa sorulamayan eşya boş kalır.
- **Kap ayarı:** `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_FLASH_ATTENTION=1` ve `OLLAMA_KV_CACHE_TYPE=q8_0` 8B'nin işlemciye taşan
  payını %22'den %14'e, eşya sorusunu 9,3 sn'den 6,6 sn'ye indirdi, 36 cevabın 36'sı aynı kaldı. 4B'de 60 yer sorusunun 59'u, 6 eşya
  sorusunun 6'sı ve 8 sırt okumasının 6'sı, metin modelinde 6 yanıtın 5'i harfi harfine aynı, hızlar da eşit çıktı. 8B yer sorusunu 1,8 sn'de,
  4B 1,0 sn'de yanıtlar. `ollama_cuda` birimi CUDA derlemesini saklar: birim yokken yeni kabın ilk sorusu 2-3 dakika sürer.

## Maliyet ölçümü (25.12.2026, akşam)
Konuşmalı 108 MB'lık bir oda videosu, 10 bilinen eşya, sakin saat tarifesi, 1 $ = 51,51 TL. Öneri + referans + tarama toplamı.

| Düzen | Ücret | Süre | Doğru eşya |
| --- | --- | --- | --- |
| Tamamen yerel (konuşma ve kurulum denetimi yok) | 0 | 97 sn, görsel model soğuksa 180 | 7/10 |
| Hibrit (canlıdaki ayarlar) | 52 kuruş, 100 bin token | 129 sn | 9/10 |
| Yerel modeller + DeepSeek (`ITEM_VLM_MODEL=` boş) | 67 kuruş, 86 bin token | 133 sn | 8/10 |
| Yalnızca DeepSeek (yerel model ve Qwen yok) | 71 kuruş ölçüldü, konuşma ve sesle ~113 | 45 sn, konuşma hariç | 10/10 |

- **Aynı videoyla ücret ölçerken önbelleği kır.** DeepSeek daha önce gördüğü görüntüyü 50 kat ucuza sayıyor: aynı hibrit
  deneme önbellekle 35, her çalışmada görüntünün köşesine farklı bir iz konunca 52 kuruş tuttu. Önceki 31 kuruş da
  önbellekliydi. İlk kez yüklenen videoda indirim yoktur.
- Yoğun saatte (hafta içi TR 04-07 ve 09-13) DeepSeek iki katı ücret alır, hibrit yaklaşık 98 kuruş olur.
- Son satırda konuşma payı üçüncü düzenin ölçümünden, sesin yazıya dökülmesi tarifeden hesaplandı. Ses gönderilmedi.
- Tek videodur ve referansların çoğu aynı videodan kesildi. Doğruluk sütunu genellemeyi ölçmez. Bulut modelleri her
  çalışmada aynı cevabı vermediği için sonuç denemeden denemeye bir eşya oynayabilir.
- Bağlantı bir ölçümün ortasında kopunca iş çökmedi: sorulamayan mobilya ve eşya boş bırakıldı, yanlış konum yazılmadı.
