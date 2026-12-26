# Görüntü, video ve ses işleme

Bu belge `AGENTS.md` ve `CLAUDE.md` içindeki kısa kuralların ayrıntısıdır. Kod değişince burayı da güncelle.

## Konum geometrisi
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

## Tespit ve eşleştirme
- Tespit istemleri virgülle eşanlamlı alabilir (`textmatch.prompt_list`): "bottle, plastic bottle". Kelime seçimi
  çok önemli: "water bottle" 3/6, "bottle" 6/6; "notebook" laptop ile karışıyor, "open notebook" daha iyi.
- `backend/app/worker/`: GPU işleri (`vision.py` modeller, `pipeline.py` akış, `matching.py` eşleştirme).
  DINOv2 ve Depth Anything için `vision._load_pretrained` her bileşeni önce `local_files_only=True` ile açar.
  `OSError` gelirse bilgi satırı yazıp o bileşeni indirir. Hata metnine bakma: eksik önbellekte her bileşenin
  metni farklıdır. Bellek ve izin hatalarını yeniden deneme. Derinlikte `AutoImageProcessor` ve `AutoModelForDepthEstimation` nesnelerini doğrudan
  `pipeline` işlevine ver. RQ her işte yeni süreç açar, disk önbelleği işler arasında kalır.
  `process_observation` konumları ve `done` durumunu tek commit ile kaydeder. Kesintide kısmi konum kalmaz.
  Tek worker aynı gözlemin ikinci işinde `done` görürse dosyayı açmadan ve GPU kilidi almadan döner.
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
  `embed_references` GPU kilidini, `setup_barrier`'ı ve Ollama boşaltmasını bir kez yapar. Aynı istem listesine
  sahip referansları arka arkaya gelecek biçimde en çok 16'lık gruplarla işler: gruptaki tespitler (`reference_target`)
  → `unload_detector()` → her kesit için ayrı `embed([target])` (sonraki grup varsa `unload_embedder()`). Grupta yalnızca
  kesitleri tut, tam boy görüntüleri hemen bırak. `reference_target` önce `imgsz=640` veya ayar daha düşükse o değeri dener
  ve kutuları güven, alan ve merkeze yakınlığa göre puanlar; tespit yoksa tüm görüntünün kutusunu verir. Her referansın
  gömmesini ve özgün koordinattaki kutusunu `UPDATE ... WHERE id` ile kendi commit'inde yaz; iş sürerken silinen referansı
  sessizce atla. Okunamayan veya hata veren referansı loglayıp kalanlara devam et, hepsi bitince en az biri başarısızsa
  `RuntimeError` yükselt; `JobTimeoutException` hemen yükselir ve o ana kadar yazılanlar kalır. 12 gerçek referansta 95,8 saniye 18,0
  saniyeye indi, gömmeler ve kutular birebir aynı kaldı. `embed_reference` eski kuyruk işleri için tek kimlikle `embed_references` çağırır, eksik referansta uyarıyla model yüklemeden döner.
  `bbox` boşsa bilgi satırı yaz ve o referansı buluta gönderme. Eski referansları `app.referans_kutulari` tek işte kuyruğa alır.
  Aynı eşyada SHA-256 özeti aynı dosya ikinci kez kaydedilmez (`reference_files.py`): uç var olan referansı döndürür, kurulum
  onayı kesiti atlar. Eski kopyaları `app.referans_tekille` siler, gömmesi olan küçük kimlik kalır.
  DINOv2 gömmesinde uzun ince eşyaların uçları kesilmesin diye `vision.pad_square` kırpmaları gri dolguyla kareye tamamlar.
- **Fotoğrafla arama (`PHOTO_SEARCH_ENABLED=true`, tamamen yerel):** Hiçbir karede bulunamayan referanslı eşya
  `_match_frame` sonrasında `pipeline._search_by_photo` ile aranır, bulunmuş eşyaya dokunulmaz.
  `Vision.learn_references` YOLOE'nin görsel istemini her referanstan bir kez çıkarır, `detect_references` bütün eşyaları
  tek geçişte arar (fotoğraf başına 0,06 sn; `refer_image` ile her çağrıda yeniden çıkarmak 0,45 sn sürüyordu).
  Kimliğe `photo_search.patch_distance` karar verir: arka planı maskeyle silinmiş 448 px kesitlerin DINOv2 yamaları iki
  yönde eşlenir, eşik `MATCH_DISTANCE = 0.26`. Aday kutu bilinen eşya veya mobilyayla örtüşüyorsa atlanır.
  **Referansın boyu önemli (`place_reference`):** YOLOE görsel istemden boyu da öğrenir. Kurulumun eşyaya dayalı
  kesitleri olduğu gibi verilince odadaki küçük eşya yerine masanın tamamı aday çıktı ve iki oda videosunun 20 karesinde
  kol saati, küp, fare ve bardak hiç bulunamadı. Eşya gri zeminde karenin %12'sine küçültülür (`REFERENCE_SCALE`), kutu
  kesitin tamamıysa kurulum payı çıkarılır. 0,10-0,15 arası benzer sonuç verdi, iki ölçeği birlikte öğretmek yavaşlattı.
  Görsel istem birleştirilmemiş model ister, bu yüzden dedektör baştan yüklenir ve sonra yine boşaltılır.
  Tarama başına en çok 16 eşya aranır, önce bu odada görülenler. Hata taramayı düşürmez. Bulut araması yalnızca bundan
  sonra hâlâ eksik olan eşyalara gider.

  | | Bugünkü eşleştirme | Fotoğrafla aramayla |
  | --- | --- | --- |
  | Ayar: `data/benim_esyam`, 21 doğru, 210 benzer tuzak | 14 doğru, 1 yanlış | **17 doğru, 1 yanlış** |
  | Görülmemiş: 28 eşya, aynı odanın başka açısı, 104 çift | 46 doğru, 1 yanlış kutu | **80 doğru, 4 yanlış kutu** |
  | Görülmemiş: başka odalar, 678 çift | 0 yanlış | 0 yanlış |

  Eşik 0,28 ayar setinde seçildi, görülmemiş sette başka odalarda 3 yanlış verdi (birbirine benzeyen siyah hoparlörler),
  bunun üzerine 0,26'ya çekildi. Yani son iki satır 0,26 için tam bağımsız değildir. 4 yanlış kutunun 3'ü aynı eşyadır
  (geliştirme kartı). Küçültmeden önce görülmemiş sette 82 doğru vardı, fark ölçüm oynaklığı sayılır.
  Gerçek oda videolarında kazanç daha küçük: `odam2` içinde kol saati buluta sorulmadan bulundu, `odam` içinde yeni eşya
  bulunmadı. Tarama 2-12 sn uzadı, bulunan eşyalar ve yerleri değişmedi.
  **Denenip elenenler:** kelimeyle bulunan kutuları da yamayla karşılaştırmak (0,26'da ek kazanç yok), yalnızca maskeli
  tek gömme (13 yerine 11), 448 px tek gömme (14), maskesiz 224 px yama (14). YOLOE 26m ve 26l tespiti artırmıyor.
  `dinov2-base`: ayar setinde 17 yerine 20 doğru, görülmemiş 104 çiftte 80 yerine 74 doğru ve yabancı odalarda 2 yanlış.
  DINOv3 küçük: ayar setinde berabere (19/21), yabancı odada 0 yanlış şartıyla görülmemiş 104 çiftte 80 yerine 77 doğru.
- TV ünitesi kendi adıyla neredeyse bulunmaz. `vision.find_tv_stand` görüntüyü 1280 px'e küçültüp `imgsz=640` ile `tv`
  arar ve hemen altındaki geniş mobilyayı ünite sayar (`spatial.furniture_under_tv`). `tv` bilgisayar ekranını da bulur:
  üstünde klavye veya fare, önünde sandalye duran mobilya elenir. Tarama bunu yalnızca odada tek bir TV ünitesi
  kayıtlıysa yapar. Ayarda kullanılmayan 160 karede 5 öneriden 3'ü doğruydu, bu yüzden öneri hazır işaretli gelmez.
  Eşikler 1280 px'te ölçüldü, 2048 px'ten doğrudan geçişte kareler kaçtı. Televizyon kadrajda değilse ünite bulunamaz
  ve üstündeki eşya yandaki mobilyaya yazılabilir.
- Referanssız eşyanın son bilinen yeri başka bir odaysa yeni odaya ancak tespit güveni en az 0,50 ise yazılır
  (`MOVE_ROOM_CONFIDENCE`). Aynı odada veya ilk görülüşte eşik değişmez.

- **Aynı türden iki mobilya:** `pipeline._resolve_twins` tespitten sonra, derinlikten önce `worker/twins.py` içindeki
  `resolve_twins` işlevini çağırır. Aynı istemli tam iki çapa, `twin_anchors_active` ve ikisinde de okunabilen
  `image_path` ile `bbox` gerekir. Yoksa istek yapılmaz ve grup eskisi gibi uyarıyla atlanır. Ana modele bütün kareler
  zaman sırasıyla bir kez, ayrıca her kutu A ve B yer değiştirerek bir kez sorulur. Yalnızca iki cevap aynı mobilyayı
  gösterirse kutu atanır. Aynı karede ayrı duran iki kutu aynı mobilyaya düşerse ikisi de atanmaz.
  İki oda videosunda, 45 yatak kutusuyla ölçüldü: bu kural 131 kararın 114'ünü verdi, 108'i doğruydu. Referans karesi
  yatağı iyi gösterdiğinde 98'de 97, yalnızca kenarını gösterdiğinde 16'da 11. **DINOv2 ile ayırmayı yeniden deneme**
  (%50-65, çevresiyle birlikte de). Tek soru %90, Qwen %79 kaldı.
  Yerel modelde toplu soru yoktur, her kutu referansların sırası değiştirilerek iki kez tek başına sorulur
  (`docs/bulut.md`, "Bulutsuz çalışma"). Sorulardan sonra Ollama boşaltılır, çünkü sıradaki derinlik modeliyle birlikte sığmaz.
- Hangi ikiz olduğu bilinmeyen kutu `_Frame.undecided` içindedir. İçindeki eşyayı öteki mobilyanın "yanında" veya
  "altında" diye yazma (`_drop_near_undecided`).

- **Zemin ve duvar rafı:** YOLOE bu iki yeri bulamıyor. 292 ayar karesinde `floor` 2 kutu verdi, `wall shelf` 101 raflı
  karenin en çok 1'ini buldu. `floating shelf` 1280 px'te 29'unda doğru rafı gösterdi, 640 px'te 9'da kaldı. `shelf`,
  `hanging shelf` ve `picture ledge` rafsız karelerde de kutu verdi. **İstem değiştirerek yeniden deneme.**
  `kinds.SURFACE_KINDS` içindeki "Zemin" ve "Duvar rafı" bu yüzden tespit istemlerine, çapa gruplarına ve destek zincirine
  girmez, `_prepare_catalog` onları ayırır. `_ask_surfaces`, `_ask_vlm` sonrasında ilişkisi hâlâ `on` veya `inside`
  olmayan eşyaları `ask_surface` ile sorar (`docs/bulut.md`). Karede kayıtlı mobilya görünmese de sorar.
  Kabul edilen karar odanın ilgili çapasına `on` olarak yazılır, "yanında" mobilyaları komşu kalır. Çapa ilk kararda
  taramanın kendi commit'iyle oluşur. Odada aynı adlı mobilya varsa o kullanılır. Diğer cevaplarda geometrinin kararına dokunma.
  Videoda eşya en net `VIDEO_VLM_FRAMES` karede sorulur. Boş cevap dışındakilerin hepsi aynı yeri göstermelidir,
  o zaman sorulmayan karelerdeki "yanında" ve "altında" oyları silinir.

## Video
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

## Ses
- `backend/app/worker/speech.py` Türkçe sesi yerel `faster-whisper medium` ile yazıya döker.
  Yalnızca worker `EXTRAS="[vision,speech]"` ile kurulur. CUDA'da model `visroom:gpu_lock` altında çalışır,
  öncesinde Ollama boşaltılır. İş sonunda Whisper bellekten çıkarılır. Otomatik seçimde CUDA
  `int8_float16` için yaklaşık 2 GB VRAM planlanır. CUDA yoksa veya çalışma hatası verirse CPU `int8` kullanılır.
  Baştan CPU seçilirse kilit alınmaz ve Ollama boşaltılmaz.
  Ağırlıklar kalıcı `/root/.cache/whisper` klasöründedir.
- `transcribe_sentences` aynı modeli kelime zamanlarıyla kullanır, noktalama ve 0,8 saniyelik duraklarda cümleyi böler.
  Whisper sessiz videoda “Altyazı M.K.” uyduruyor: bilinen kalıpları ve konuşma olasılığı düşük bölümleri at.
  Ses izi olmayan video boş liste verir.
