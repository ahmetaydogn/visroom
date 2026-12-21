# Visroom Geliştirme Planı (PLAN.md)

**Plan tarihi:** 17.12.2026  
**Yol haritası:**  
1) Fotoğraf, tespit, konum, metinle soru *(çoğu tamam — önce kritik açıkları kapatacağız)*  
2) **Kişisel eşya ("benim eşyam") ve kitap yığını** *(sıradaki ana aşama)*  
3) Ses (faster-whisper)  
4) Video (ffmpeg + ByteTrack)  
5) Kendi modelimizi eğitmek

Her görev, doğrudan kodlayıcı CLI'ya (**Codex CLI `gpt-6.3-astra` / Claude Code CLI**) tek başına verilebilecek kadar küçük ve test edilebilir şekilde tasarlandı.

---

## Onaylanan Kararlar (17.12.2026)

Kullanıcıyla netleştirilen teknik ve bakım kararları:

1. **Kişisel Eşya ("Benim Termosum") → Hibrit (Onaylandı):** Önce mevcut yol (**YOLOE metin istemi + DINOv2 gömme**) gerçek fotoğraflarla ölçülüp geliştirilecek. Kelimeyle bulunamayan eşyalar (mikrofon, kulaklık kutusu) için gerekirse ileride **YOLOE Görsel İstem (Visual Prompting)** eklenecek.
2. **Kitap Sırtı Okuma → Önce ölçüm, sonra yerel Qwen3-VL (Onaylandı):** Önce mevcut kitaplık/raf tespiti gerçek fotoğraflarla ölçülecek. Sırt okuma adımında ek kütüphane kurmadan mevcut **`qwen3-vl:4b-instruct`** ile kapalı liste deneyi yapılacak; hız/doğruluk yetmezse PaddleOCR'a geçilecek.
3. **8 GB VRAM Çakışma Koruması → Hız kaybı olmadan aşamalı boşaltma + akıllı GPU kilidi (Onaylandı):**
   - *Hız etkisi neden neredeyse sıfır?*
     - Tek fotoğrafta her model zaten yalnızca **bir kez** kullanılıyor (`detect` → `depth_map` → `embed`). Bir aşama bitince modeli boşaltmak (~50–100 ms) aynı fotoğrafta yeniden yükleme gerektirmez.
     - Redis GPU kilidi (`visroom:gpu_lock`) boşta <2 ms sürer.
     - Ollama için `OLLAMA_KEEP_ALIVE="2m"` korunur (art arda sorular hızlı kalır). Worker başlamadan önce yalnızca Ollama'nın `/api/ps` ucunu (~2 ms) kontrol eder; **yalnızca bellekte yüklü bir Ollama modeli varsa** `keep_alive: 0` ile boşaltır. Yani normal akışta hız kaybı yoktur, çakışma anında OOM engellenir.
4. **Bakım Kararları:**
   - `gercek-foto-ayari` dalı `main` ile birleştirilecek (Görev 1.0).
   - Veritabanındaki deneme kayıtları şimdilik kalacak (zararı yok; gerçek eşya kullanımına geçerken temizlenecek).
   - Ollama'daki `qwen3:4b` (2.5 GB) ileride tekrar kıyaslamak için şimdilik kalacak (sadece disk tutar, VRAM etkilemez).
5. **Çalışma Sırası:** Önce **Faz 1B (Görev 1.0–1.4)** ile güvenlik, VRAM, mantık ve test eksikleri kapatılacak; ardından **Faz 2**'ye geçilecek.

---

## Faz 1B: Aşama 1 Kapanış ve Güvenlik/Hata Düzeltmeleri *(TAMAMLANDI)*

### ~~Görev 1.0~~ — `gercek-foto-ayari` dalını `main` ile birleştirme *(TAMAMLANDI — `37a5384`)*
- **Durum:** `main` dalı fast-forward birleştirildi; uzak repoya push kullanıcı onayına bırakıldı.

### ~~Görev 1.1~~ — Ağ güvenliği, yerel gizlilik ve web/upload koruması *(TAMAMLANDI — `15d4aac`)*
- **Durum:** Portlar `127.0.0.1`'e bağlandı, `OLLAMA_URL` yerel host doğrulaması, Ultralytics/HF telemetri kapatma, 20 MB + uzantı beyaz listeli upload ve XSS düzeltmesi tamamlandı. `docker compose config` geçerli, `57 passed` (+20 güvenlik testi).
- **Hatırlatma:** Yeni port ayarını çalışan konteynerlere uygulamak için `docker compose up -d` çalıştırılmalı.

### ~~Görev 1.2~~ — 8 GB VRAM güvenliği (aşamalı boşaltma + akıllı GPU kilidi) *(TAMAMLANDI — `ec175a0`)*
- **Durum:** `Vision` aşamalı boşaltma + `gc.collect()`, `gpulock.py` (`visroom:gpu_lock` + `/api/ps` kontrollü Ollama boşaltma), `embed_reference` `try/finally`, `llm.py` kilit + JSON koruması ve `vlm.py` kenar kırpma + `strip_thinking` tamamlandı. `89 passed` (+32 test).

### ~~Görev 1.3~~ — Belirsiz tespitlerin (`relation=None`) `last_seen`'i ezmesini düzeltme ve API doğrulamaları *(TAMAMLANDI — `e1f4846`)*
- **Durum:** `relation=None` eleme, `merge_parts_indices` (`surface_mask` düzlemi), `support_chain` önbellekleme, `neighbors(shelves=...)`, `most_frequent` raf katı gruplama, `gpulock` `client.close()`, `obs is None` koruması, `OLLAMA_URL` şema kontrolü, API 400/404/409/422 doğrulamaları ve `lifespan` geçişi tamamlandı. `127 passed, 0 warning` (+38 test).

### ~~Görev 1.4~~ — Belge temizliği ve son kalan saf fonksiyon testleri *(TAMAMLANDI — `14cb362`)*
- **Durum:** `README.md`, `CLAUDE.md` ve `scripts/deneme.py` kodla %100 uyumlu hale getirildi; `upload_photo` dosya temizliği ve `create_stack` Türkçe `normalize` + boş başlık kontrolü eklendi; `contact_score`, `inside_shelf`, `stack_order` ve kitap yığını eşleştirme testleri eklendi.
- **Doğrulama:** **`144 passed, 0 warning`** (`2.91s`). Docker GPU ölçümü: `ornek` **13/13**, `masalar --vlm` **27/32 (%84)**, `test1` **15/17 (%88)**.

---

## Bir Sonraki Oturumda Başlangıç Noktası (Faz 1C → Faz 2)
1. Önce tek komutla konteynerleri yeni `127.0.0.1` portlarıyla başlat: `docker compose up -d`.
2. **Faz 1C — Görev 1.5 (Onaylandı — Seçenek A):** Yeni eklenen 100 Pinterest masa fotoğrafını (`data/daginik_masalar`: 50, `data/pc_setup`: 50) veri sızıntısı olmadan böl (`data/test2`: 20 dokunulmamış foto) ve kalan 80 fotoğraf üzerinde keşif taraması (`backend/app/kesfet.py`) çalıştır.
3. Keşif raporundan seçilen en öğretici 15–20 fotoğrafın taslak etiketlerini kullanıcı onayladıktan sonra gerekiyorsa tespit/konum iyileştirmesi yap; ardından **Faz 2 (Görev 2.1–2.3)** ile devam et.

---

## Faz 1C: 100 Fotoğraflık Masa Veri Seti Bölme ve Keşif Taraması *(TAMAMLANDI)*

### ~~Görev 1.5~~ — Redis port kaldırma, `data/test2` ayırma ve keşif tarama aracı (`app.kesfet`) *(TAMAMLANDI — `3b2a729`)*
- **Durum:** `redis` host portu kaldırıldı, 5 Docker konteyneri sağlıklı çalışıyor (`127.0.0.1` portları aktif). `data/test2` (20 dokunulmamış foto, sıfır çakışma) ayrıldı; `app.kesfet` ile 80 foto tarandı. **`164 passed, 0 warning`**.

### ~~Görev 1.6~~ — Yüksek çözünürlüklü (24–48 MP) fotoğraf ön küçültme + `kesfet.py` görsel düzeltmesi *(TAMAMLANDI — `fcdef2d`)*
- **Durum:** `max_image_side=2048`, `resize_for_inference`, `scale_box`, `verdict_kind` (`O10`), gerçek eşleşen VLM istemi (`D5`). **`182 passed, 0 warning`**. Sıfır doğruluk kaybı + 48 MP'de ~5–6× hızlanma.

### ~~Görev 1.7~~ — 20 Fotoğrafın Taslak Etiket Onayı ve Taban Ölçümü *(TAMAMLANDI)*
- **Durum:** Onaylı `data/daginik_masalar/beklenen.json` (10 foto) ve `data/pc_setup/beklenen.json` (10 foto, boom-mic `"on"` kuralı) oluşturuldu. Taban doğrulukları: `daginik_masalar --vlm` **24/30 (%80)**, `pc_setup --vlm` **13/21 (%62)**.

### ~~Görev 1.8~~ — YOLOE metin önbelleği + Çeldirici istem deneyi (`monitor`, `desk lamp`) *(TAMAMLANDI — `c70c280`)*
- **Durum:** `get_text_pe` önbelleğiyle toplu ölçüm **~%30 hızlandı** (`daginik`: 129→91 sn, `pc_setup`: 95→69 sn). 5 setin hiçbirinde gerileme yok (`ornek` 13/13, `masalar` 27/32, `daginik` 24/30, `pc_setup` 13/21, `test1` 15/17). **`188 passed, 0 warning`**.
- **Öğrenilen ders:** Çeldirici istemler yanlış pozitifleri yalnızca 1'er adet düşürdü (40→39, 28→27); düşük güvenli (`0.20–0.35`) yanlış pozitiflerin asıl çözümü **Faz 2 (DINOv2 referans eşleştirme)**.

---

## Bir Sonraki Adım: Faz 2 Başlangıcı
1. **Şimdi hemen (fotoğraf beklemeden) yapılabilir:** **Görev 2.1** (çoklu referans fotoğraf API + Web) ve **Görev 2.2** (çakışan eşanlamlı istemlerde adil DINOv2 eşleştirmesi + `Y3` kapanışı).
2. **Ardından gerçek donanımda DINOv2 ölçümü (Görev 2.3):** Kullanıcının kendi odasındaki 1–2 eşyasının (ör. kulaklık, fare, cüzdan veya termos) sadece 1–2 yakın referans fotoğrafı (+ isteğe bağlı 3–5 yeni konum fotosu). **Negatif havuz zaten hazır:** Elimizdeki 80 Pinterest fotoğrafı (40 dağınık + 40 pc_setup) "başkasının benzer eşyasını benimki sanmama" testi için doğrudan kullanılacak!
3. **Ardından kitaplık & kitap yığını (Görev 2.5–2.6):** 4–5 gerçek kitaplık fotoğrafıyla raf katı + Qwen3-VL kapalı liste sırt okuma ölçümü.

---

## Faz 2: Kişisel Eşya ("Benim Eşyam") ve Kitap Yığını
*(Sıradaki ana aşama — her görev gerçek fotoğrafla ölçülerek ilerler)*

### ~~Görev 2.1~~ — Çoklu referans fotoğraf desteği (API + Web) *(TAMAMLANDI — `6a33ee7`)*
- **Durum:** `ItemReferenceOut`, `GET/POST/DELETE /items/{item_id}/references` (rollback + dosya temizliği + commit sonrası enqueue), `web/index.html` XSS-güvenli çoklu referans yönetimi ve +9 yeni API testi tamamlandı.

### ~~Görev 2.2~~ — Çakışan eşanlamlı istemlerde adil DINOv2 eşleştirmesi *(TAMAMLANDI — `4ce571c`)*
- **Durum:** `cosine_distance` sıfır vektör koruması, deterministik `assign_greedy`, `compatible_item_costs`, tek ortak DINOv2 havuzu + `detail["match_distance"]`, çakışan referanssız eşyada güvenli atlama, `D7` normalleştirme ve +21 yeni test tamamlandı (**`218 passed, 0 warning`**). `Y3` kapatıldı.

### ~~Görev 2.3a~~ — `.heic` / `.heif` desteği ve EXIF yön düzeltmesi *(TAMAMLANDI — `742eeb7`)*
- **Durum:** `pillow-heif>=0.18`, `.heic`/`.heif` upload beyaz listesi, merkezi `open_image()` (`register_heif_opener` + `ImageOps.exif_transpose` + `RGB`), +12 yeni test tamamlandı. `ornek` (13/13) ve `test1` (15/17) gerileme yok.
- **Operasyonel not (`O13`):** Çalışan `visroom-worker-1` içine `pillow-heif` hızlıca kuruldu; `Dockerfile` katman iyileştirmesiyle (`Görev 2.3c`) imaj yeniden derlendiğinde `torch` tekrar indirilmeyecek.

### ~~Görev 2.3b~~ — Kişisel eşya değerlendirme aracı (`degerlendir_esya.py`) ve ilk Stanley DINOv2 ölçümü *(TAMAMLANDI — `7453446`)*
- **Durum:** `backend/app/degerlendir_esya.py` + 25 yeni test (`255 passed, 0 warning`).
- **İlk canlı ölçüm sonucu (Siyah Stanley Termos, ham 48 MP `.heic`):**
  - 6/6 pozitif (`0.127–0.325`, gözle doğrulandı) vs 131 negatif (`0.649–1.051`: 28 sahne içi şişe + 14 gümüş/mavi/beyaz termos + 89 Pinterest şişesi) → **F1 = 1.00, 0 yanlış pozitif!**
  - Mevcut `MATCH_THRESHOLD=0.35` şimdilik korunuyor; Seçenek C (farklı zemin/ışık + 12 masalık çoklu-açı ZIP) ölçümünden sonra `0.40–0.45` bandına kesinleştirilecek.

### ~~Görev 2.3c~~ — Dockerfile katman iyileştirmesi (`O13`), web `.heic` seçici (`D11`), canlı `/ask` teyidi ve 12-masa bölmesi *(TAMAMLANDI — `fc40142`)*
- **Durum:**
  - `backend/Dockerfile` ağır GPU katmanı ayrıldı (`O13`), `web/index.html` `#itemImage`/`#photo` `.heic,.heif` eklendi (`D11`), `CLAUDE.md` güncellendi. **`255 passed, 0 warning`**.
  - Canlı uçtan uca `.heic` → DINOv2 (`match_distance: 0.1909`) → `/ask` ("Termosun en son çalışma masasının üstünde görüldü.") + `gpulock` otomatik Ollama boşaltma doğrulandı.
  - 12 masalık ZIP masa bazında bölündü (`data/test_coklu_aci`: 3 masa / 9 dokunulmamış foto; `data/calisma_masalari_coklu/gelistirme`: 9 masa / 38 foto, keşif taraması **36/38 = %95** masa tespiti).

### ~~Görev 2.3e (Seçenek B)~~ — `Y8` duvar taşması geometri iyileştirmesi ve belge senkronizasyonu *(TAMAMLANDI — `f7c35c0`, Codex `gpt-6.3-astra high`)*
- **Durum:**
  - `backend/app/spatial.py`: Çok bantlı (`%0–35`, `%30–70`, `%50–90`, `%60–100`) yatay yüzey düzlemi seçimi, doğrulanmış üst duvar piksellerini alt bantlardan çıkarma, duvar kanıtı yoksa maskeyi koruyan güvenli fallback (`plane=None`), `select_anchor_parts` ile geçerli yatay ana çapa seçimi ve `_coplanar` yataylık denetimi (`worker`, `degerlendir`, `kesfet` ortak).
  - `backend/tests/test_y8_surface.py`: +29 sentetik test (**`284 passed, 0 uyarı`**).
  - `CLAUDE.md` ve `AGENTS.md` eşitlendi; 4. dokunulmamış set `data/test_odalar` (50 oda fotosu, `seed=42`) belgelendi.
  - **GPU Doğrulaması:** `ornek` **13/13 (%100)**, `masalar --vlm` **27/32 (%84)**, `daginik_masalar --vlm` **24/30 → 26/30 (%87, 91→42 sn, 2,2× hız)**, `pc_setup --vlm` **13/21 (%62, 69→33 sn, 2,1× hız)**, dokunulmamış `test1` **15/17 (%88, sıfır regresyon)**.

### ~~Görev 2.5a~~ — Çok-çapalı geniş oda keşif aracı (`app.kesfet --oda`) ve `data/odalar` (200 foto) ayıklaması *(TAMAMLANDI — `431d97d`)*
- **Durum:** `app.kesfet --oda` + 12 yeni test (`296 passed, -W error`). 200 geliştirme oda fotoğrafı **3 dk 25 sn**'de tarandı (200/200 çapa, 195 çok-çapalı, 117 kitaplıklı, 21 rafta kitap). En yüksek puanlı çok-çapalı odalar (`oda-242`, `oda-201`, `oda-147`, `oda-122`) ve gerçek kitaplıklı odalar (`oda-128`, `oda-239`, `oda-147`, `oda-122`) gözle doğrulandı; yapay AI "cozy" odalar ayrıldı.

### ~~Görev 2.3d (Kısım 1 — Seçenek A)~~ — Çoklu-Açı, Farklı Işık ve Farklı Mekân DINOv2 Genelleme Testi *(TAMAMLANDI — kod değişikliği gerekmedi)*
- **Durum:** 7 yeni deney × ~315 gerçek negatif foto (`negatif_zor` + `daginik_masalar` + `pc_setup` + 200 `data/odalar`) GPU'da ölçülüp `esya_gorsel/` gözle doğrulandı.
- **Kesin karar:** **`MATCH_THRESHOLD = 0.35` korunuyor.** (`0.40–0.45` çanta `0.371`, fare `0.386`, vantilatör `0.427` ile FP üretiyor; `0.35` farklı odalarda `0.179–0.346` TP yakalayıp ikiz model dışında 0 FP veriyor.)
- **Opsiyonel ek doğrulama:** Kullanıcı ileride kendi siyah Stanley termosunun farklı oda/ışık fotoğraflarını getirdiğinde tek komutla (`app.degerlendir_esya`) teyit edilebilir.

### Görev 2.4 — (Karar 1'e bağlı) YOLOE Görsel İstem (Visual Prompt) deneyi
- **Amaç:** Metinle hiç bulunamayan eşyalar (mikrofon `0/6`, kulaklık kutusu) için YOLOE'nin görsel istem özelliğini izole bir değerlendirme betiğinde test edip DINOv2 yaklaşımıyla karşılaştırmak.
- **Dokunulacak dosyalar:**
  - Sadece deney/ölçüm betiği (`backend/app/degerlendir_esya.py` içine `--visual-prompt` seçeneği); üretim `pipeline.py`'ye ancak ölçüm kanıtladıktan sonra alınır.
- **"Bitti" ölçütü:**
  - Mikrofon/kulaklık kutusu gibi eşyalarda tespit oranı ve yanlış pozitif oranı sayısal olarak raporlanmış, VRAM maliyeti ölçülmüş olur.

### ~~Görev 2.5 + 2.6~~ — Kitaplık raf şeridi bölme, `app.degerlendir_kitaplik` ve yerel Qwen3-VL kapalı-liste kitap sırtı okuma *(TAMAMLANDI — `788e5f1`, Codex `gpt-6.3-astra high`)*
- **Durum:**
  - `textmatch.match_spine_titles`, `spatial.shelf_band_boxes` & `merge_book_regions`, `vlm.read_book_spines`, `pipeline.py` (`vision().unload()` sonrası 8 GB VRAM güvenli sırt okuma) ve `app.degerlendir_kitaplik` tamamlandı (`327 passed`).

### ~~Görev 2.7~~ — Organik ev kitaplığı + Instagram 41-foto bölme, kitaplık parça birleştirme (`shelf=True`) ve katalogsuz açık sırt OCR *(TAMAMLANDI — `7e203df`, Codex `gpt-6.3-astra high`)*
- **Durum:** `data/test_kitaplik` (5. dokunulmamış set) gönderi ID bazında ayrıldı; `shelf=True` ortanca derinlik birleştirmesi (`<= %25`), katalogsuz açık OCR (`num_predict=512, repeat_penalty=1.2`), Türkçe aksan katlama + kayan pencere (tek kelimede `>= 0.90`) ve genişletilmiş kitaplık istemleri tamamlandı (`345 passed`).

### ~~Görev 2.8~~ — Faz 2 Cilası: Dikey kitap sırtı otomatik 90° döndürme, yakın çekim `imgsz=640` yedeği ve `data/test_kitaplik` final genelleme ölçümü *(TAMAMLANDI — `3b75b6a`, Codex `gpt-6.3-astra high`)*
- **Durum:**
  - `worker/vlm.py`: `needs_vertical_rotation` (`gx/gy >= 1.15`) ile yalnızca dikey raf şeritlerinde 90° CCW döndürme (`0` ek VLM çağrısı; Instagram dev A/B'de `TP 6 → 22`, 4 negatif odada `0` FP).
  - `spatial.py`, `worker/vision.py`, `worker/pipeline.py`, `degerlendir_kitaplik.py`: `select_shelf_with_fallback` (`unload_detector` öncesinde `imgsz=640` yedeği, alan ve yükseklik `>%15` büyüme şartı).
  - **Doğrulama:** **`359 passed, -W error`** (`11,52 sn`). GPU: `kitaplik_ev` **`TP 12 / FP 2, kesinlik 0.857, F1 0.453, 0 halüsinasyon, raf doğruluğu %85,7`** (`ev_yakin` `TP 1 → 7`); `kitaplik_deneme` **`kesinlik 1.000, 0 halüsinasyon`**; `ornek` **13/13**; dokunulmamış `test1` **15/17**.
  - **Dokunulmamış `data/test_kitaplik` (20 foto, 3 gönderi, 60 şerit) final genelleme karnesi:** Tespit **`20/20 (%100)`**, ort. kapsama **`0,30 → 0,76` (2,5×)**, 17 birleştirme, 3 `640` yedeği, 32/60 otomatik 90° döndürme, 53/60 şeritte 1020 ham başlık okundu.

*(Faz 2 tamamen kapatıldı! Sıradaki ana aşama: **Aşama 3 — Ses (`faster-whisper`)**.)*

---

## Faz 3: Ses (`faster-whisper`) *(TAMAMLANDI — `cf10b18`, Codex `gpt-6.3-astra xhigh`)*
- ~~**Görev 3.1 — Yerel ses yazıya dökme modülü (`backend/app/worker/speech.py`):**~~ `faster-whisper medium` (CUDA `int8_float16`, CPU `int8` yedek, `visroom:gpu_lock`, Ollama boşaltma, iş sonu VRAM temizliği, `ffmpeg` 16 kHz çözme, `local_files_only=True` çevrimdışı önbellek, `initial_prompt`, `nvidia-cublas-cu12`, `HF_HUB_DISABLE_XET=1`).
- ~~**Görev 3.2 — `POST /voice/ask`, `POST /voice/note` ve Web mikrofon (`web/index.html`):**~~ Türkçe sıra sayı kelimeleri (`parse_shelf_level`), geçici dosya silme, belirsiz konum/eşya/çapada `422` koruması, XSS-güvenli `MediaRecorder` + dosya yükleme arayüzü.
- **Doğrulama:** **`433 passed, -W error`** (`19,04 sn`), `docker compose config --quiet` geçerli, canlı RTX 4060 CUDA uçtan uca `POST /voice/note` (`Nutuk → kitaplık, alttan 2. raf`, 8,78 sn) + `POST /voice/ask` (`Termosun çalışma masasının üstünde.`) doğrulandı.

*(Faz 3 tamamlandı!)*

---

## Faz 4: Video (`Seçenek A+`) *(TAMAMLANDI — `41ae537`, Codex `gpt-6.3-astra xhigh`)*
- ~~**Görev 4.1 — Akıllı anahtar kare seçimi ve çoklu-kare konsensüsü (`backend/app/worker/video.py`):**~~ 2 fps `ffmpeg` (ilk 60 aday), Laplacian netlik + 32×32 L1 benzerlik filtresi (`max_frames=10`), geçici kare temizliği, `consolidate_video_sightings` (çoğunluk oylaması, eşit oyla çelişki reddi, `video_frames`/`video_total_frames`).
- ~~**Görev 4.2 — Toplu 8 GB VRAM video hattı (`pipeline.py`), `POST /observations/video` (`main.py`) ve Web video yükleme (`web/index.html`):**~~ Tek `unload_ollama_if_loaded` → tüm karelerde YOLOE → `unload_detector` → tüm karelerde Depth → `unload_depth` → tüm karelerde DINOv2 → `v.unload()` → gerekiyorsa VLM (en fazla 3 kitap karesi) → konsensüs.
- **Doğrulama:** **`473 passed, -W error`** (`7,32 sn`). Canlı RTX 4060 10 sn bulanıklı+tekrarlı MP4 testinde `4/20` en net benzersiz kare seçildi, 4 oda eşyası tekil konsensüsle doğru konumlandı (`ornek` 13/13, dokunulmamış `test1` 15/17 sıfır regresyon).

---

## Sıradaki Küçük Düzeltme (`O15`) & Faz 5: Kendi Modelimizi Eğitmek
- ~~**Küçük Bakım (`O14` + `D16`) *(TAMAMLANDI — `381bc07`)*:**~~ Referanssız kitapların rastgele `book` kutularını sahiplenmesi engellendi (`pipeline.py`), web `uploadVideo()` 450 deneme (~15 dk) ile sınırlandı (`web/index.html`), +7 regresyon testi (**`480 passed, -W error`**).
- ~~**Gerçek 4K oda videosu canlı doğrulaması *(TAMAMLANDI)*:**~~ `data/videolar/20261220_002350.mp4` (`52,18 MB`, `15,36 sn`, 4K HEVC) RTX 4060'ta `78,93 sn`'de uçtan uca doğrulandı (`31 → 8` kare, 5/5 durak noktası, `cüzdan 4/8`, iki farklı `laptop` eşit oy elemesi, `0` yanlış kitap).
- ~~**Görev 4.3 (`O15` — DINOv2 kare-dolgu ön-işlemesi `vision.pad_square`) *(TAMAMLANDI — `bc4762e`, Codex `gpt-6.3-astra xhigh`)*:**~~
  - 8 geliştirme eşya seti (`1454` gerçek negatif kutu) A/B kıyaslamasında nötr gri `ImageOps.pad` + standart işlemci açık ara kazandı (`F1 0,718 → 0,800`, `TP 14/23 → 18/23`; `RESIZE224` `0,684` elendi).
  - `vision.py` (`pad_square`), +7 GPU'suz test (**`487 passed, -W error`**), `CLAUDE.md`/`AGENTS.md` senkron. Canlı DB referansları yeniden gömüldü, `yatak odası`na `komodin` (`nightstand, dresser, cabinet`) çapası eklendi; 4K oda videosu tekrar testinde (`obs_id=37`, `41,24 sn`) siyah Stanley termos **`match_distance=0,2849`** ile canlı yakalanıp `POST /ask`'ta doğru yanıtlandı.
- ~~**Görev 4.4 — Seçmeli OpenAI-uyumlu bulut LLM/VLM sağlayıcı desteği (Resmi DeepSeek API `deepseek-flash` / OpenRouter) *(TAMAMLANDI — `3282cbe` + `7796df6`, Codex `gpt-6.3-astra xhigh`)*:**~~
  - `config.py` (varsayılan %100 yerel `ollama`, `OLLAMA_URL` yerel kilidi korundu, dış host HTTPS zorunlu, `cloud_api_key` `repr=False` + `hide_input_in_errors=True`, `CLOUD_REASONING_EFFORT=none`), yeni `cloud_ai.py` (boş içerik koruması), `llm.py` (kilitsiz bulut yolu), `worker/vlm.py` (`image_url`, anahtarsız hata logu), `conftest.py` (`.env` test yalıtımı), `.env.example`, `README.md`, `CLAUDE.md`, `AGENTS.md`, +72 yeni test (**`559 passed, -W error`**). `data/masalar/masa2` temizlendi.
  - **Canlı A/B doğrulaması (`https://api.deepseek.com/v1`, `deepseek-flash`):** Canlı `/ask` `0,59–1,37 sn` (0 GB VRAM); `data/kitaplik_ev` **Yerel 4B `F1 0,453` (kesinlik `0,857`, `ev_yakin 7/13`) → DeepSeek `F1 0,519` (kesinlik `0,933`, `ev_yakin 10/13` %100 raf, `0` halüsinasyon)**; `data/masalar --vlm` (8 masa) ikisi de `25/30 (%83)` (VLM `8/8`), DeepSeek **2× daha hızlı (`1,5` vs `3,0 sn`)**.
- ~~**Görev 4.5 — Seçmeli VLM Eksik-Eşya Taraması (`VLM_MISSING_ITEMS_ENABLED`, varsayılan `False`) *(TAMAMLANDI — `06d65f0`, Codex `gpt-6.3-astra xhigh`)*:**~~
  - `config.py` (`vlm_missing_items_enabled=False`, `video_max_missing_vlm_frames=5`), `vlm.py` (`find_missing_items` tek JSON çağrısı, `402`/`429` çökmeme koruması), `pipeline.py` (referanslı eşyalar, kitaplar ve ortak istemler hariç; `v.unload()` sonrası), `degerlendir.py --vlm-missing`, +42 yeni test (**`601 passed, -W error`**).
  - **28 Fotoğraf A/B + Dokunulmamış `data/test1` Sonucu (`102` beklenen eşya):** Önceki `54/102 (%53)` → **DeepSeek-V4.1-Flash `69/102 (%68, +15 eşya, 0 yanlış on, 6 olası YP)`** (`test1`: `15/17 %88 → 18/20 %90`, kapsama `%60 → %72`, `+3` mikrofon, `0` yanlış `on`) vs Yerel 4B `74/102 (%73, 1 yanlış on, 20 olası YP — 3,3× fazla YP)`.
- ~~**Görev 4.6 (`O18 + O19`) — Referans kırpmada `imgsz=640` + merkez/alan seçimi ve videoda `p90` netlik eşiği *(TAMAMLANDI — `d90ea65`, Codex `gpt-6.3-astra xhigh`)*:**~~
  - `vision.py` (`select_reference_box`), `pipeline.py` (`embed_reference` önce `min(640, detect_imgsz)` + `1280` yedeği), `video.py` (`select_keyframes` `>=5` karede 90. yüzdelik netlik eşiği), +8 yeni test (**`609 passed, -W error`**), `CLAUDE.md`/`AGENTS.md` senkron.
  - **Canlı doğrulama:** 9 canlı DB referansı yenilendi (`22,1 sn`, özellikle cüzdan `ref 3, 4` ve kapalı laptop `ref 8, 9` temizlendi). `20261221_111940.mp4` (`obs 42`, `39,1 sn`, `10` kare) gündüz siyah termos **`0,3666 → 0,3375`** ile canlı yakalandı (`çalışma masası:on`, `0` YP). `111940.mp4`'teki o gündüz termos kırpımı 3. referans (`ref=10`, **0/111 negatifte YP**, en yakın yabancı `0,5152`) olarak eklendikten sonra tamamen ayrı video `20261221_112008.mp4` (`obs 43`, `40,2 sn`, `10` kare) siyah termosu **`match_distance=0,1942`** (`conf=0,806`, `çalışma masası:on`) ve `kulaklık` (`3/10`) ile canlı yakaladı (**3/3 gerçek 4K oda videosunda termos + kulaklık %100, 0 YP**).
- **Faz 5 — Kendi Modelimizi Eğitmek (Fine-Tune — Karar: A + 1, Kademeli):**
  - **Onaylanan strateji (21.12.2026):** Açık kelimeli **`YOLOESegTrainer`** (`freeze=10`, düşük `lr0`, replay sınıfları) + **Hibrit Veri Seti**; kıyaslama amacıyla **`YOLOEPESegTrainer` (linear probing)** uzman modeli de ölçülecek. `earbuds` ve `earbuds case` ayrı değerlendirilecek; RTX 4060 8 GB VRAM sınırı, mevcut `yoloe-26s-seg.pt` ve **5 dokunulmamış test seti (`test1..test_kitaplik`)** kesinlikle korunacak.
  - **Görev 5.1 *(TAMAMLANDI)*:** Taban `yoloe-26s-seg.pt` performansı (`data/egitim_f5/taban_olcum.json`, `sha256=48f24206bc86`), LVIS v1 (`CC BY 4.0`) + Open Images V7 (`CC BY 4.0`) + COCO lisans/maske kapsamı ve RTX 4060 2-epoch duman testi (`YOLOESegTrainer` pik `1,30 GB` VRAM, `is_fused=False`, açık-kelime + maske koruması kanıtlandı; `YOLOEPESegTrainer` pik `1,51 GB` VRAM).
  - **Görev 5.2 *(TAMAMLANDI)*:** Dış maskeli pilot veri seti (`data/egitim_f5/pilot_ds`: LVIS v1 `CC BY 4.0` + COCO 2017 exhaustive `CC BY 4.0`, `1.049` train / `14.091` maske + `218` val / `2.500` maske, `18` sınıf, `0` hata) derlendi ve maskeler görsel doğrulandı. Lisans/maske boşluğu tespit edildi: Open Images V7'de `Headphones/Microphone/Desk/Bookcase` maskesiz; `earbuds case` 3 dış veri setinde de yok; `game controller` LVIS'te yalnız 9 örnek.
  - **Görev 5.3 *(TAMAMLANDI — Kullanıcı kararı bekleniyor)*:** İki pilot eğitim tamamlandı (`yoloe-26s-seg.pt` SHA-256 korundu, 5 dokunulmamış sete dokunulmadı):
    - `pilot_openvocab` (`YOLOESegTrainer`, `freeze=10`, `lr0=1e-4`, `15` epoch, pik `4,27 GB` VRAM, `is_fused=False`): **açık-kelime korundu (`7/11 → 8/11`)**, `microphone 1/4 → 4/4`, `earbuds case 2/6 → 3/6`, `oda1` oyun kolu `0,081 → 0,718`, `book/cup %100`; **ANCAK** 18 sınıflı eğitimde logit/güven şişmesi (`0,98–0,998`) nedeniyle olası YP 2,3× arttı (`74 → 169`), eğitim dışı `tablet (7/8→2/8)` / `pencil case (6/7→4/7)` ve `laptop (10/12→6/12)` geriledi, `ornek`'te küçük sehpa `0,990` ile ana masayı (`0,988`) geçti.
    - `pilot_linearprobe` (`YOLOEPESegTrainer`, `lr0=1e-3`, `20` epoch, pik `4,35 GB` VRAM, `is_fused=True`): `notebook` **`1/12 (%8) → 7/12 (%58, +50p)`** sıçradı; ancak kapalı-sınıf olduğu için açık-kelime `0/11` ve LVIS'te üstten masa olmadığı için masa maskesi çöktü (`7/8 → 1/8`).
  - **Görev 5.4 *(TAMAMLANDI)*:** 130 ham kullanılmamış geliştirme fotoğrafı (32 değerlendirme fotosu + 5 dokunulmamış test seti hariç; 10 `_kesif` kalıntısı ve poligon köprü çizgileri görsel denetimle temizlendi) **DeepSeek + `YOLOE-26l-seg` + `SAM 2.1` (`RETR_EXTERNAL + approxPolyDP`)** ile maskelenip LVIS v1 + COCO 2017 ile birleştirildi. RTX 4060'ta (`≤ 3,73 GB` VRAM, `yoloe-26s-seg.pt` değişmeden) iki hibrit model eğitilip 32 görülmemiş geliştirme fotoğrafında ölçüldü.
  - ~~**Görev 5.5 — `H2+` Hibrit Zayıf Sınıf Takviyesi Entegrasyonu, Görsel Kutu Denetimi ve 5 Dokunulmamış Test Seti Final Genelleme Ölçümü *(TAMAMLANDI — `48af706`, Codex `gpt-6.3-astra xhigh`)*:**~~
    - `config.py`, `worker/vision.py` (`needed_specialist_prompts`, ardışık VRAM güvenli `supplement_weak_frames`), `worker/pipeline.py` (foto + video), `degerlendir.py` (`--no-specialist`), `tests/test_weak_specialist.py` (+24 test, **`633 passed, -W error`**), `.env.example`, `README.md`, `CLAUDE.md`, `AGENTS.md` tamamlandı.
    - **Görsel Kutu Denetimi Kararı:** `visroom-weak-ov-seg.pt` (`H1` mic/earbuds case) kutu incelemesinde yanlış yerelleştirme (masa ayağı/telefon → mikrofon, kapak → kulaklık kutusu) gösterdiği için `.env`'de **kapalı** bırakıldı (`WEAK_OPENVOCAB_WEIGHTS=`); yalnızca gerçek defterleri pikselli maskeyle doğrulanan **`visroom-notebook-seg.pt` (`NOTEBOOK_SPECIALIST_CONF=0.30`)** etkinleştirildi (`yoloe-26s-seg.pt` korundu).
    - **Resmi Geliştirme (`app.degerlendir`, 0 VLM):** `ornek` **`13/13 (%100)`**, `daginik_masalar` tespit **`30/50 → 37/50 (%74)`** & 3B kapsama **`%38 → %48 (+10p, +1 YP)`**, `masalar` tespit **`30/37 → 32/37 (%86,5)`**.
    - **5 Dokunulmamış Test Seti Final Genelleme (yalnızca rapor, sıfır ayar):** `test1` **`15/17 (%88), +0 YP`** (%0 regresyon); `test2` defterli foto **`1/20 → 7/20 (%35, 7×)`**; `test_coklu_aci` **`0/9 → 6/9 (%67)`**; `test_odalar` **`0/50 → 3/50`**; `test_kitaplik` **`20/20, 67→67`** (%0 etki).

*(Yol haritasındaki 5 ana aşamanın tamamı tamamlandı!)*

---

## Faz 6: Ürünleştirme — Alembic Göçleri, Görsel Kanıt + Referans Önizleme (`D10`), Video Medya Temizliği ve GitHub Vitrini

Sıra bilinçli seçildi: önce **Alembic** kurulur ki hemen ardından gelen `Sighting.evidence_path` sütunu ilk gerçek göçle veri kaybetmeden eklensin; sonra görsel kanıt kareleri oluştuğu için ham 50–100 MB videolar güvenle temizlenebilsin; en son gizlilik onaylı ÖNCE/SONRA görselleri `README.md`'ye eklensin.

### ~~Görev 6.1~~ — Alembic Veritabanı Göç Altyapısı (Veri Kayıpsız Geçiş) *(TAMAMLANDI — Codex `gpt-6.3-astra xhigh`)*
- **Durum:** `alembic>=1.14`, `backend/alembic.ini` (parolasız), `backend/alembic/env.py` (SQLite `render_as_batch`, `compare_type=True`, tek bağlantı + log koruma), `0001_initial_schema.py`, `db.py` (`alembic_config`, eski `create_all` DB otomatik `0001_initial` damga + `upgrade head`), `Dockerfile`/`docker-compose.yml` ve `tests/test_migrations.py` (+6 test) tamamlandı (**`639 passed, -W error`**). Canlı PostgreSQL sıfır veri kaybıyla (43 gözlem, 90 görülme, 10 referans) `0001_initial (head)` sürümüne geçirildi; `api` ve `worker` konteynerleri doğrulandı.

### Görev 6.2 — Yanıtta Görsel Kanıt Karesi + Referans Önizleme (`D10`)
- **Amaç:** `/ask` ve `/voice/ask` yanıtlarının yanında eşyanın tespit edildiği işaretli fotoğraf/video karesini ve kayıtlı referans fotoğraflarının tarayıcı-uyumlu küçük resimlerini (`.heic` dahil!) göstermek.
- **Dokunulacak dosyalar:**
  - `backend/alembic/versions/0002_sighting_evidence_path.py` (YENİ — `sightings.evidence_path` `String(500), nullable=True`)
  - `backend/app/models.py` (`Sighting.evidence_path`), `backend/app/schemas.py` (`ItemReferenceOut.image_url`, `PlaceOut.sighting_id/evidence_url`, `EvidenceOut`, `AskOut.evidences`)
  - `backend/app/media.py` (YENİ — güvenli `media_dir` sınır kontrolü, `.heic`/EXIF uyumlu JPEG küçük resim üretimi, saf PIL `render_evidence_image(image, bbox, anchor_box, label)` çizici)
  - `backend/app/worker/video.py` & `backend/app/worker/pipeline.py` (fotoğrafta ve videoda kazanan kare için işaretli JPEG kanıtı `<media_dir>/evidence/` altına kaydet; commit hatasında temizle; 8 GB VRAM sırası değişmez)
  - `backend/app/whereabouts.py`, `backend/app/llm.py`, `backend/app/main.py` (`GET /sightings/{sighting_id}/evidence`, `GET /items/{item_id}/references/{ref_id}/image`, `/ask` + `/voice/ask` + `/observations/{id}/sightings` içinde `evidence_url` / `evidences`)
  - `web/index.html` (XSS-güvenli DOM: Bölüm 2'de referans küçük resimleri, Bölüm 4'te tarama kanıt kartları, Bölüm 5'te soru yanıtının altında görsel kanıt kartı + tıklayınca büyütme)
  - `backend/tests/test_evidence_and_media.py` (YENİ — yol dışına çıkma/traversal koruması, `.heic` → JPEG küçük resim, kanıt çizimi, video kazanan kare eşleşmesi, `/ask` `evidences` dönüşü, rollback dosya temizliği)
- **"Bitti" ölçütü:**
  - `pytest -W error` yeşil, canlı DB'de `0002` göçü sıfır veri kaybıyla uygulanır.
  - Gerçek fotoğraf/video taramasından sonra web arayüzünde `"Termosum nerede?"` yanıtının altında işaretli kanıt karesi ve Bölüm 2'de `.heic` referans küçük resimleri sorunsuz açılır.

### Görev 6.3 — Otomatik Ham Video Temizliği ve Medya Saklama Politikası
- **Amaç:** 50–100 MB'lık ham oda videoları işlenip kanıt kareleri kaydedildikten sonra diski doldurmasın; isteğe bağlı saklama süresi (`MEDIA_RETENTION_DAYS`) ile eski dosyalar güvenle temizlensin.
- **Dokunulacak dosyalar:**
  - `backend/app/config.py` & `.env.example` (`video_delete_raw_after_process: bool = False`, `media_retention_days: int = 0`)
  - `backend/app/worker/pipeline.py` (yalnızca `status="done"` commit'i **başarılı olduktan sonra** ve `video_delete_raw_after_process=True` iken ham video dosyasını sil ve `obs.image_path = None` yap; hata durumunda asla silme; `evidence_path` korunur)
  - `backend/app/medya_temizle.py` (YENİ — `--days N [--dry-run]` komutu: süresi dolmuş eski gözlem dosyalarını ve artık güncel olmayan eski kanıtları temizler; **`references/` klasörüne ve her eşyanın en son kanıt karesine ASLA dokunmaz**)
  - `backend/tests/test_media_retention.py` (YENİ — commit-sonrası video silme, hata anında koruma, `--dry-run`, referans + son kanıt dokunulmazlığı)
  - `README.md`, `CLAUDE.md`, `AGENTS.md`
- **"Bitti" ölçütü:**
  - `pytest -W error` yeşil; canlı video testinde kanıt karesi dururken ham video dosyasının ayar açıkken silindiği, kapalıyken korunduğu doğrulanır.

### Görev 6.4 — GitHub `README.md` ÖNCE/SONRA Görsel Vitrini
- **Amaç:** `https://github.com/ahmetaydogn/visroom` sayfasını açanların (ve hocanın) sistemin ne yaptığını 3 saniyede görebilmesi için gizlilik açısından güvenli 2 adet ÖNCE/SONRA görselini `docs/images/` altına ekleyip `README.md`'de sergilemek.
- **Dokunulacak dosyalar:**
  - `docs/images/h2_once_sonra_daginik21.jpg`, `docs/images/h2_once_sonra_daginik13.jpg` (kullanıcı onaylı, kişisel oda içermeyen genel Pinterest çalışma masası örnekleri, ~150–250 KB/dosya)
  - `README.md` (`## Doğrulanmış Ölçümler` bölümüne görsel tablo ekleme)
- **"Bitti" ölçütü:**
  - Hiçbir kişisel oda/eşya fotoğrafı içermediği doğrulanıp commit + GitHub push tamamlanır.

---

## Sonraki Aşamalar (İleri Yol Haritası)

- **Aşama 3 — Ses (faster-whisper):**
  - `POST /voice/ask` ve `POST /voice/note` uçları (mikrofondan web arayüzüyle kayıt → yerel `faster-whisper` medium/small → mevcut `/ask` veya `_manual_sighting` akışına bağlama).
  - *VRAM notu:* Whisper da aynı GPU kilidinden (`visroom:gpu_lock`) geçer ve iş bitince boşaltılır (~1–2 GB).
- **Aşama 4 — Video (ffmpeg + ByteTrack):**
  - `POST /observations/video` → `ffmpeg` ile sahne/saniye başına anahtar kare seçimi → bulanık kare eleme → ByteTrack ile aynı eşyayı tek gözlemde tekrar saymama → toplu konum güncelleme.
- **Aşama 5 — Kendi Modelimizi Eğitmek:**
  - Onaylanmış gerçek oda/eşya/kitaplık fotoğraflarını (hedef ≥100–200 etiketli foto) YOLO formatına dışa aktarma betiği → RTX 4060'ta yerel fine-tune → `data/test1` (ve yeni dokunulmamış test seti) üzerinde taban modelle karşılaştırmalı doğrulama.
