# Visroom Teknik İnceleme Raporu (REVIEW.md)

**İnceleme tarihi:** 21.12.2026 (29. inceleme — Faz 6 Ürünleştirme: Görev 6.1 Alembic, Görev 6.2 Görsel Kanıt + Referans Önizleme `D10`, Görev 6.3 Video/Medya Temizliği)  
**İncelenen dal / commit:** `main` (Görev 6.1 `978f235`, Görev 6.2 `c2f169b`, Görev 6.3 işlendi)  
**Rol:** Teknik denetçi (salt okunur kod denetimi; kod dosyalarına yalnızca Codex CLI dokundu)

---

## 1. Son Committen Beri Ne Değişti?

- **Görev 6.1 (`978f235` — Alembic göç altyapısı, 13 dosya, Codex `gpt-6.3-astra xhigh`):**
  - `backend/pyproject.toml` (`alembic>=1.14`), parolasız `backend/alembic.ini`, `backend/alembic/env.py` (tek bağlantı, SQLite `render_as_batch`, `compare_type=True`, log koruma), `0001_initial_schema.py`, `backend/app/db.py` (`alembic_config`, eski `create_all` DB için otomatik `0001_initial` damga + `upgrade head`), `Dockerfile`/`docker-compose.yml` ve `tests/test_migrations.py` (+6 test, **`639 passed, -W error`**).
  - Canlı Docker PostgreSQL 17.12 sıfır veri kaybıyla (43 gözlem, 90 görülme, 10 referans) `0001_initial (head)` sürümüne geçirildi; `api` ve `worker` güncellendi.
- **Görev 6.2 (`c2f169b` — Görsel kanıt karesi ve `.heic` uyumlu referans önizleme `D10`, 23 dosya, Codex `gpt-6.3-astra xhigh`):**
  - `0002_sighting_evidence` Alembic göçü (`sightings.evidence_path`), GPU'suz `backend/app/media.py` (`open_media_image`, `resolve_media_path` dizin/sembolik bağ sınırı, `render_jpeg_thumbnail`, saf PIL `render_evidence_image`/`save_evidence_image`), `pipeline.py` (fotoğraf & video kazanan kare kanıtları, rollback dosya temizliği, 8 GB VRAM sırası korundu), `whereabouts.py`/`schemas.py`/`llm.py`/`main.py` (`GET /items/{id}/references/{ref_id}/image`, `GET /sightings/{id}/evidence`, `/ask` & `/voice/ask` `evidences`, API'den ham dosya yolları gizlendi), XSS-güvenli `web/index.html` (0 `innerHTML`) ve `tests/test_evidence_and_media.py` (+22 test, **`661 passed, -W error`**).
  - Canlı doğrulama: `api` açılışta `0002_sighting_evidence (head)` göçünü sıfır veri kaybıyla uyguladı; canlı 48 MP `.heic` referans küçük resmi (`200 image/jpeg`, `360×480`, `24 KB`) ve `/ask` `evidences` yanıtı doğrulandı (`D10` KAPANDI).
- **Görev 6.3 (`e379f73` — Ham video temizliği ve güvenli medya saklama politikası, 10 dosya, Codex `gpt-6.3-astra xhigh`):**
  - `config.py` & `.env.example` (`VIDEO_DELETE_RAW_AFTER_PROCESS=false`, `MEDIA_RETENTION_DAYS=0`), `pipeline.py` (`_delete_raw_video`: yalnızca başarılı `done` commit sonrası, `media_dir` sınır + `evidence`/`references` + paylaşılan dosya kontrolü), `backend/app/medya_temizle.py` (`cleanup_old_media` + CLI `--days`/`--dry-run`; referansları, her eşyanın son konum kanıtını, kuyruktaki dosyaları ve `most_frequent` geçmişini korur) ve `tests/test_media_retention.py` (+21 test, **`682 passed, -W error`**). Canlı DB'de `app.medya_temizle --days 30 --dry-run` doğrulandı; kullanıcı onayıyla yerel `.env`'de `VIDEO_DELETE_RAW_AFTER_PROCESS=true` açılıp `worker` yenilendi.
- **Görev 6.4 (GitHub `README.md` görsel ÖNCE/SONRA vitrini, Codex `gpt-6.3-astra high`):**
  - Kişisel oda içermeyen 2 genel çalışma masası ÖNCE/SONRA görseli (`docs/images/h2_once_sonra_daginik21.jpg`, `docs/images/h2_once_sonra_daginik13.jpg`) `README.md`'ye eklendi, test sayısı `682 passed` olarak güncellendi ve Görev 6.1–6.4 topluca GitHub'a (`origin/main`) pushlandı.

- **Aşama 5 — Görev 5.5 (`48af706` — "Aşama 5 (Görev 5.5): Fotoğraf, video ve değerlendirmede H2+ hibrit zayıf sınıf takviyesi", 9 dosya, Codex `gpt-6.3-astra xhigh`):**
  - **`backend/app/config.py`:** Varsayılan kapalı 5 yeni ayar eklendi (`notebook_specialist_weights=""`, `notebook_specialist_conf=0.25`, `weak_openvocab_weights=""`, `weak_openvocab_conf=0.50`, `weak_openvocab_imgsz=640`). Boş yol ilgili takviyeyi tamamen kapatır, ağırlık dosyası yoksa uyarı verip sessizce atlar.
  - **`backend/app/worker/vision.py`:** `needed_specialist_prompts(main_prompts, existing_dets)` yalnızca istenen ama taban YOLOE'nin karede hiç bulamadığı grupları seçer (`earbuds` ile `earbuds case` kesinlikle ayrıdır, defter ilk istenen defter adıyla döner, bağlam tespitleri eklenmez). `Vision.supplement_weak_frames` iki dedektörü asla aynı anda VRAM'de tutmaz: taban `unload_detector()` → gerekiyorsa `notebook_specialist` yükle/çalıştır/`del + gc + _free_cuda` → gerekiyorsa `weak_openvocab` yükle/çalıştır/`del + gc + _free_cuda` → `depth_map`.
  - **`backend/app/worker/pipeline.py` & `backend/app/degerlendir.py`:** Fotoğraf, video (toplu karelerde tek yükleme) ve `app.degerlendir` (yeni `--no-specialist` bayrağı ile A/B kıyaslaması) aynı aşamalı VRAM sırasına bağlandı.
  - **`backend/tests/test_weak_specialist.py` (YENİ):** +24 GPU/ağ gerektirmeyen birim testi (`WeakSet` ile ardışık dedektör serbest bırakma kanıtı, `earbuds`/`earbuds case` ayrımı, `--no-specialist`, eksik ağırlık atlama) → **`633 passed, -W error temiz`** (`25,66 sn`). `.env.example`, `README.md`, `CLAUDE.md`, `AGENTS.md` (`PARITY_OK`) senkron güncellendi.
  - **Ağırlık kurulumu ve KRİTİK GÖRSEL KUTU DENETİMİ (`yoloe-26s-seg.pt` değişmedi, `sha256=48f24206bc86`):**
    - `/root/.cache/weights/` içine `visroom-notebook-seg.pt` (`23 MB`, `H2`) ve `visroom-weak-ov-seg.pt` (`30 MB`, `H1`) kopyalandı.
    - **Görsel kutu denetimi kritik bir aldatmacayı yakaladı:** Görüntü düzeyindeki `beklenen.json` metrikleri `H1` (`visroom-weak-ov-seg.pt`) için `mic 4/4`, `earbuds case 5/6` gösterse de çizilen kutular incelendiğinde modelin gümüş masa ayağını (`masa40`, `0,57`) ve standdaki telefonu (`masa28`, `0,72`) mikrofon, mavi küçük kapağı (`masa1`, `0,69`) ise kulaklık kutusu sandığı görüldü. Yanlış yerelleştirme canlıya alınmadı: altyapı kodda hazır kalırken `.env`'de **`WEAK_OPENVOCAB_WEIGHTS=` (kapalı)** bırakıldı.
    - Buna karşılık **`visroom-notebook-seg.pt` (`H2` defter uzmanı)** 12 geliştirme fotoğrafında tek tek görsel olarak denetlendi: `0,30` eşiğinde (`masa1 0,26` ve `masa4 0,28` elenerek) gerçek spiralli/açık defterleri pikselli maskeyle yakaladığı kanıtlandı → `.env`'de **`NOTEBOOK_SPECIALIST_WEIGHTS=visroom-notebook-seg.pt`** ve **`NOTEBOOK_SPECIALIST_CONF=0.30`** etkinleştirilip `visroom-worker-1` yeniden oluşturuldu.

- **`O18 + O19` (`d90ea65` — "O18+O19: Referans kırpmada imgsz=640+merkez seçimi ve videoda p90 netlik eşiği", 8 dosya, Codex `gpt-6.3-astra xhigh`):**
  - **`backend/app/worker/vision.py:124-139`:** `select_reference_box(dets, image_size)` eklendi — referans fotoğrafındaki ana eşyayı yalnızca `conf` yerine `conf * max(0.2, 1 - cdist) * (max(area_frac, 1e-6) ** 0.35)` puanıyla (güven + merkeze yakınlık + anlamlı alan) seçer.
  - **`backend/app/worker/pipeline.py:52-89` (`embed_reference`):** Yakın çekim referanslarda önce `imgsz=min(640, s.detect_imgsz)` dener; boş dönerse `s.detect_imgsz` yedeğine geçer ve kutuyu `select_reference_box` ile seçer (`unload_detector()` sırası ve 8 GB VRAM düzeni korundu).
  - **`backend/app/worker/video.py:41-61` (`select_keyframes`):** En az 5 aday karede netlik referansı `max(scores)` yerine `np.percentile(scores, 90)` alınır (`ref_peak <= 0` veya `<5` karede `max(scores)` yedeği korunur). Tek bir aşırı detaylı karenin düz duvarlı net sahneleri `BLUR` diye elemesi önlendi.
  - **`backend/tests/test_embed_preprocess.py`, `test_video.py`, `test_vram_guard.py`:** +8 yeni birim testi (**`609 passed, -W error temiz`**). `AGENTS.md` ve `CLAUDE.md` gövde eşitliği (`PARITY_OK`) korundu.
  - **Canlı 9 referans yenileme (`22,10 sn`):** `ref=3, 4` (cüzdan `delta=0,1396 / 0,3343`), `ref=5` (açık laptop `0,2814`) ve özellikle kenar nesnesi kırpılmış `ref=8, 9` (kapalı laptop **`delta=0,8337 / 0,6761`**) temizlendi.

- **Görev 4.5 (`06d65f0` — "Görev 4.5: Seçmeli VLM eksik eşya taraması (VLM_MISSING_ITEMS_ENABLED)", 9 dosya, Codex `gpt-6.3-astra xhigh`):**
  - **`backend/app/config.py`:** `vlm_missing_items_enabled: bool = False` (varsayılan kapalı — bakiye bittiğinde veya yerel modda sıfır maliyet) ve `video_max_missing_vlm_frames: int = 5` (video kare maliyet tavanı).
  - **`backend/app/worker/vlm.py`:** `missing_items_question` (sıkı halüsinasyon-karşıtı İngilizce JSON istemi), `parse_missing_items` (sıkı kanonik beyaz-liste ayrıştırıcı, uydurma anahtar/çapa reddi) ve `find_missing_items` (fotoğraf başına tek JSON çağrısı, `402`/`429`/bağlantı hatasında çökmeden `{}` döner).
  - **`backend/app/worker/pipeline.py`:** `_missing_items` yalnızca YOLOE'nin hiç tespit etmediği, referans fotoğrafı olmayan (`not it.references`, gömme bekleyenler dahil!), kitap/yığın olmayan ve ortak istem paylaşmayan eşyaları seçer; `_missing_item_anchors` yalnızca karede tekil raf-dışı çapaları alır. Hem fotoğrafta hem videoda (`video_max_missing_vlm_frames` en net kareler) her zaman `v.unload()` sonrası çalışır ve `detail={"source": "vlm_missing"}` ile kaydeder.
  - **`backend/app/degerlendir.py`:** `--vlm-missing` bayrağı ve kurtarılan `on`, yanlış `on`, yeni beklenmeyen/olası YP ve tüm beklenenler üzerinden toplam kapsama doğruluğu raporu eklendi.
  - **`backend/tests/test_vlm_missing.py` (YENİ):** +42 GPU/ağ gerektirmeyen birim testi (**`601 passed, -W error temiz`**). `.env.example`, `README.md`, `CLAUDE.md`, `AGENTS.md` senkron güncellendi.

- **Görev 4.4b / `O16 + D17` (`7796df6` — "O16+D17: Bulut reasoning_effort=none, boş yanıt koruması, VLM hata logu ve test .env yalıtımı", 6 dosya, Codex `gpt-6.3-astra xhigh`/`high`):**
  - Resmi DeepSeek API (`https://api.deepseek.com/v1`, `deepseek-flash`) canlı duman testinde modelin varsayılan olarak `reasoning_content` ürettiği ve kısa `max_tokens` bütçesinde `content=""` döndürdüğü yakalandı → `CLOUD_REASONING_EFFORT` (`Literal["","none","low","medium","high"]`, varsayılan `"none"`) eklendi (`0,82 sn`, `1–3` token, boş içerik yok).
  - `cloud_ai.py`: Boş/sadece boşluk `content` için `ValueError` koruması eklendi (`llm.answer` güvenli olgulara döner, `vlm._chat` yeniden dener).
  - `worker/vlm.py` (`D17` KAPANDI): `_chat` hatalarında anahtar/gövde sızdırmadan hata sınıfı ve varsa HTTP durum kodu `log.warning` ile yazılır.
  - `backend/tests/conftest.py`: `autouse=True` `isolate_settings` fixture'ı ile testler kök dizindeki `.env` dosyasından yalıtıldı (hem kök dizinden hem `backend/` içinden **`559 passed, -W error`**).
  - `visroom-worker-1` içindeki `pillow-heif`, `faster-whisper 1.2.1` ve `nvidia-cublas-cu12` paketleri `docker commit` ile `visroom-worker:latest` imajına kalıcı alındı (`D12` kapatıldı).

- **Görev 4.4 (`3282cbe` — Seçmeli OpenAI-uyumlu bulut LLM/VLM sağlayıcı desteği, 9 dosya, Codex `gpt-6.3-astra xhigh`):**
  - **`backend/app/config.py`:** Varsayılanlar %100 yerel (`llm_provider="ollama"`, `vlm_provider="ollama"`) ve `_ollama_must_be_local` kilidi aynen korundu. `cloud_api_base_url` (dış hostlarda yalnızca `https://`, kullanıcı bilgisi/sorgu/parça yasak, normalleştirme öncesi yerel host kontrolü), `cloud_api_key` (`Field(default="", repr=False)` + `hide_input_in_errors=True`), `cloud_llm_model`/`cloud_vlm_model` (`deepseek/deepseek-v4.1-flash-1214`) ve sağlayıcı açıkken boş anahtar/model doğrulaması eklendi.
  - **`backend/app/cloud_ai.py` (YENİ):** Ek bağımlılık eklemeden `httpx` ile OpenAI-uyumlu `/chat/completions` istemcisi (`extract_text_content` düz metin + çok parçalı `[{"type":"text"}]` desteği, `HTTPError` içinde API anahtarı maskeleme, Ollama'ya özel `repeat_penalty`/`think` gönderilmez).
  - **`backend/app/llm.py`:** `llm_provider == "openai_compat"` iken yerel GPU kilidi (`gpu_lock`) alınmadan bulut LLM çağrılır (`max_tokens=256`, `strip_thinking`), hata durumunda yalnızca hata sınıf adı gösterilir.
  - **`backend/app/worker/vlm.py`:** `vlm_provider == "openai_compat"` iken `data:image/jpeg;base64,...` `image_url` formatıyla bulut VLM çağrılır (`ask_on` için `max_tokens=64`, kitap sırtı OCR için `max_tokens=1024`, `temperature=0`, `repeat_penalty` yok).
  - **`backend/tests/test_cloud_ai.py` (YENİ):** +63 ağ/GPU gerektirmeyen güvenlik, URL/HTTPS, sır gizleme, LLM ve VLM sağlayıcı testi (**`550 passed, -W error temiz`**). `.env.example`, `README.md`, `CLAUDE.md`, `AGENTS.md` senkron güncellendi.
  - **Veri temizliği (git dışı):** Kullanıcı isteğiyle `data/masalar/masa2.webp`, `data/masalar/masa2_sonuc.jpg` ve `data/masalar/beklenen.json` içindeki `masa2.webp` girdisi silindi (`data/media` içinde kalıntı yok).

- **Görev 4.3 / `O15` (`bc4762e` — "O15: DINOv2 gömmesinde uzun nesneler için gri kare dolgu (pad_square)", 4 dosya, Codex `gpt-6.3-astra xhigh`):**
  - **`backend/app/worker/vision.py:36-42, 119-120`:** `pad_square(image, color=(128, 128, 128))` eklendi; `Vision.embed` dikdörtgen kırpmaları en-boy oranını bozmadan nötr gri dolguyla kareye tamamlayıp standart DINOv2 işlemcisine verir (uzun-ince eşyalarda kapak/taban kaybı önlendi).
  - **`backend/tests/test_embed_preprocess.py` (YENİ):** +7 GPU'suz birim testi (**`487 passed, -W error temiz`**). `CLAUDE.md` ve `AGENTS.md` senkron güncellendi.
  - **8 Geliştirme Eşya Seti A/B Ölçümü (`1454` gerçek negatif kutu, dokunulmamış 5 test setine dokunulmadan):** Mevcut `center_crop` `TP 14/23, FP 2/1454, F1 0,718` → doğrudan kareye ezme (`RESIZE224`) `F1 0,684` (elendi) → **`pad_square` `TP 18/23 (+4 TP), FP 4/1454, F1 0,800 (+8,2 puan)`** (`stanley_termos` `6/6, 0/131, F1 1,000`, `vantilator` `F1 0,857 → 1,000`, `canta` `F1 1,000`, `kalemlik` `0,000 → 0,667`).
  - **Canlı RTX 4060 doğrulaması (`obs_id=37`, `20261220_002350.mp4`, `41,24 sn`):** Canlı DB'deki 2 termos referansı `embed_reference` ile yeniden gömüldü; 4K videoda siyah Stanley termos **`match_distance=0,2849`** (`conf=0,715`) ile yakalanıp kaydedildi (`POST /ask` → `"Termosun masanın üstünde."`).

- **Aşama 4 — Video / Seçenek A+ (`41ae537` — "Aşama 4 (Video): akıllı anahtar kare, toplu VRAM işleme ve çoklu-kare konsensüsü", 10 dosya, Codex `gpt-6.3-astra xhigh`):**
  - **`backend/app/worker/video.py` (YENİ):** `sharpness_score` (320 px gri Laplacian varyansı), `frame_signature` / `frame_distance` (32×32 normalized L1), `select_keyframes` (bulanık kareleri `min_sharpness_ratio=0.35` ile ele, en keskinden başlayarak `min_diff=0.08` farklı en fazla 10 kareyi kronolojik sırada seç), `extract_keyframes` (`ffmpeg` 2 fps, ilk 60 aday, `TemporaryDirectory` otomatik temizlik) ve `consolidate_video_sightings` (`item_id` bazında oy+güven konsensüsü, eşit oyla çelişen konumları atlama, `video_frames`/`video_total_frames` kaydı).
  - **`backend/app/worker/pipeline.py`:** Fotoğraf ve video için ortak `_Catalog`/`_Frame`/`_detect_frame`/`_match_frame` soyutlaması; `_process_video` 8 GB VRAM için toplu aşama sırasını uygular (1 kez `unload_ollama_if_loaded` → tüm karelerde YOLOE + kesik kitaplık `imgsz=640` yedeği → 1 kez `unload_detector()` → tüm tespitli karelerde Depth → 1 kez `unload_depth()` → tüm karelerde çapa/zincir/DINOv2 + `frame.dets=[]` maske temizliği → `finally: v.unload()` → gerekiyorsa VLM + kitaplık/kitap kapsama alanı ve netliğine göre en fazla 3 karede sırt okuma → konsensüs). `process_observation` video için `gpu_lock(timeout=900)` alır; tek fotoğraf yolu korundu.
  - **`backend/app/config.py`, `jobs.py`, `main.py`:** 6 video ayarı (`video_sample_fps=2.0`, `video_max_candidates=60`, `video_max_frames=10`, `video_max_upload_bytes=100 MB`), `enqueue_observation` `job_timeout=900`, `POST /observations/video` (video uzantı/MIME beyaz listesi, 100 MB sınırı, commit hatasında dosya silme).
  - **`web/index.html`:** Bölüm 4'e oda videosu yükleme, durum takibi ve kare sayılı sonuç gösterimi eklendi (`innerHTML` yok — XSS korumalı).
  - **`backend/tests/test_video.py` (YENİ):** +40 yeni test (**`473 passed, -W error temiz`**). `README.md`, `CLAUDE.md`, `AGENTS.md` güncellendi.

- **Aşama 3 — Görev 3.1 + 3.2 (`cf10b18` — "Aşama 3 (Ses): yerel faster-whisper medium, /voice/ask, /voice/note ve web mikrofon", 14 dosya, Codex `gpt-6.3-astra xhigh`):**
  - **`backend/app/worker/speech.py` (YENİ):** `faster-whisper medium` (`tr`, CUDA `int8_float16` ~2 GB VRAM, otomatik CPU `int8` yedek), `visroom:gpu_lock`, CUDA öncesi `unload_ollama_if_loaded`, iş sonu `del model; gc.collect(); _free_cuda()` VRAM temizliği, `ffmpeg` 16 kHz mono float32 ses çözme (`av 19.1.0` uyumsuzluğunu tamamen önler), `local_files_only=True` çevrimdışı önbellek önceliği, `vad_filter=True` + `condition_on_previous_text=False` + `initial_prompt`.
  - **`backend/app/config.py` & `backend/app/jobs.py`:** Whisper ayarları (`whisper_model="medium"`, `whisper_download_root="/root/.cache/whisper"`, `whisper_timeout=120.0`) ve Redis bağlantısını `finally`'de kapatan senkron `run_transcription(audio_path, initial_prompt=...)`.
  - **`backend/app/main.py` & `backend/app/schemas.py`:** `POST /voice/ask` (`VoiceAskOut`) ve `POST /voice/note` (`VoiceNoteOut`, `ObservationSource.voice`), ses uzantısı + `MediaRecorder` uzantısız MIME eşlemesi, 20 MB sınırı, geçici ses dosyasının `finally`'de silinmesi, `_voice_prompt(db)` kayıtlı ad ipucu, belirsiz eşya/oda/çapa/ilişki durumunda `422` ile kaydetmeme koruması (aynı odada tek "masa" sözünün iki farklı masayla çakışmasını bile reddeder).
  - **`backend/app/textmatch.py:155-182`:** `parse_shelf_level` Türkçe sıra sayı kelimelerini (`ilk/birinci..onuncu`) tanır; `"üstten altıncı"` içinde sahte `"en alt"` eşleşmesi `\ben alt` kelime sınırıyla kapatıldı.
  - **`docker-compose.yml` & `backend/pyproject.toml`:** `api` hafif ve GPU'suz kaldı; yalnızca `worker` `EXTRAS="[vision,speech]"` (`nvidia-cublas-cu12` Linux'ta PyTorch cu132 yanında `libcublas.so.12` sağlar) ve `HF_HUB_DISABLE_XET="1"` eklendi.
  - **`web/index.html`:** Mikrofonla soru / sesli konum notu (`MediaRecorder`, track temizliği) ve ses dosyası yükleme kontrolleri; `innerHTML` yok (XSS korumalı).
  - **`backend/tests/test_voice.py` (YENİ) & `test_textmatch.py`:** +74 yeni test (**`433 passed, -W error temiz`**). `README.md`, `CLAUDE.md`, `AGENTS.md` güncellendi.

- **Görev 2.8 (`3b75b6a` — "Dikey kitap sırtı 90° döndürme ve yakın çekim kitaplık imgsz=640 yedeği", 10 dosya, Codex `gpt-6.3-astra high`):**
  - **`backend/app/worker/vlm.py:124-182` (`needs_vertical_rotation`):** Yatay raflar (`gx/gy = 0.62..0.75`) ile dikey dizili kitaplıklar (`gx/gy = 1.16..1.86`) arasında sıfır çakışmalı gradyan oranı saptandı. `orientation == "shelf"` ve `gx/gy >= 1.15` iken şerit OCR öncesinde tek geçişte 90° CCW döndürülür (**0 ek VLM çağrısı**, 0,3 ms CPU, `orientation == "stack"` asla dönmez). Instagram dev A/B testinde (`kitaplik-024 + 027`, 41 kitaplık katalog): `TP 6 → 22` (**3,7× artış**, `F1 0.279 → 0.746`, `0` yanlış raf), 4 negatif odada `0` FP.
  - **`backend/app/spatial.py:577-592`, `worker/vision.py:56-75, 166-184`, `worker/pipeline.py:125-153`, `degerlendir_kitaplik.py:71` (`select_shelf_with_fallback`):** Yakın çekimde YOLOE `imgsz=1280` kitaplığın yalnızca üst yarısını yakaladıysa (`y1 <= 0.05*H`, `w >= 0.60*W`, `y2 <= 0.68*H`), `unload_detector()` **öncesinde** (8 GB VRAM düzeni korunarak) `imgsz=640` denenir ve yalnızca hem alan hem yükseklik `>%15` artarsa seçilir. `ev_yakin.jpg` `TP 1 / FP 3 → TP 7 / FP 1` (raf doğruluğu `%87,5`, `0` halüsinasyon) sıçradı; orta/uzak çekimlerde hiç tetiklenmez.
  - **`backend/tests/test_book_spines.py`, `test_pipeline_guards.py`, `test_vram_guard.py`:** +14 yeni test (**`359 passed, -W error temiz`**). `CLAUDE.md` ve `AGENTS.md` güncellendi.
- **5. Dokunulmamış Test Seti (`data/test_kitaplik`, 20 foto, 3 benzersiz Instagram gönderisi) Final Genelleme Ölçümü (ayar/düzeltme YAPILMADAN, yalnız rapor):**
  - **Kitaplık tespiti & kapsama:** Eski (`788e5f1`) `19/20`, ort. kapsama `0,30` → Yeni (`3b75b6a`) **`20/20 (%100)`, ort. kapsama `0,76` (2,5× artış; 17 birleştirme, 3 `imgsz=640` yedeği)**.
  - **Açık OCR & 90° dikey döndürme:** 60 raf şeridinin **32/60'ı (%53)** otomatik 90° döndürüldü, **53/60'ında (%88)** başlık okundu (1020 ham başlık, `59/60` temiz JSON, ort. `4,58 sn/şerit`).
  - **18 başlıklı ev kataloğu ile çapraz çarpışma (1080 kitap×şerit sınaması):** 15 kitapta **0 FP**; yalnız tek kelimelik çok genel Türkçe kelimelerde (`"Daha"`, `"Yabancı"`) başka uzun kitap adlarının alt kelimesi olarak eşleşme (`"Yabani Otların Arasında"`, `"birazcık daha..."`) ve gerçek *Hobbit* eşleşmesi gözlendi (kural gereği test setine göre ayar yapılmadı, bilinen sınır `D15` olarak kaydedildi).

- **Instagram 41-Fotoğraf Kitaplık Veri Seti Bölmesi (git dışı, gönderi ID bazında sıfır sızıntı, `seed=42`):**
  - 41 fotoğrafın yalnızca **6 benzersiz Instagram gönderisine** ait olduğu tespit edildi (`DdCIVh-jlQQ`: 19 foto aynı evin kitaplığı, `DeZVQMbDVTS`: 16 foto, 4 küçük gönderi 1–2 foto). Görsellere bakılmadan gönderi bazında bölündü:
    - `data/kitaplik_instagram/`: **21 geliştirme fotoğrafı** (3 benzersiz gönderi: `DdCIVh-jlQQ`, `DOWGvY5CKxo`, `Dfw1fiPNZSI`).
    - `data/test_kitaplik/`: **20 dokunulmamış test fotoğrafı** (3 benzersiz gönderi: `DeZVQMbDVTS`, `DWGy_YrjCxl`, `DeZJd5qgrKP`) + `_DOKUNMA.txt` (`ortak gönderi = 0`).
- **Organik Ev Kitaplığı (`data/kitaplik_ev`: 3 foto, 18 başlıklı katalog + 5 çeldirici) İlk Ölçümünde 3 Kök Neden Yakalandı ve Görev 2.7 (`7e203df`, 10 dosya, Codex `gpt-6.3-astra high`) ile Çözüldü:**
  - **`backend/app/spatial.py:81, 415-485` (`shelf=True` birleştirme):** Eski üst-%20 düzlem + `%8` hata kuralı 24 gerçek kitaplık fotoğrafından **23'ünde `taken=[]`** döndürüp kitaplıkları yarım kesiyordu (`res/span = 0.15..0.99`, oysa ortanca derinlik farkı `0.03..0.20`). `shelf=True` yolu, güncel birleşik maskeyle **ortanca derinlik farkı `<= 0.25 * span`** (`DEPTH_TOL`) kuralına geçirildi; `shelf=False` (masa/sehpa Y8 yolu) 960 sentetik kıyaslamada birebir korundu. Sonuç: `ev_orta` **5 parça tam birleşti** (`cov 0.16 → 0.48`), `ev_yakin` sol+sağ yarılar birleşti (`cov 0.28 → 0.49`), `kitaplik-022/023/024` `0.40 → 0.81..0.93`.
  - **`backend/app/worker/vlm.py:79-95, 123-173` (Katalogsuz Açık OCR + `repeat_penalty=1.2`):** Yoğun raflarda `temperature=0` tekrar döngüsüne (`"İmam Nefevi" x 50`, 8,95 sn bozuk JSON) giriyordu; `num_predict=512, repeat_penalty=1.2` döngüyü %100 bitirdi (`ask_on` değişmedi). 18 başlıklı katalog VLM promptuna verildiğinde copy-bias halüsinasyonu (hatta kanıtlı JSON'da bile 6 halüsinasyon) oluştuğu A/B testiyle kanıtlandı → VLM artık **katalogsuz açık OCR** yapar (katalog boyutu 10 da olsa 500 de olsa prompt sabit ve halüsinasyon 0; boş katalogda VLM çağrılmaz).
  - **`backend/app/textmatch.py:20-73` (`match_spine_titles`):** Türkçe diakritik katlama (`ç→c, ğ→g, ı→i, ö→o, ş→s, ü→u`, mevcut `normalize`/`find_items` bozulmadan), yazar/yayınevi ekli sırtlar için kayan kelime penceresi, tek kelimelik başlıklarda `>= 0.90` sıkı pencere eşiği (`Siyasi→Simyacı` ve `Seller→Sefiller` yanlış pozitifleri kapatıldı) ve yakın aday (`< 0.05`) elemesi eklendi.
  - **`backend/app/degerlendir_kitaplik.py:34, 100` & `backend/app/kesfet.py:48`:** Kitaplık tespit istemi `["bookshelf", "bookcase", "shelf", "shelving unit"]` olarak genişletildi (`ev_uzak` 0 → 1 tespit; Instagram dev 16/21 → 19/21).
  - **`backend/tests/test_y8_surface.py` & `test_book_spines.py`:** +18 yeni test (**`345 passed, -W error temiz`**). `CLAUDE.md`, `AGENTS.md`, `README.md` güncellendi (5. dokunulmamış test seti `data/test_kitaplik` eklendi).

- **Görev 2.5 + 2.6 (`788e5f1` — "Kitaplık raf şeridi ve yerel Qwen3-VL kitap sırtı okuma", 10 dosya, Codex `gpt-6.3-astra high`):**
  - `backend/app/textmatch.py`: `match_spine_titles()` — Türkçe normalizasyon (`İ/ı/ş/ğ/ç/ö/ü`) + `SequenceMatcher` bulanık eşleştirme, takma ad desteği, eşit skor/belirsiz/uydurma/tekrar reddi.
  - `backend/app/spatial.py`: `shelf_band_boxes()` (alttan 1..N paylı raf şeritleri) ve `merge_book_regions()` (yakın/örtüşen `book`/`books` kutularını tek kırpma bölgesinde birleştirme); mevcut yüzey/çapa fonksiyonlarına dokunulmadı.
  - `backend/app/worker/vlm.py`: `crop_region()`, `spine_question()`, `parse_spine_list()`, `read_book_spines()` — yerel `qwen3-vl:4b-instruct` ile kapalı-katalog kitap sırtı okuma (geçerli `[]` cevabında gereksiz retry yok). Denetim + canlı A/B ölçümünde `json.dumps` array biçiminin 4B modelde copy-bias (23 halüsinasyon) yarattığı kanıtlanıp madde-listeli (`- Başlık`) ve yalnız ana ad gönderen biçime geçirildi (**23 → 0 halüsinasyon**).
  - `backend/app/worker/pipeline.py`: `vision().unload()` sonrasında aynı VLM sınırında `_read_book_spines()` (raf şeridi + masa üstü kitap yığını, çelişen çoklu raf eşleşmeleri elenir, 8 GB VRAM güvenli).
  - `backend/app/degerlendir_kitaplik.py`: Veritabanına yazmadan raf katı, yığın sırası, halüsinasyon ve VLM süresi ölçüm aracı (`kitaplik_ozet.json` + `kitaplik_gorsel/`).
  - `backend/tests/test_book_spines.py` & `test_pipeline_guards.py`: +31 yeni test (**`327 passed, -W error temiz`**).
  - `README.md`, `CLAUDE.md`, `AGENTS.md`: Aşama 2 tamamlandı olarak işaretlendi ve `app.degerlendir_kitaplik` belgelendi.
  - **Canlı GPU doğrulama (7 gerçek foto, 20 kırpma):** `TP 9 / FP 0 / FN 1`, **kesinlik `1.000`**, **duyarlılık `0.900`**, **F1 `0.947`**, **0 halüsinasyon**, ort. VLM **1,58 sn** (`masa6.3` 6/6 tam sıra, `masa6.4` otomatik YOLOE+VLM 3/4 tam sıra, `masa6.2` + 4 negatif kitaplıkta 14/14 raf şeridi `[]`).
- **Bakım (`0773a86`):** `AGENTS.md` depoya eklendi (kullanıcı onayıyla).
- **Seçenek A — Çoklu-Açı, Farklı Işık ve Farklı Mekân DINOv2 Genelleme Ölçümü (kod değişikliği yok, 7 yeni deney × ~315 gerçek negatif foto):**
  - Farklı oda/ışık/açı içeren 6 eşya türünde (Stanley, bej omuz çantası, pembe kronometre, mor el vantilatörü, bej kalemlik, koyu gri fare) `MATCH_THRESHOLD = 0.35` doğrulanıp kesinleştirildi: `0.40–0.45`'e çıkmak çanta (`0.371`), fare (`0.386`) ve vantilatörde (`0.427`) yanlış pozitif üretiyor; `0.35` ise farklı odalardaki net eşyaları (`0.179–0.346`) yakalayıp yanlış pozitifleri sıfıra yakın tutuyor.
  - Örtülü (`masa5` Stanley: `0.847`) veya çok küçük/karanlık (`masa6` `94×37` fare: `0.630–0.715`) tek referansın DINOv2'yi bozduğu kanıtlandı → eşik yükseltmek yerine temiz, önü açık 2–3 açılı referans kuralı benimsendi.
- **Görev 2.5a (`431d97d` — "Çok çapalı oda keşif modu (`app.kesfet --oda`)", 3 dosya, Codex `gpt-6.3-astra high`):**
  - `backend/app/kesfet.py`: `ROOM_ANCHOR_GROUPS` (`desk`, `table`/`coffee table`/`nightstand`, `bed`, `chair`, `bookshelf`/`shelf`), `dedupe_room_anchors` (`IoU >= 0.5`), `inside_shelf` + `best_anchor`, `group_stacks` kitap yığını istatistiği, `summarize_room_scan`, `pick_room_subsets` (`kitapliklar` + `coklu_capa_odalar`) ve renkli `_draw_room` eklendi. Masa modu %100 geriye uyumlu. Denetim sırasında döngü içi `unload_detector`/`unload_depth` performans hatası yakalanıp temizlendi (~5× hızlanma; `finally: v.unload()` korundu).
  - `backend/tests/test_kesfet.py`: +12 yeni test (**`296 passed, -W error temiz`**).
  - **200 geliştirme oda fotoğrafı (`data/odalar`) GPU taraması:** **3 dk 25 sn** (~1,0 sn/foto), **200/200** çapa, **195** çok-çapalı, **117** kitaplıklı, **21** rafta kitap yakalanan oda; `coklu_capa_odalar` en üst sırası %100 gerçek yaşanan odalardan (`oda-242`, `oda-201`, `oda-147`, `oda-122`) oluştu.
- **Görev 2.3e / Seçenek B (`f7c35c0` — "Y8: Duvar taşmalarında masa yüzeyini ve ana parçayı doğru seç", 6 dosya, Codex `gpt-6.3-astra high`):**
  - `backend/app/spatial.py:83-91, 178-258, 396-478`:
    - `surface_mask` / `_surface_fit`: Tek `0–35%` üst dilime mahkûm kalmak yerine `%0–35`, `%30–70`, `%50–90`, `%60–100` bantlarını üstten aşağı dener; en az 50 pikselden (`rank == 3`) bulunan ilk geçerli yatay düzlemi (`by = b·H/span > 1e-9`) seçer.
    - Üst bant doğrulanmış dikey duvarsa (`by <= 1e-9` ve o bantta `>= %50` uyum), duvara uyan pikseller sonraki bantlardan çıkarılır (duvar–tabla geçiş basamağının sahte pozitif eğim üretmesi engellenir). Duvar çıkarıldıktan sonra hem kalan piksellerin `>= %50`'si hem toplam maskenin `>= %12`'si kabul edilir (`masa40` tipi ağır duvar taşmaları), %6 gibi ufak masa uçları duvarı kurtaramaz (`daginik19[0]`).
    - Duvar kanıtı yokken düzlem tutmazsa maske boşaltılmaz, güvenli fallback `(anchor.mask, None)` döner (bozuk `plane` geri döndürme hatası kapandı). Sabit/eksik derinlikte yön kısıtı uygulanmaz.
    - `select_anchor_parts` + `_merge_candidates`: Birden çok çapa adayı varken geçerli yatay düzlemi olan en güvenli adayı ana parça seçer (maskesiz ilk aday sonraki maskeli adayı gizlemez). `_coplanar` artık yeni piksel bölgesinde de yatay yüzey arar; duvar parçaları ortanca hatası küçük olsa bile masaya katılmaz. Kitaplık (`shelf=True`) dikey kalmaya devam eder.
  - `backend/app/worker/pipeline.py:147-153`, `backend/app/degerlendir.py:78-94`, `backend/app/kesfet.py:320-330`: Üç akış da aynı `select_anchor_parts` fonksiyonuna bağlandı.
  - `backend/tests/test_y8_surface.py`: Duvar taşması, `oda1` dar tabla/geniş halı, düşük inlier, çapraz masa, `masa40` ağır duvar, `daginik19` çoklu aday ve sabit/eksik derinlik için **29 yeni sentetik test**.
  - `CLAUDE.md` ve `AGENTS.md`: Başlıkları dışında birebir eşitlendi; yeni geometri kuralları ve 4. dokunulmamış set (`data/test_odalar`) eklendi.
- **250 Fotoğraflık Pinterest Oda Veri Seti Bölmesi (git dışı, sıfır sızıntı, `seed=42`):**
  - `data/odalar/`: **200 geliştirme/keşif oda fotoğrafı** (159 `.jpg`, 34 `.png`, 7 `.webp`; 175 dikey, 16 yatay, 9 kare; 622–4032 px, maks 12,2 MP).
  - `data/test_odalar/`: **50 dokunulmamış oda test fotoğrafı** + `_DOKUNMA.txt` (`overlap = 0`).

---

## 2. Kalan Hatalar, Riskler ve Notlar (Önem Sırasıyla)

### YÜKSEK
- **Açık YÜKSEK bulgu kalmadı!** (`Y8` kapatıldı — kalan ekstrem yan-panel / 3 tarafı kapalı kutu-komodin sınırı aşağıda `D14` olarak belgelendi.)

---

### ORTA

#### O6 *(KAPANDI — `7e203df`)*: Kitaplık raf katı & kitap sırtı okuma organik ev kitaplığında doğrulandı
- **Dosya / Satır:** `backend/app/spatial.py:415-485`, `backend/app/worker/vlm.py:123-173`, `backend/app/textmatch.py:20-73`, `backend/app/degerlendir_kitaplik.py`
- **Durum:** Organik ev kitaplığında (`ev_yakin`, `ev_orta`, `ev_uzak`, 18 başlıklı katalog + 5 çeldirici) ve 7 fotoluk `kitaplik_deneme` setinde **0 halüsinasyon** ile doğrulandı (`ev_orta` raf doğruluğu `%80`, `ev_uzak` raf doğruluğu `%100`, `kitaplik_deneme` kesinlik `1.000`).
- **Bilinen doğal sınırlar (`D15`):** (1) Aşırı yakın çekimlerde `imgsz=640` yedeği `ev_yakin` (`%49→%96`) ve `test_kitaplik` (3 foto) gibi olguları çözdü; kalan raf kayması (`ev_yakin` 1, `ev_orta` 1) eşit raf yükseklik varsayımından gelir. (2) Çok genel tek kelimelik kitap adları (`"Daha"`, `"Yabancı"`), başka uzun kitap adlarının içinde alt kelime olarak geçerse (`"Yabani Otların Arasında"`) kayan pencereyle eşleşebilir (`test_kitaplik` final genelleme gözlemi). (3) Aşağıdan-yukarı basılı nadir dikey ciltler için tek geçiş `+90°` CCW kullanılır (2× VLM maliyeti oluşturmamak için).

#### O14 *(KAPANDI)*: Referanssız tek kayıtlı kitap rastgele `book` kutusunu sahiplenmiyor
- **Dosya / Satır:** `backend/app/worker/pipeline.py:158-160` (`_prepare_catalog`), `backend/tests/test_pipeline_guards.py`, `backend/tests/test_video.py`
- **Durum:** Referansı olmayan kitaplar (`book_ids`) `no_ref` (`2b`) yolundan çıkarıldı; yalnızca referans fotoğrafı (DINOv2), yığın üyesi (`stacks`) veya yerel VLM sırt OCR'ı (`_read_book_spines`) ile tanınırlar (+7 regresyon testi, `480 passed`).

#### O15 *(KAPANDI — `bc4762e`)*: DINOv2 gömmesinde uzun-ince eşyalar için gri kare dolgu (`pad_square`)
- **Dosya / Satır:** `backend/app/worker/vision.py:36-42, 119-120`, `backend/tests/test_embed_preprocess.py`
- **Durum:** 8 geliştirme eşya seti (`1454` gerçek negatif kutu) A/B kıyaslamasında doğrudan `224×224` ezmenin yatay/dikey açıları bozduğu (`F1 0,684`), nötr gri `ImageOps.pad` + standart DINOv2 işlemcisinin (`pad_square`) ise tüm setlerde açık ara kazandığı (`TP 14/23 → 18/23`, `F1 0,718 → 0,800`) kanıtlandı. Codex CLI ile uygulandı (`487 passed, -W error`), canlı DB referansları yeniden gömüldü ve 4K oda videosunda siyah Stanley termos **`0,5237 → 0,2849`** ile canlı yakalandı (`obs_id=37`, `41,24 sn`).

#### O19 *(KAPANDI — `d90ea65`)*: `video.select_keyframes` 90. yüzdelik netlik referansı ile tek-kare uç değer koruması
- **Dosya / Satır:** `backend/app/worker/video.py:49-53` (`select_keyframes`), `backend/tests/test_video.py:62-75`
- **Durum:** En az 5 karede `np.percentile(scores, 90)` (0 veya `<5` karede `max` yedeği) uygulanıp test edildi (`609 passed`). Canlı `20261221_112008.mp4` tekrar testinde (`obs 40 → obs 41`) eşik `362,5 → 172,0`'a indi, seçilen kare sayısı `7 → 10`'a çıktı ve `7,0 sn` (`idx=14`, `sharp=351,2`, masada siyah termos) başarıyla seçildi; gerçek hareket bulanıklığı olan kareler (`13,8–165,7`) elenmeye devam etti.

#### O18 *(KAPANDI — `d90ea65`)*: `embed_reference` yakın çekim `imgsz=640` önceliği ve merkez/alan puanlı kutu seçimi
- **Dosya / Satır:** `backend/app/worker/vision.py:124-139` (`select_reference_box`), `backend/app/worker/pipeline.py:52-89` (`embed_reference`), `backend/tests/test_embed_preprocess.py`, `backend/tests/test_vram_guard.py`
- **Durum:** 9 canlı referans fotoğrafının tamamı yeni kuralla yeniden gömüldü (`22,10 sn`): cüzdan (`ref 3, 4` `delta=0,14 / 0,33`), açık laptop (`ref 5` `delta=0,28`) ve kenar nesnesi kırpılmış kapalı laptop (`ref 8, 9` `delta=0,83 / 0,68`) temizlendi. Canlı `20261221_111940.mp4` gündüz videosunda (`obs 39 → obs 42`) daha önce `0,3666` ile kaçan siyah termos **`0,3375`** ile canlı yakalandı; oda arkadaşının laptopu (`>0,55`) ve cüzdanı (`0,56–0,60`) 0 YP ile reddedildi.

#### O12. Karma eşya senaryosunda (aynı istemde 1 referanslı + 1 referanssız eşya) eşik kaçırma riski
- **Dosya / Satır:** `backend/app/worker/pipeline.py:193-216`

---

### DÜŞÜK

- **D14 *(Bilinen geometri sınırı — 3 tarafı kapalı kutu-komodin)*:** `data/deneme_tek/komodin.jpg` gibi 3 tarafı yüksek dikey ahşap duvarlarla çevrili kutu yüzeylerde YOLOE'nin en güvenli tespiti sağ yan dikey panel (`ax=+1.18, by=+0.23`), arka/sol duvar tespitlerinde ise açık kalan yatay tabla eşyalar yüzünden maskenin yalnızca `%8–9`'u. Özel bir `side_panel` (`|ax| > 3·by`) kuralı 1. turda denendi ancak geniş odadaki yan-çapraz gerçek masalarda regresyon yarattığı için bilinçli olarak kaldırıldı.
- **D12 *(KAPANDI)*:** `visroom-worker-1` içindeki `pillow-heif`, `faster-whisper 1.2.1` ve `nvidia-cublas-cu12` paketleri `visroom-worker:latest` imajına kalıcı kaydedildi (`docker compose up -d` sonrası korunduğu doğrulandı).
- **D13 *(Gözlem)*:** Aynı odada hem çalışma masası hem komodin ayrı takip edilecekse `Anchor.embedding` (çapa referans fotoğrafı) desteği faydalı olur.
- **D16 *(KAPANDI)*:** `web/index.html:242-251` `uploadVideo()` polling döngüsü 450 deneme (15 dk) ile sınırlandı ve zaman aşımı hata mesajı eklendi.
- **D17 *(KAPANDI — `7796df6`)*:** `vlm._chat` hatalarında anahtar/yanıt gövdesi sızdırmadan yalnızca hata sınıfı ve varsa HTTP durum kodu `log.warning` ile yazılır.
- **D4, D9:** Önceki küçük notlar geçerli (`kesfet`/`degerlendir_esya` `gpu_lock` almıyor; `ItemReference` hata durumu alanı yok). **`D10` (`c2f169b`) KAPANDI.**
- **Depo notu:** `main` `https://github.com/ahmetaydogn/visroom.git` (`origin/main`) ile senkron; Görev 6.1–6.4 pushlandı. Yalnızca 2 kamuya açık örnek görsel (`docs/images/`) repoda; `.env`, `CLOUD_API_KEY`, `data/` ve kişisel fotoğraflar kesinlikle Git dışında.

---

## 3. Mimari ve Belge Uyum Kontrolü

- `README.md`, `CLAUDE.md`, `AGENTS.md`, `.env.example`, `backend/alembic/`, `backend/Dockerfile`, `docker-compose.yml`, `web/index.html` ve backend kodu tamamen uyumlu (`AGENTS.md`/`CLAUDE.md` gövde eşitliği `PARITY_OK`, `web/index.html` 0 `innerHTML`).
- Tüm güvenlik (HTTPS zorunluluğu, API anahtarı gizleme, `OLLAMA_URL` yerel kilidi, `resolve_media_path` dizin/bağlantı sınırı, ham dosya yollarını API'de gizleme), dokunulmamış 5 test seti (`test1..test_kitaplik`) ve 8 GB VRAM ardışık yükleme kuralları korundu.

---

## 4. Test ve Ölçüm Sonuçları (Görev 6.3 sonrası)

- **Birim / API testleri (`backend/.venv/Scripts/python.exe -m pytest -q -W error`):** **`682 passed` (+6 göç, +22 görsel kanıt/medya, +21 medya saklama testi; 0 hata, 0 atlanan, 0 uyarı, `28,35 sn`).**
- **Canlı Docker doğrulaması:** `0001_initial → 0002_sighting_evidence (head)` sıfır veri kaybı (43 gözlem, 90 görülme, 10 referans), `.heic` referans önizleme `200 image/jpeg` (`360×480`), `/ask` `evidences`, `app.medya_temizle --days 30 --dry-run` temiz.
- **Aşama 5 — Görev 5.5 Resmi `app.degerlendir` Ölçümü (`48af706`, 0 VLM, saf 3B geometri, Taban `--no-specialist` vs Canlı `H2 @ 0.30`):**
  - **`data/ornek`** *(4 foto, 13 eşya)*: **`13/13 (%100)` → `13/13 (%100)`** (`0` VLM, `10,5 sn`, 0 regresyon).
  - **`data/daginik_masalar`** *(10 foto, 50 eşya)*: Tespit `30/50 (%60)` → **`37/50 (%74, +7 defter)`** · 3B geometri `19/30 (%63)` → **`24/37 (%65, +5 doğru 3B 'on')`** · toplam 3B kapsama `19/50 (%38)` → **`24/50 (%48, +10 yüzde puan)`** · olası YP `39 → 40` (yalnız `+1`) · süre `22,1 → 22,8 sn` (`+70 ms/foto`).
  - **`data/masalar`** *(8 foto, 37 eşya)*: Tespit `30/37 (%81)` → **`32/37 (%86,5, +2 defter: masa3 0,45 on ✓, masa6 0,43)`** · 3B geometri `17/30 (%57)` → **`18/32 (%56)`** · toplam 3B kapsama `17/37 (%45,9)` → **`18/37 (%48,6, +2,7p)`** · olası YP `11 → 12` (`+1`) · süre `17,7 → 18,9 sn`.
- **5 Dokunulmamış Holdout Test Seti — Tek Seferlik Final Genelleme Karnesi (`48af706`, GÖRSELLERE BAKILMADI, AYAR YAPILMADI, YALNIZCA RAPOR):**
  - **`data/test1`** *(1. set — 8 foto, 25 eşya, `defter` etiketi yok; resmi `app.degerlendir`, 0 VLM)*: Taban `15/17 (%88), 8 bulunamadı, 6 YP, 12,4 sn` → **Canlı `H2 @ 0.30`: `15/17 (%88), 8 bulunamadı, 6 YP (+0 YP), 11,5 sn` (%0 regresyon, %0 ek YP!).**
  - **`data/test2`** *(2. set — 20 dokunulmamış masa fotosu)*: Çapa `20/20 → 20/20` · toplam tespit `298 → 306 (+8)` · **defter yakalanan foto `1/20 (%5) → 7/20 (%35, +30 yüzde puan / 7×)`** (`8,0 sn`).
  - **`data/test_coklu_aci`** *(3. set — 9 dokunulmamış çoklu-açı masa fotosu, 3 ayrı masa)*: Çapa `9/9 → 9/9` · toplam tespit `149 → 156 (+7)` · **defter yakalanan foto `0/9 (%0) → 6/9 (%67, +67 yüzde puan)`** (`4,7 sn`).
  - **`data/test_odalar`** *(4. set — 50 dokunulmamış geniş oda fotosu)*: Çapa `35/50 → 35/50` · toplam tespit `475 → 481 (+6)` · **defter yakalanan foto `0/50 → 3/50 (+3)`** (geniş odalarda aşırı tetikleme yok, `10,4 sn`).
  - **`data/test_kitaplik`** *(5. set — 20 dokunulmamış kitaplık fotosu)*: Çapa `20/20 → 20/20 (%100)` · toplam tespit `67 → 67` · ort. kapsama `0,690` (`2,2 sn`, kitaplık akışına `%0` etki).
- **Görsel Kutu Denetimi (Dürüstlük Notu):** `visroom-weak-ov-seg.pt` (`H1` 2. geçiş) görüntü-düzeyli `beklenen.json` puanını artırmasına rağmen görsel denetimde yanlış yerelleştirme (masa ayağı/telefon → mikrofon, küçük mavi kapak → kulaklık kutusu) yaptığı için `.env`'de kapalı tutuldu; yalnızca kutu ve maskesi gözle doğrulanan `visroom-notebook-seg.pt @ 0.30` etkinleştirildi.

- **Aşama 5 — Adım 4 SAM 2 Hibrit Eğitim & 4 Yönlü Kıyaslama (`data/egitim_f5/`, `yoloe-26s-seg.pt` korundu `sha256=48f24206bc86`, 32 değerlendirme fotosu ve 5 dokunulmamış test seti eğitimde HİÇ kullanılmadı):**
  - **SAM 2.1 Hibrit Veri:** 130 ham kullanılmamış dev foto (`daginik: 30`, `pc: 30`, `coklu: 38`, `oda: 20`, `igkitap: 12`; görsel denetimde yakalanan 10 `_kesif` dosyası ve `masks.xy` yatay köprü çizgileri `cv2.RETR_EXTERNAL + approxPolyDP` ile temizlendi) + LVIS v1 (`CC BY 4.0`) + COCO 2017 (`CC BY 4.0`). `H1`: 22 sınıf (`1.409` train / `238` val, pik **`3,73 GB`** VRAM, `9,9 dk`); `H2`: zayıf 6 sınıf + `291` zor negatif (`1.295` train / `230` val, pik **`3,60 GB`** VRAM, `21,6 dk`).
  - **32 Görülmemiş Geliştirme Fotosu Kıyaslaması (VLM'siz saf 3B geometri):**
    - **Taban (`yoloe-26s-seg`):** Tespit `93/127 (%73,2)` · 3B kapsama `60/127 (%47,2)` · `ornek 13/13` · YP `75` · açık-kelime `7/11 (%63,6)` · `notebook 1/12`, `mic 1/4`, `earbuds case 2/6`.
    - **`H1` (`@ conf=0,45`, tek model açık-kelimeli):** Tespit `104/127 (%81,9)` · `masalar` kapsama **`%59,5 (+16,3p)`**, `pc_setup` **`%51,8 (+7,4p)`**, `mic 4/4`, `earbuds case 5/6`, `laptop 10/12` (pilottaki gerileme kapandı), açık-kelime **`8/11 (%72,7)`**; ancak `ornek 3/13` (sehpa>masa) ve YP `160`.
    - **`H2` (Taban + Zayıf-6 Uzman `@ 0,25`):** Tespit **`103/127 (%81,1)`** · 3B kapsama **`67/127 (%52,8, +5,6p)`** · `ornek` **`13/13 (%100)`** · `notebook` **`11/12 (%92, +84p)`** (`3B_on %8 → %67`) · YP neredeyse sabit **`79 (+4)`** · sıfır unutma.
    - **`H2+` (Taban + `H2[notebook@0,25]` + `H1[mic, earbuds case @ 0,50]`):** Tespit **`109/127 (%85,8, +12,6p)`** · 3B kapsama **`70/127 (%55,1, +7,9p)`** · `ornek` **`13/13 (%100)`** · `masalar` **`%56,8 (+13,6p)`** · `daginik` **`%48,0 (+10,0p)`** · `notebook` **`11/12 (%92)`**, `microphone` **`4/4 (%100)`**, `earbuds case` **`5/6 (%83, 3B_on %67)`** · tüm güçlü sınıflar, açık-kelime (`7/11`) ve kitaplık (`23/24`) **%0 gerileme** · YP `92` · süre `61,2 sn`.

- **Aşama 5 Dış-Veri Pilot Eğitim & 3 Yönlü Kıyaslama (`data/egitim_f5/`, `yoloe-26s-seg.pt` korundu `sha256=48f24206bc86`, 5 dokunulmamış sete dokunulmadı):**
  - **Pilot veri seti:** LVIS v1 (`CC BY 4.0`) + COCO 2017 exhaustive (`CC BY 4.0`), `1.049` train (`14.091` maske) + `218` val (`2.500` maske), `18` sınıf (`earbuds case` üç dış sette de yok, Open Images V7'de `Headphones/Microphone/Desk/Bookcase` maskesiz).
  - **RTX 4060 8 GB VRAM:** `YOLOESegTrainer` pik **`4,27 GB`** (`16,8 dk`, `is_fused=False`), `YOLOEPESegTrainer` pik **`4,35 GB`** (`22,5 dk`, `is_fused=True`).
  - **Ana bulgular (VLM'siz saf 3B geometri):**
    - `pilot_openvocab`: Açık-kelime yeni istemler **`7/11 → 8/11 (%72,7)`** ile korundu; `microphone 1/4 → 4/4 (%100)`, `earbuds case (ayrı) 2/6 → 3/6 (%50)`, `oda1` oyun kolu `0,081 → 0,718`, `book/cup %100`. **Ancak** 18 sınıflı eğitimde logit/güven şişmesi (`0,98–0,998`) olası YP'yi `74 → 169`'a çıkardı, `laptop (10/12→6/12)` ve eğitim dışı `tablet (7/8→2/8)`/`pencil case (6/7→4/7)` geriledi, `ornek`'te küçük sehpa `0,990` ile ana masayı (`0,988`) geçti (`0/13`).
    - `pilot_linearprobe`: `notebook` **`1/12 (%8) → 7/12 (%58, +50p)`** sıçradı, ancak kapalı-sınıf (`acik-kelime 0/11`) ve üstten masa maskeleri çöktü (`masalar 1/8`, `daginik 1/10`).
  - **Sonuç:** Pilot eğitimler canlı sisteme ALINMADI; hibrit aşamaya (SAM 2 + kendi ~100–120 dev fotomuz) geçmeden önce logit şişmesi ve alan uyuşmazlığı için kullanıcıya 2 somut mimari seçenek (`H1` düzeltilmiş açık-kelimeli vs `H2` taban + zayıf-5-sınıf uzman çift-geçiş) sunuldu.

- **Birim / API testleri (`backend/.venv/Scripts/python.exe -m pytest -q -W error`):** **`609 passed` (+8 yeni `O18`/`O19` testi, 0 hata, 0 atlanan, 0 uyarı, `18,80 sn`).**
- **21.12.2026 `O18 + O19` Sonrası Canlı Gündüz Video Tekrar Testleri (`d90ea65`, `obs_id=41, 42`, `VLM_MISSING_ITEMS_ENABLED=true`, DeepSeek-V4.1-Flash):**
  - **`20261221_111940.mp4` (`obs 39 → obs 42`, `39,07 sn`, `8 → 10` kare):** Daha önce `0,3666` ile kaçan siyah Stanley termos, yeni tam-boy `ref=1` kırpmasıyla **`match_distance=0,3375`** (`conf=0,662`) ile canlı olarak **`çalışma masası:on`** kaydedildi; `kulaklık` (`2/10`) korundu; oda arkadaşının cüzdanı (`0,5577–0,6022`) ve laptopu (`>0,55`) 0 YP ile reddedildi.
  - **`20261221_112008.mp4` (`obs 40 → obs 41 → obs 43`, `40,18 sn`, `7 → 10` kare):** `p90` eşiğiyle (`cutoff 362,5 → 172,0`) `7,0 sn` (`idx=14`) karesi başarıyla seçildi. Sadece gece/ön-yüz referanslarıyla (`ref=1, 2`) logosuz arka yüz `0,3797` ile sınırda kalırken, tamamen ayrı gündüz videosu `111940.mp4` (`idx=29`) termos kırpımının 3. referans (`ref=10`, **111/111 negatif kutuda `0` YP**, en yakın yabancı şişe `0,5152`) olarak eklenmesiyle canlı **`obs_id=43`**'te siyah termos **`match_distance=0,1942`** (`conf=0,806`, **`çalışma masası:on`**) ve `kulaklık` (`3/10`) sıfır YP ile yakalandı. Böylece **3/3 gerçek 4K oda videosunun tamamında** (`002350`, `111940`, `112008`) termos ve kulaklık yakalandı.
  - **Canlı `POST /ask`:** `1,41–1,61 sn` (0 GB VRAM) → `"Termosun en son bugün 14:34'te çalışma masasının üstünde görüldü."`

- **21.12.2026 Canlı 3× 4K Oda Videosu Demosu (`06d65f0`, `VLM_MISSING_ITEMS_ENABLED=true`, DeepSeek-V4.1-Flash, `obs_id=38, 39, 40`):**
  - 3 video (`20261220_002350.mp4` 15,4 sn, `20261221_111940.mp4` 16,4 sn, `20261221_112008.mp4` 17,7 sn — toplam 168 MB) toplam **2 dk 7 sn** (`37,7–47,6 sn/video`, `0` hata, `0` OOM) içinde işlendi.
  - **Eksik-eşya taraması (`vlm_missing`):** YOLOE'nin önceki testlerde hiç göremediği `kulaklık`, 3 videonun 3'ünde de (`1/8`, `2/8`, `3/7`) **`çalışma masası:on`** olarak doğru yakalandı.
  - **Sıfır yanlış pozitif (kişisel eşya koruması):** Oda arkadaşının laptopu (`0,4383 > 0,35`), siyah cüzdanı (`0,5713 / 0,6053 > 0,35`), 10+ su/deterjan şişesi (`0,66–0,91`) ve kitapların tamamı doğru reddedildi.
  - **Siyah Stanley termos:** `obs 38`'de `0,2849` ile yakalandı; `obs 39` gündüz uzak açıda `0,3666` ile `0,35` eşiğini `0,016` farkla kaçırdı (gündüz açısından 1 ek referans yeterli).
  - **Yeni `komodin` çapası:** Gündüz videosunda (`obs 39`) `nightstand (0,74)` ve `dresser (0,70)` ile güçlü yakalandı.
  - **Yakalanan referans kırpma sorunu (`O18`):** Cüzdan referanslarında `imgsz=1280` `0` tespit verip tam fotoğrafı gömdü (`imgsz=640` `0,54–0,56` ile yakalıyor); kapalı laptop referanslarında kenardaki cüzdan/tablet kırpıldı.
  - **Canlı `POST /ask`:** `0,64–0,98 sn` — `"Termosum nerede?"`, `"Kulaklığım nerede?"`, `"Cüzdanım nerede?"`, `"Laptopum nerede?"`, `"Nutuk nerede?"` eksiksiz yanıtlandı.

- **Birim / API testleri (`06d65f0`):** **`601 passed` (+42 yeni `test_vlm_missing.py` testi).**
- **Görev 4.5 — Seçmeli VLM Eksik-Eşya Taraması (`--vlm --vlm-missing`) 28 Fotoğraf A/B Doğrulaması (`DeepSeek-V4.1-Flash` vs Yerel `Qwen3-VL 4B`, toplam 102 beklenen eşya):**
  - `data/daginik_masalar` *(10 foto, 50 eşya, 8 eksik-eşya çağrısı)*: Önceki `26/50 (%52)` → **DeepSeek `36/50 (%72)`** (`+10` kurtarma, **`0` yanlış `on`**, **`2` olası YP**, `82,7 sn`) vs Yerel 4B `40/50 (%80)` (`+14` kurtarma, `0` yanlış `on`, **`15` olası YP**, `109,6 sn`).
  - `data/pc_setup` *(10 foto, 27 eşya, 7 eksik-eşya çağrısı)*: Önceki `13/27 (%48)` → **DeepSeek `15/27 (%56)`** (`+2` `2/2` mikrofon, **`0` yanlış `on`**, **`3` olası YP**, `56,3 sn`) vs Yerel 4B `15/27 (%56)` (`+2` mikrofon, `0` yanlış `on`, **`5` olası YP**, `71,9 sn`).
  - `data/test1` *(1. dokunulmamış set — 8 foto, 25 eşya, 5 eksik-eşya çağrısı, ayar yapmadan final rapor)*: Önceki `15/17 (%88)` / kapsama `15/25 (%60)` → **DeepSeek `18/20 (%90)` / kapsama `18/25 (%72)`** (`+3` mikrofon, **`0` yanlış `on`**, **`1` olası YP**, `46,6 sn`) vs Yerel 4B `19/22 (%86)` / kapsama `19/25 (%76)` (`+4` mikrofon, **`1` yanlış `on` (`yastık`)**, `0` YP, `29,7 sn`).
  - **28 Fotoğraf Toplamı:** Önceki `54/102 (%53)` → **DeepSeek `69/102 (%68, +15 eşya, 0 yanlış on, 6 olası YP)`** vs Yerel 4B `74/102 (%73, 1 yanlış on, 20 olası YP — 3,3× daha fazla YP)`.
- **Canlı Resmi DeepSeek API (`https://api.deepseek.com/v1`, `deepseek-flash`, `CLOUD_REASONING_EFFORT=none`) Doğrulaması ve A/B Kıyaslaması:**
  - **Canlı `POST /ask` (LLM):** `0,59–1,37 sn` (0 GB GPU VRAM, `gpu_lock` almaz) → `"Nutuk kitaplığın alttan 2. rafında."`, `"Termosun çalışma masasının üstünde..."`, `"Cüzdanın en son bugün 01:17'de çalışma masasının üstünde görülmüş."`
  - **Organik Ev Kitaplığı (`data/kitaplik_ev` — 3 foto, 18 başlık + 5 çeldirici):**
    - Yerel `Qwen3-VL 4B`: `TP 12 / FP 2 / FN 27` · kesinlik `0,857` · raf `%85,7` · **`F1 0,453`** · `0` halüsinasyon (`ev_yakin`: `TP 7 / FP 1`)
    - **Bulut `DeepSeek-V4.1-Flash` (`deepseek-flash`):** **`TP 14 / FP 1 / FN 25` · kesinlik `0,933 (+7,6p)` · raf `%93,3 (+7,6p)` · `F1 0,519 (+6,6p)` · `0` halüsinasyon · ort. VLM `1,80 sn`** (`ev_yakin`: **`TP 10 / FP 0 / FN 3`**, raf `%100`!)
  - **Masa Yakın Çekimleri (`data/masalar --vlm` — `masa2` temizlendikten sonraki 8 masa, 30 etiketli eşya, 13 VLM adayı):**
    - Yerel `Qwen3-VL 4B`: `25/30 (%83)` · VLM adaylarında `8/8 (%100)` · ort. VLM `3,0 sn` (ilk soğuk yükleme `26,0 sn`), toplam `68,7 sn`
    - **Bulut `DeepSeek-V4.1-Flash` (`deepseek-flash`):** **`25/30 (%83)` · VLM adaylarında `8/8 (%100)` · ort. VLM `1,5 sn` (2× hızlı, soğuk yükleme yok), toplam `53,1 sn`**
- **8 Geliştirme Eşya Seti DINOv2 A/B Ölçümü (`1454` gerçek negatif kutu, dokunulmamış 5 test setine dokunulmadan):**
  - `pad_square`: **`TP 18/23, FP 4/1454, F1 0,800`** (eski `center_crop`: `TP 14/23, FP 2/1454, F1 0,718`; `RESIZE224`: `0,684`).
- **Canlı RTX 4060 GPU Gerçek 4K Oda Videosu Doğrulaması (`bc4762e`, `obs_id=37`, `data/videolar/20261220_002350.mp4`, `52,18 MB`, `15,36 sn`, HEVC 4K `-90°`):**
  - GPU iş süresi **`41,24 sn`** (`status=done`, `0` hata, `0` OOM, `0` yanlış kitap).
  - Kaydedilen konumlar: **`cüzdan` → `çalışma masası:on`** (`4/8` kare, `0,607`) ve **`termos` (siyah Stanley) → `çalışma masası:on`** (`match_distance=0,2849`, `1/8` kare, `conf=0,715`; `kare_04` komodine çok tepeden baktığı için çekmeceler kadraj dışında kalıp `desk` seçildi; `kare_05`'te yeni `komodin` çapası `dresser` ile çalışıyor).
  - Çelişki koruması: iki farklı `laptop` (oda arkadaşı masada `1` oy vs kullanıcı yatakta VLM `True` `1` oy) eşit oy çelişkisiyle doğru biçimde elendi.
  - Canlı `POST /ask`: `"Termosum nerede?"` → `"Termosun masanın üstünde."`, `"Cüzdanım nerede?"` → `"Cüzdanın ... çalışma masasının üstünde."`
- **Canlı RTX 4060 GPU Kontrollü Video Doğrulaması (`41ae537`, 10 sn 549 KB MP4 — `oda1..4.webp` + `gblur=18` + sabit tekrar):**
  - 20 aday kareden bulanık ve tekrarlılar elenip **4 net benzersiz kare** seçildi; **75,83 sn**'de `status=done`.
  - Her eşya tam 1 konsensüs kaydıyla doğru konumlandı: `kulaklık` (`3/4 kare`), `oyun kumandası` (`2/4 kare`), `cüzdan` (`4/4 kare`), `laptop` (`4/4 kare`) → `çalışma masası üstünde` (tekrarlı sayma = `0`).
- **Görsel regresyon doğrulaması (Docker GPU — `41ae537`):**
  - `data/ornek`: **13/13 (%100)**, 0 VLM (19,7 sn, sıfır regresyon)
  - `data/test1` *(1. dokunulmamış set)*: **15/17 (%88)**, 0 VLM (17,3 sn, sıfır regresyon)
- **Canlı RTX 4060 CUDA Ses Doğrulaması (`cf10b18`, ses yoluna dokunulmadı):**
  - `faster-whisper medium` (`cuda`, `int8_float16`, `local_files_only=True`): transkripsiyon **`0,53–0,94 sn/kayıt`**.
  - `POST /voice/note` (`tr_raf.wav`): **`200 OK` (8,78 sn)** → `"Nutuk kitabını kitaplığın alttan ikinci rafına koydum."` → `Nutuk`, `kitaplık`, `inside`, `shelf_level=2`, `ObservationSource.voice`.
  - `POST /voice/ask` (`tr_soru.wav`): **`200 OK`** → `"termosum nerde."` → `"Termosun çalışma masasının üstünde."`
  - `POST /ask` (`"Nutuk nerede?"`): **`200 OK`** → `"Nutuk kitaplıkta, alttan 2. rafta."`
  - Geçici ses dosyaları (`/data/media/voice`): **`[]` (tamamen silindi)**.
- **Görsel doğruluk ve hız ölçümleri (Docker GPU — `3b75b6a`, ses değişikliği görsel yollara dokunmadı):**
  - `data/kitaplik_ev` *(3 organik ev kitaplığı, 18 başlık + 5 çeldirici — Başlangıç → 2.7 → 2.8)*:
    - Başlangıç (`788e5f1`): `TP 4 / FP 9 / FN 35` · `kesinlik 0.308` · `F1 0.154` · **6 halüsinasyon** · 2/3 bölge
    - Görev 2.7 (`7e203df`): `TP 6 / FP 4 / FN 33` · `kesinlik 0.600` · `F1 0.245` · **`0 halüsinasyon`** · 3/3 bölge
    - **Görev 2.8 (`3b75b6a`):** **`TP 12 / FP 2 / FN 27` · `kesinlik 0.857` · `F1 0.453` · `0 halüsinasyon` · `raf doğruluğu %85,7`** (`ev_yakin`: `TP 7 / FP 1`, `%87,5`; `ev_orta`: `TP 4 / FP 1`, `%80`; `ev_uzak`: `TP 1 / FP 0`, `%100`)
  - `data/kitaplik_deneme` *(7 gerçek foto, 20 kırpma)*: **`TP 7 / FP 0 / FN 3` (`kesinlik 1.000`, `duyarlılık 0.700`, `F1 0.824`, `0 halüsinasyon`, ort. `1,74 sn/kırpma`)**
  - `data/test_kitaplik` *(5. dokunulmamış set — 20 foto, 3 gönderi, 60 şerit)*: **Tespit `20/20 (%100)`, ort. kapsama `0,30 → 0,76` (2,5×), 17 birleştirme, 3 `640` yedeği, 32/60 otomatik 90° döndürme, 53/60 şeritte başlık okundu (1020 ham başlık)**
  - `data/ornek`: **13/13 (%100)**, 0 VLM (16,2 sn, sıfır regresyon)
  - `data/test1` *(1. dokunulmamış set)*: **15/17 (%88)**, 0 VLM (20,3 sn, sıfır regresyon)
  - `data/masalar --vlm`: **27/32 (%84)**, `data/daginik_masalar --vlm`: **26/30 (%87)**, `data/pc_setup --vlm`: **13/21 (%62)**
  - `data/benim_esyam/stanley_termos` *(DINOv2)*: **6/6 TP, 0/131 FP (`F1 = 1.00`)**, canlı `/ask` doğrulandı.
