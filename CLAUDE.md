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
  `SETUP_NOTE_ENABLED=false` varsayılandır. Açık onayla etkinleştirilip not yazılırsa veya videodaki konuşma seçilirse
  öneri onayından önce not metni, konuşmanın yazısı, küçültülmüş tam kareler ve yakın kesitler ana bulut hizmetine gider. Denetim açıksa bulunan
  kesitler eşya hizmetine gider. Ayrı eşya hizmeti açıksa bulunamayan nesnenin tarifi ve küçültülmüş tam kareler ona da gider.
  `TWIN_ANCHORS_ENABLED=false` açıkken aynı türden iki mobilyası olan odanın taramasında mobilyaların saklanan kareleri ve taranan kareler küçültülmüş olarak ana bulut hizmetine gider.
  `VLM_LOCAL_FALLBACK_ENABLED=false` açıkken her tarama başında ana hizmete kullanıcı verisi içermeyen kısa bir deneme isteği gider.
  Yanıt gelmezse taramanın tamamı yerel modelle yapılır ve gözlem `local_fallback=true` olur.
  Yüklerken "Güçlü yerel model" seçilirse tarama buluta hiç gitmez, `VLM_LARGE_MODEL` ile yerelde yapılır (`large_local_model=true`).
  `SURFACE_CHECK_ENABLED=false` açıkken yeri bulunamayan eşyanın işaretli fotoğrafı "yerde mi, duvar rafında mı" diye bulut hizmetine gider. Ayrı eşya hizmeti açıksa önce ona, gerekirse ana hizmete de gönderilir.
  Eksik eşya taraması açıksa bulut VLM'e küçültülmüş tam görüntü
  ile eşya ve çapa istemleri de gönderilir. Referansla arama açıksa eşya türü, referans fotoğraflarından
  kesitler, küçültülmüş tam görüntü ve aday kesiti gönderilir. Yerel tespitte eşya bulunamazsa kaydedilen
  kesit referans fotoğrafının tamamını kapsar. Ayrı hizmet açıksa kurulum kesitleri, eşya görselleri ve istemleri ona,
  yedek sorular ve kitap verileri ana hizmete gider. Ses kaydı ve video dosyası yerelde kalır.
- **GPU: RTX 4060, 8 GB VRAM.** Modeller aynı anda bellekte tutulmaz: tek GPU worker işleri sırayla yapar,
  aşama aşama boşaltır (taban tespit → `unload_detector()` → gerekiyorsa sırayla H2+ dedektörleri
  → derinlik → `unload_depth()` → gömme → `Vision.unload()`). Yerel ikiz mobilya soruları derinlikten önce sorulur ve ardından Ollama boşaltılır,
  Ollama `OLLAMA_KEEP_ALIVE=2m` ile modeli boşaltır. `backend/app/gpulock.py`: worker işleri ve yerel `/ask`
  Redis kilidi `visroom:gpu_lock` altında çalışır; worker başlamadan Ollama'nın `/api/ps`'ine bakar, yalnızca
  yüklü model varsa `keep_alive: 0` ile boşaltır. Redis yoksa uyarıyla kilitsiz devam eder.
  Yerel `/ask` kilidi `gpu_lock(required=True)` ile en çok 10 sn bekler. `GpuBusyError` gelirse LLM çağrılmaz,
  yanıt doğrudan olgulardan hazırlanır. Dolu GPU'ya ikinci bir model yüklenmez.
  Yeni model eklerken VRAM bütçesini hesapla: YOLOE-26s ~1 GB, DINOv2-small + Depth-Anything-small ~1 GB,
  Whisper (`faster-whisper medium`, CUDA `int8_float16`) ~2 GB, yerel LLM (3-4B Q4) ~3 GB,
  yerel VLM (`qwen3-vl:4b-instruct`) ~3,5 GB, `qwen3-vl:8b-instruct` ~6,5 GB (%14'ü işlemcide). Toplam 8 GB'ı aşar, sığmasının tek yolu sırayla yükleyip boşaltmaktır.
- **Ağ:** docker-compose'daki yayımlanan portlar `127.0.0.1`'e bağlı (şifresiz Postgres yerel ağa açılmasın).
  Redis'in host portu HİÇ yok: api/worker iç ağdan `redis:6379` kullanır (WSL `wslrelay` 6379 çakışması da biter);
  hata ayıklama `docker compose exec redis redis-cli`. `OLLAMA_URL` yalnızca yerel host kabul eder, telemetri kapalı.
  API `TrustedHostMiddleware` ile yalnızca `localhost` ve `127.0.0.1` için yanıt verir (DNS rebinding koruması).
  `CrossSiteGuardMiddleware`, GET/HEAD/OPTIONS dışındaki isteklerde yabancı `Origin` veya
  `Sec-Fetch-Site: cross-site` görürse 403 döner. Bu yüzden veri değiştiren bir ucu GET yapma.
  Ollama'ya giden her `httpx.Client` `trust_env=False` ile açılır: ortamdaki `HTTP_PROXY` soruyu veya fotoğrafı
  dışarı yönlendirmesin.
- Önce web, sonra mobil. Python ağırlıklı.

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
- **`AGENTS.md` en çok 28.000 bayt olabilir:** Codex ilk 32 KB'tan sonrasını okumaz. Ayrıntıyı `docs/` altındaki konu belgesine yaz, buraya yalnızca her işte geçerli kuralı ekle.
- Aşama bitince README.md içindeki "Yol haritası" bölümünde işaretle.

## Yapı
Ayrıntılar `docs/` altındadır. **Bir dosyaya dokunmadan önce tablodaki belgeyi oku:** ölçülmüş eşikler, denenip
elenen fikirler ve sessizce bozulan kurallar orada yazar.

| Dokunacağın yer | Önce oku |
| --- | --- |
| `main.py`, `schemas.py`, `ui_reads.py`, `removal.py`, `models.py`, `db.py`, `alembic/`, `jobs.py` | `docs/api.md` |
| `textmatch.py`, `whereabouts.py`, `llm.py`, `media.py`, `medya_temizle.py`, `observation_books.py` | `docs/api.md` |
| `spatial.py`, `reference_files.py`, `worker/pipeline.py`, `worker/vision.py`, `worker/matching.py`, `worker/twins.py`, `worker/photo_search.py` | `docs/gorus.md` |
| `worker/video.py`, `worker/speech.py`, `degerlendir*.py`, `kesfet.py` | `docs/gorus.md` |
| `worker/vlm.py`, `worker/spine_ocr.py`, `cloud_ai.py`, `book_candidates.py`, bulut ayarları | `docs/bulut.md` |
| `worker/discovery.py`, `worker/notes.py`, `drafts.py`, `room_setup.py`, `kinds.py`, `web/assets/setup.js` | `docs/kurulum.md` |
| `web/` altındaki diğer dosyalar | `docs/arayuz.md` |
| `README.md` (kısa tanıtım), ölçüm sonuçları, görev listesi | `docs/ayrintilar.md` |

Python dosyaları `backend/app/` altındadır. API (`main.py`) dosyayı kaydeder ve işi Redis kuyruğuna koyar,
tek GPU worker (`worker/`) sırayla işler, sonuçlar PostgreSQL'e yazılır, `web/` derlemesiz ES modülleriyle gösterir.

Her işte geçerli olanlar:
- **Yazma:** Konum veya ilişki belirsizse kayıt oluşturma. Elle bildirim, sesli not, eşya ve yığın eklerken verilen
  konum aynı `main._manual_sighting` yolundan geçer. Kurulum taslağı onaylanmadan veritabanına yazma.
- **Silme:** Tek commit kullan, dosyaları commit sonrası kaldır. Yolları `resolve_media_path` ile doğrula,
  başka kaydın kullandığı dosyayı koru.
- **Şema:** Değişiklik için `backend/alembic/versions/` altında yeni göç yaz. Göçte veya `env.py` içinde ara commit yapma.
- **Worker:** RQ her işi ayrı süreçte çalıştırır, modül düzeyindeki önbellek sonraki işe taşınmaz.
  `JobTimeoutException` yakalanıp yutulmaz. Oturum ve ORM nesneleri ana iş parçacığında kalır.
- **API:** Videoyu çözmez, model yüklemez. `/status` ve hatalar anahtar, adres veya yerel yol döndürmez.
- **Bulut:** Bütün VLM çağrıları ortak süre bütçesini paylaşır. `worker/vlm.py` ve `book_candidates.py` içindeki
  istemler ölçülmüştür, ölçmeden değiştirme. Referansla aramada bulunan kutuyu her zaman ana model onaylar.
- **Türler:** `kinds.py` ve `places.js` içindeki ad, tespit istemi ve çizim türü eş kalır.
- **Arayüz:** Derleme, CDN, satır içi betik ve `innerHTML` yok. Sunucu metnini `textContent` ile yaz.

## Komutlar
GPU'suz tam test çalıştırması `backend` içinde `python -m pytest -q -W error -p no:cacheprovider` ile **2415 passed, 1 skipped**
(atlanan test OpenCV ister, worker kabında çalışır).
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
