# Visroom

[![Testler](https://github.com/ahmetaydogn/visroom/actions/workflows/test.yml/badge.svg)](https://github.com/ahmetaydogn/visroom/actions/workflows/test.yml)

> **In English:** Visroom finds your belongings in photos and videos of your room, remembers where it saw them, and answers questions such as "Where is my thermos?" in Turkish. It runs locally on an 8 GB GPU by default.

Visroom, oda fotoğraflarından ve videolarından eşyaları tanır, konumlarını kaydeder ve “Termosum nerede?” gibi soruları Türkçe yanıtlar. Bir eşyanın **en son** ve **en sık** nerede görüldüğünü kayıt geçmişinden bulur.

**Varsayılan olarak tüm işlemler yereldir.** Bulut modelleri yalnızca sen açarsan kullanılır.

![Dağınık masada defter tespiti, önce ve sonra](docs/images/h2_once_sonra_daginik21.jpg)

*Solda temel dedektör, sağda defterlere özel ek modelle birlikte sonuç.*

## Neler yapar

- **Oda kurar:** Fotoğraf veya videodan mobilya ve eşya önerir, yalnızca onayladıklarını kaydeder.
- **Konum bulur:** Eşyayı masa, koltuk ve kitaplık gibi sabit mobilyalara göre tarif eder.
- **Senin eşyanı ayırt eder:** Referans fotoğraflarıyla senin termosunu benzerlerinden ayırır.
- **Kitap okur:** Kitap sırtlarını, raf katını ve yığındaki sırayı belirler.
- **Soru yanıtlar:** Yazılı veya sesli soruyu Türkçe yanıtlar, kanıt karesini gösterir.

## Nasıl çalışır

1. FastAPI fotoğrafı veya videoyu kaydeder ve işi Redis kuyruğuna ekler.
2. YOLOE mobilyaları ve eşyaları bulur, Depth Anything derinliği tahmin eder.
3. DINOv2, eşyayı referans fotoğraflarıyla karşılaştırır.
4. Geometri kuralları “üstünde”, “altında” ve “yanında” gibi ilişkileri belirler. Emin olunamazsa görsel dil modeline sorulur.
5. Konum PostgreSQL'e yazılır. Soru geldiğinde kayıtlar bulunur, dil modeli bunları Türkçe cümleye çevirir.

Modeller 8 GB belleğe birlikte sığmaz. Bu yüzden tek bir GPU işçisi onları sırayla yükleyip boşaltır.

| İşlev | Teknoloji |
| --- | --- |
| Web ve API | FastAPI, derleme gerektirmeyen JavaScript arayüzü |
| Veri ve kuyruk | PostgreSQL + pgvector, Redis/RQ |
| Görüntü | YOLOE-26s-seg, Depth Anything V2, DINOv2 |
| Dil ve görsel dil | Ollama üzerinde Qwen3 4B ve Qwen3-VL 4B |
| Ses | faster-whisper |

## Sonuçlar

| Ölçüm | Sonuç |
| --- | --- |
| Konum doğruluğu, ayar için hiç kullanılmamış set | Tespit edilen 17 eşyanın 15'i (%88) |
| Kitaplık tespiti, ayar için hiç kullanılmamış set | 20 fotoğrafın 20'si |
| Kişisel eşya eşleştirme, geliştirme setleri | F1 0,800 |
| Kitap sırtı okuma, yerel model | F1 0,453 (kesinlik 0,857) |

Setler küçük olduğu için sonuçlar başka odalarda değişebilir. İlk satır yalnızca tespit edilebilen eşyaları sayar: sette toplam 25 eşya var. Bütün ölçümler ve yöntemleri [ayrıntılı belgede](docs/ayrintilar.md#doğrulanmış-ölçümler).

## Çalıştırma

Docker Compose, NVIDIA sürücüsü ve [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) gerekir. Hedef donanım RTX 4060 (8 GB).

```bash
cp .env.example .env
docker compose up -d --build
docker compose exec ollama ollama pull qwen3:4b-instruct-2507-q4_K_M
docker compose exec ollama ollama pull qwen3-vl:4b-instruct
```

Arayüz `http://localhost:8000`, API belgeleri `http://localhost:8000/docs` adresinde açılır.

Testler GPU gerektirmez:

```bash
cd backend
pip install -e ".[dev]"
pytest
```

> [!WARNING]
> Veritabanını sıfırlamak için `docker compose down -v` kullanma, yaklaşık 10 GB'lık model önbelleğini de siler. Doğru yol [`scripts/deneme.py`](scripts/deneme.py) dosyasının başında yazıyor.

## Belgeler

- [Ayrıntılı belge](docs/ayrintilar.md): bütün özellikler, ayarlar, API örnekleri, ölçümler
- [API ve veri modeli](docs/api.md)
- [Görüntü, video ve ses işleme](docs/gorus.md)
- [Görsel model ve bulut](docs/bulut.md)
- [Fotoğraf veya videodan oda kurma](docs/kurulum.md)
- [Web arayüzü](docs/arayuz.md)

## Yol haritası

- [x] Temel sistem, konum kuralları ve ölçüm setleri
- [x] Kitap okuma ve görsel doğrulama
- [x] Sesli soru ve konum notu
- [x] Video tarama
- [x] Web arayüzü ve fotoğraftan oda kurma
- [ ] Mobil uygulama

Tamamlanan görevlerin tam listesi [ayrıntılı belgede](docs/ayrintilar.md#yol-haritası).
