FROM python:3.12-slim
# git: pyproject'teki git bağımlılıkları (ultralytics CLIP) için.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 ffmpeg git && rm -rf /var/lib/apt/lists/*
# ARG apt'den SONRA: böylece api ve worker yukarıdaki katmanı paylaşır (ARG önbellek anahtarına girer).
ARG EXTRAS=""
WORKDIR /srv

# 1) Ağır GPU paketleri, pyproject.toml KOPYALANMADAN ÖNCE ayrı katmanda kurulur. Katman yalnızca bu satırlar
#    değişince yenilenir: pyproject'e 5 MB'lık bir paket (ör. pillow-heif) eklemek torch + CUDA'yı (~3 GB) indirmez.
#    Sürümler sabit: ölçümlerin yapıldığı sürümler. Katman bir gün yeniden kurulursa torch kendiliğinden yükselmez.
#    Yükseltmek için sürümü burada değiştir; pyproject'in [vision] listesiyle uyumlu kalmalı.
#    api imajında EXTRAS boştur, bu adım atlanır.
RUN --mount=type=cache,target=/root/.cache/pip \
    case "$EXTRAS" in \
      *vision*) pip install \
        "torch==2.15.0" "torchvision==0.29.2" \
        "ultralytics==8.4.242" "transformers==5.27.1" \
        "clip @ git+https://github.com/ultralytics/CLIP.git" \
        pillow ;; \
    esac

# 2) Uygulama ve kalan küçük bağımlılıklar: pyproject.toml veya kod değişince yalnızca buradan sonrası çalışır.
#    only-if-needed: kurulu sürüm pyproject'in koşulunu karşılıyorsa pip ona dokunmaz (torch yükseltilmez).
COPY pyproject.toml .
COPY app ./app
COPY alembic.ini .
COPY alembic ./alembic
RUN --mount=type=cache,target=/root/.cache/pip pip install --upgrade-strategy only-if-needed ".${EXTRAS}"
