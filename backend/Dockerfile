FROM python:3.12-slim
# git: pyproject'teki git bağımlılıkları (ultralytics CLIP) için.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 ffmpeg git && rm -rf /var/lib/apt/lists/*
# ARG apt'den SONRA: böylece api ve worker yukarıdaki katmanı paylaşır (ARG önbellek anahtarına girer).
ARG EXTRAS=""
WORKDIR /srv
COPY pyproject.toml .
COPY app ./app
# pip önbelleği derlemeler arasında saklanır: torch (~3 GB) her seferinde yeniden inmez.
RUN --mount=type=cache,target=/root/.cache/pip pip install ".${EXTRAS}"
