FROM python:3.11-slim

# Build deps: ai4bharat-transliteration pulls fairseq/sacremoses etc., some of which
# build small native bits. git is sometimes needed by transitive pip installs.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) Install CPU-only torch FIRST from the PyTorch CPU index. This avoids the
#    multi-GB CUDA wheels and keeps the image far smaller. Pin torch here so the
#    requirements install below reuses this already-satisfied dependency.
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.2.2

# 2) Install the rest of the deps from PyPI. torch is already satisfied (step 1),
#    so pip will not pull a different (GPU) torch build.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# 3) Bake the IndicXlit model weights into the image at BUILD time so first
#    request is fast and the container needs no network at runtime. Weights are a
#    few hundred MB (gu+hi). XLIT_HOME tells ai4bharat where to cache them; we set
#    it explicitly so the cache lands in a known, baked-in path.
ENV XLIT_HOME=/app/.xlit_models
RUN python -c "import os; os.makedirs(os.environ['XLIT_HOME'], exist_ok=True); \
from ai4bharat.transliteration import XlitEngine; \
XlitEngine(['gu','hi'], beam_width=10, src_script_type='en'); \
print('IndicXlit gu+hi model cached at', os.environ['XLIT_HOME'])"

# App code last so code changes don't bust the heavy layers above.
COPY app/ ./app/

# Non-root user (mirrors medcard-render running as pwuser). Own the model cache.
RUN useradd --create-home --uid 10001 translit \
    && chown -R translit:translit /app
USER translit

ENV HOST=0.0.0.0 \
    PORT=8090
EXPOSE 8090

# Internal-only service; Coolify health-checks /healthz. Generous start period:
# loading the model into memory at boot takes a few seconds.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD curl -fsS "http://127.0.0.1:${PORT}/healthz" || exit 1

# Single loaded engine, FastAPI default concurrency. uvicorn honors HOST/PORT.
CMD ["sh", "-c", "uvicorn app.main:app --host \"$HOST\" --port \"$PORT\""]
