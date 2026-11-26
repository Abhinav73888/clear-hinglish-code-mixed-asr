# CPU image. For GPU, change the base to e.g. pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
# and drop the CPU-only torch index below.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY clear_asr ./clear_asr
COPY app.py pyproject.toml README.md ./
RUN pip install --no-cache-dir --no-deps .

# Non-root user; models are cached in /data (mount a volume to keep them between restarts)
RUN useradd -m -u 1000 app && mkdir -p /data && chown app /data
USER app
ENV HF_HOME=/data/hf \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    CLEAR_MODEL=openai/whisper-small \
    CLEAR_MAX_AUDIO_S=600
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/')"
CMD ["python", "app.py"]
