# Prebaked Runpod Serverless worker for Whisper large-v3-turbo (faster-whisper / CTranslate2 fp16).
# Same base as the other video-mv workers (cached base layers on Runpod hosts); torch is NOT used at
# runtime, only its bundled CUDA 12 cuBLAS + cuDNN 9 wheels, which CTranslate2 4.x needs.
# New layers: faster-whisper/ctranslate2/av (~0.15 GB) + baked model (~1.6 GB).
FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404

LABEL org.opencontainers.image.source="https://github.com/mazievu/video-mv-whisper-asr"
LABEL org.opencontainers.image.description="Prebaked Runpod Serverless worker for faster-whisper large-v3-turbo (model baked, no runtime pip/HF download)"

ENV PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    WHISPER_MODEL=large-v3-turbo \
    WHISPER_DIR=/opt/whisper-large-v3-turbo \
    WHISPER_COMPUTE_TYPE=float16

RUN echo "torch==2.8.0" > /tmp/constraints.txt && \
    python -m pip install --disable-pip-version-check --no-cache-dir -c /tmp/constraints.txt \
      'faster-whisper==1.1.1' 'av<19' runpod && \
    rm -f /tmp/constraints.txt

# Bake the CTranslate2 model, prove it loads, and fail the build if the CUDA libs CTranslate2
# dlopens at runtime (cuBLAS 12, cuDNN 9) are not present in site-packages.
RUN python - <<'PY'
import glob, os, sysconfig
from faster_whisper import WhisperModel, download_model
download_model(os.environ["WHISPER_MODEL"], output_dir=os.environ["WHISPER_DIR"])
WhisperModel(os.environ["WHISPER_DIR"], device="cpu", compute_type="int8")
p = sysconfig.get_paths()["purelib"]
for lib in ("libcublas.so.12", "libcudnn.so.9"):
    assert glob.glob(os.path.join(p, "nvidia", "*", "lib", lib)), f"missing {lib}"
print("WHISPER_BAKED_OK")
PY

ENV HF_HUB_OFFLINE=1

COPY handler.py /opt/handler.py
WORKDIR /opt
# LD_LIBRARY_PATH must be set before the process starts for CTranslate2's dlopen to find the libs.
CMD ["bash", "-c", "export LD_LIBRARY_PATH=$(python -c \"import glob,os,sysconfig; p=sysconfig.get_paths()['purelib']; print(':'.join(sorted(glob.glob(os.path.join(p,'nvidia','*','lib')))))\"):${LD_LIBRARY_PATH:-}; exec python -u /opt/handler.py"]
