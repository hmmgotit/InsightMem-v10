FROM python:3.11-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254
WORKDIR /opt/v10
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=4 HOME=/tmp PIP_DISABLE_PIP_VERSION_CHECK=1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt && python -c "import onnxruntime, pyarrow, tokenizers, numpy"
COPY assets.py models.py ingest.py run.py verify.py compare.py audit.py ./
COPY engine/ engine/
COPY inputs/ inputs/
COPY results/ results/
COPY NOTICE.md LICENSE ./
CMD ["python", "verify.py"]
