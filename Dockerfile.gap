# PipeSpacing API, gap gauge only. No PyTorch, so the image is small and
# runs on free 512 MB hosts (Render, see render.yaml). /api/analyze (rack
# inspection) answers 503 here; use the full Dockerfile for that.
FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    ENABLE_REVIEW=0 \
    PORT=10000
WORKDIR /home/user/app

COPY --chown=user requirements-gap.txt .
RUN pip install --no-cache-dir --user -r requirements-gap.txt

COPY --chown=user pipespacing pipespacing
COPY --chown=user backend/main.py backend/main.py
COPY --chown=user frontend frontend

EXPOSE 10000
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT}"]
