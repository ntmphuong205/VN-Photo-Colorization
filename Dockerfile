# Dockerfile cho Demo Gradio Phục hồi & Tô màu Ảnh Lịch sử Việt Nam (Stage R + Stage C + Hint H3)
# Build:
#   python scripts/fetch_demo_checkpoints.py
#   docker build -t vnc-demo .
# Run:
#   docker run --rm -p 7860:7860 vnc-demo
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VNC_DEVICE=auto

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-demo.txt .
RUN pip install --no-cache-dir -r requirements-demo.txt

COPY src/ ./src/
COPY app.py app_slider.py ./
COPY checkpoints/ ./checkpoints/

EXPOSE 7860
CMD ["python", "app_slider.py", "--host", "0.0.0.0", "--port", "7860"]
