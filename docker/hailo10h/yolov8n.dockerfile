# rebuild for hailort 5.1.1
FROM python:3.13-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY hailort-packages/ /tmp/hailort-packages/
RUN pip install --no-cache-dir /tmp/hailort-packages/hailort-*.whl \
    && rm -rf /tmp/hailort-packages

COPY . .

EXPOSE 8000

CMD ["python", "web_detection.py", \
     "--model_path", "model/yolov8n.hef", \
     "--video_path", "video/test.mp4"]
