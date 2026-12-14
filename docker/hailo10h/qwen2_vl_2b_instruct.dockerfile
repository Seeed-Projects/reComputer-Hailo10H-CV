FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=60

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --retries 10 -r /app/requirements.txt

COPY hailort-packages/ /tmp/hailort-packages/
RUN pip install --no-cache-dir --retries 10 /tmp/hailort-packages/*.whl \
    && rm -rf /tmp/hailort-packages

COPY web_vlm.py download_hef.py /app/
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

EXPOSE 8000

ENTRYPOINT ["/app/entrypoint.sh"]