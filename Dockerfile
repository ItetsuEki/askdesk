FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TZ=Asia/Shanghai
WORKDIR /app

# 先只拷依赖清单：代码变了不会触发重装依赖（分层缓存）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    -i https://pypi.tuna.tsinghua.edu.cn/simple

# 再拷代码和数据
COPY src/ ./src/
COPY web/ ./web/
COPY data/ ./data/

ENV DATA_DIR=/app/data PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=25s \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/healthz')" || exit 1

CMD ["sh", "-c", "python -m uvicorn src.api:app --host 0.0.0.0 --port ${PORT}"]
