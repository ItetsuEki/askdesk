FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
# 部署时可选择可访问的 pip 镜像，避免在服务器临时修改发布文件。
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN python -m pip install --no-cache-dir --timeout 60 --retries 5 --index-url "$PIP_INDEX_URL" -r requirements.txt
COPY src/ src/
COPY web/ web/
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
