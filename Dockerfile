FROM python:3.11-slim AS builder
WORKDIR /build
RUN pip install --no-cache-dir pandas scikit-learn
COPY train.py .
COPY src/predict.py src/preprocess.py src/
COPY evaluation/prepare_release.py evaluation/main.py evaluation/index.html evaluation/requirements.txt evaluation/vercel.json evaluation/.python-version evaluation/
ARG SOURCE_HASH
RUN --mount=type=secret,id=dataset,target=/build/heart.csv,required=true test -n "$SOURCE_HASH" && python evaluation/prepare_release.py /release

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY --from=builder /release/ ./
RUN pip install --no-cache-dir -r requirements.txt
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=4s --start-period=10s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health',timeout=3)"
CMD ["python","-m","uvicorn","main:app","--host","0.0.0.0","--port","8000","--no-access-log"]
