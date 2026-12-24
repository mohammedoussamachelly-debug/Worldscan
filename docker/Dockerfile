# The web site: viewer, gallery, uploads and search, on a computer without a graphics card.
FROM node:24-slim AS viewer
WORKDIR /app/viewer
COPY viewer/package.json viewer/package-lock.json ./
RUN npm ci
COPY viewer/ ./
RUN npm run build

FROM python:3.13-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir torch==2.14.1 torchvision==0.29.1 \
    --index-url https://download.pytorch.org/whl/cpu
COPY pipeline/ pipeline/
RUN pip install --no-cache-dir -e "pipeline[web,poses]"
COPY --from=viewer /app/viewer/dist viewer/dist

# Videos come from strangers, so nothing here runs as the administrator.
RUN useradd --uid 10001 --no-create-home worldscan && install -d -o worldscan /data
USER worldscan
# The text model (about 600 MB) is downloaded at the first search and kept with the rooms.
ENV HF_HOME=/data/models PYTHONDONTWRITEBYTECODE=1
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=60s --start-interval=2s CMD \
    ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/site')"]
ENTRYPOINT ["worldscan"]
CMD ["serve", "--host", "0.0.0.0", "--data", "/data"]
