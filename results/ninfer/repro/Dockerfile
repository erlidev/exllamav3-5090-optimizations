# Throwaway build/run image for the ninfer reference measurement (exl3opt-5090 repo, docs/research/03).
FROM exl3opt:latest
RUN apt-get update && apt-get install -y --no-install-recommends cmake pkg-config libavcodec-dev libavformat-dev libavutil-dev libswscale-dev libcurl4-openssl-dev && rm -rf /var/lib/apt/lists/*
