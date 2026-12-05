# Open-tier miner. Private-tier miners run inside the attested confidential-VM image (see tee-image/).
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends openssh-client && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10003 miner && install -d -o miner -g miner /home/miner/.local/state
WORKDIR /app
COPY pyproject.toml ./
COPY kitani_miner ./kitani_miner
RUN pip install --no-cache-dir '.[gpu-work]'
USER miner
ENTRYPOINT ["kitani-miner"]
