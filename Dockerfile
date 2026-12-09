# mcpricer with its web interface. The CUDA runtime comes from PyPI wheels, so the base image is plain Python:
# the host needs an NVIDIA driver and the NVIDIA Container Toolkit, nothing else.
#
#   docker build -t mcpricer .
#   docker run --rm --gpus all -p 8000:8000 mcpricer      # with a GPU
#   docker run --rm -p 8000:8000 mcpricer                 # CPU only
#
# The service has no authentication: publish the port on a trusted network only.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home app
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY mcpricer ./mcpricer
RUN pip install --no-cache-dir ".[gpu,service]"

USER app
WORKDIR /home/app
# Compile the CPU engine at build time, so the first request does not wait for it.
RUN python -c "from mcpricer.engine.compile import host_library; host_library(); host_library('single')"

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["mcpricer", "serve", "--host", "0.0.0.0", "--port", "8000"]
