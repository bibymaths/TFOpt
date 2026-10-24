# syntax=docker/dockerfile:1
FROM ghcr.io/prefix-dev/pixi:0.83.0
WORKDIR /app
COPY . .
RUN --mount=type=secret,id=proxy_ca \
    if [ -f /run/secrets/proxy_ca ]; then export SSL_CERT_FILE=/run/secrets/proxy_ca REQUESTS_CA_BUNDLE=/run/secrets/proxy_ca; fi; \
    pixi install --locked
CMD ["pixi", "run", "tfopt-local"]
