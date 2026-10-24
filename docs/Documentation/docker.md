# Docker

The Dockerfile uses the Pixi image and frozen lockfile. Build with `docker build -t tfopt .`; run the toy pipeline with `docker run --rm -e TFOPT_CONFIG=notebooks/data/toy.toml tfopt`. Mount production data and configuration explicitly. Container build validation is separate from native Pixi validation; do not assume it was tested merely because the file exists.

In a managed cloud proxy environment, pass the combined trusted CA bundle with `docker build --secret id=proxy_ca,src=/etc/ssl/certs/ca-certificates.crt -t tfopt .`. The CA mount is temporary; verification stays enabled. Standard public-network builds do not require this secret.
