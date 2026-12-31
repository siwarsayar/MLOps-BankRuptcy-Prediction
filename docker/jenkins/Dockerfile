# Jenkins avec Python et le client Docker, pour executer le Jenkinsfile
FROM jenkins/jenkins:lts
USER root

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -c "import sys; assert sys.version_info >= (3, 12), sys.version"

COPY --from=docker:cli /usr/local/bin/docker /usr/local/bin/docker
COPY --from=docker/buildx-bin /buildx /usr/local/libexec/docker/cli-plugins/docker-buildx