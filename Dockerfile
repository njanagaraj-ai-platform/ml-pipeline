# KICS wants a HEALTHCHECK. Training is a job that exits when it ends, so there is no service to check.
# kics-scan disable=b03a748a-542d-44f4-bb86-9199ab4fd2d5
# uv installs the exact versions in uv.lock. This follows uv's Docker guide:
# https://docs.astral.sh/uv/guides/integration/docker/
FROM ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af AS uv

FROM python:3.14.10-slim@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    uv sync --locked --no-dev --no-cache
COPY train.py ./

# Fashion-MNIST goes to /data, which is a Docker volume. A new volume takes the owner of the folder it mounts over,
# so the training user can write to it:
# https://docs.docker.com/engine/storage/volumes/#populate-a-volume-using-a-container
RUN mkdir /data && chown 10001 /data

# No user has this uid on the host, so the host user can't read files that belong to training.
USER 10001
ENV PATH="/app/.venv/bin:$PATH"
ENTRYPOINT ["python", "train.py"]
