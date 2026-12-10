# KICS wants a HEALTHCHECK. Training is a job that exits when it ends, so there is no service to check.
# kics-scan disable=b03a748a-542d-44f4-bb86-9199ab4fd2d5
# uv installs the exact versions in uv.lock. This follows uv's Docker guide:
# https://docs.astral.sh/uv/guides/integration/docker/
FROM ghcr.io/astral-sh/uv:0.13.12@sha256:9a080616fc96583cc7014041433121eec66b0e00d255a25b4d9ba81397716fbb AS uv

FROM python:3.15.0-slim@sha256:f5b92f2a669a4c347044f29367f31983280b648250ca94dea66f98c53bc87e58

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
