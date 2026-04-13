FROM mambaorg/micromamba:latest
COPY env.yaml /tmp/env.yaml
RUN micromamba install -y -n base -f /tmp/env.yaml && \
    micromamba clean --all --yes
ARG MAMBA_DOCKERFILE_ACTIVATE=1
WORKDIR /app
COPY . /app
ENV PYTHONPATH=/app/src
CMD python -u scripts/run_experiment.py --output-dir /results
