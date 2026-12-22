FROM ubuntu:26.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Europe/Berlin
ENV PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    ca-certificates \
    g++ \
    git \
    libhdf5-dev \
    make \
    python-is-python3 \
    python3 \
    python3-dev \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Keep PATH in sync with `docker/environment`
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

# pysb requires an older sympy than AMICI: install it first, so that sympy is
#  upgraded when installing AMICI
RUN pip3 install pysb \
    && pip3 install -v amici[petab] \
    && python3 -m amici

# RUN pip3 install git+https://github.com/ICB-DCM/pyPESTO.git@main#egg=pypesto
RUN pip3 install pyPESTO jupyter pyswarm dlib
