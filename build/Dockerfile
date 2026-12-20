# Every version comes from the target file, passed in by tools/build.mjs.
ARG IMAGE
FROM ${IMAGE}
ARG NODE
ARG CMAKE
ARG NINJA
ARG PACKAGING

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
 && apt-get install -y git python3 python3-pip curl xz-utils lbzip2 build-essential \
 && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --break-system-packages "cmake==${CMAKE}" "ninja==${NINJA}" "packaging==${PACKAGING}"

RUN curl -fsSL "https://nodejs.org/dist/v${NODE}/node-v${NODE}-linux-x64.tar.xz" | tar -xJ -C /usr/local --strip-components 1

WORKDIR /ort
