# Every version and hash comes from the target file, passed in by tools/build.mjs.
ARG IMAGE
FROM ${IMAGE}
ARG SNAPSHOT
ARG APT_SHA256
ARG NODE
ARG NODE_SHA256
ARG CMAKE
ARG CMAKE_SHA256
ARG NINJA
ARG NINJA_SHA256
ARG PACKAGING
ARG PACKAGING_SHA256

ENV DEBIAN_FRONTEND=noninteractive

# Packages come from the Ubuntu archive as it was at SNAPSHOT. The base image has no CA certificates for the
# snapshot server's https, so its certificate is not checked; apt still checks every file against the signed InRelease.
# dpkg's list of installed packages after this step (pip's come later) must hash to APT_SHA256, so a different signed
# archive state served in place of SNAPSHOT fails the build.
RUN [ -n "${SNAPSHOT}" ] || { echo "SNAPSHOT is empty"; exit 1; } \
 && apt-get -o APT::Snapshot="${SNAPSHOT}" -o Acquire::https::snapshot.ubuntu.com::Verify-Peer=false update --error-on=any \
 && apt-get -o APT::Snapshot="${SNAPSHOT}" -o Acquire::https::snapshot.ubuntu.com::Verify-Peer=false install -y \
    git python3 python3-pip curl xz-utils lbzip2 build-essential \
 && rm -rf /var/lib/apt/lists/* \
 && got="$(dpkg-query -W | sort | sha256sum | cut -d' ' -f1)" \
 && { [ "${got}" = "${APT_SHA256}" ] || { echo "installed packages: expected ${APT_SHA256}, got ${got}"; exit 1; }; }

RUN printf '%s\n' "cmake==${CMAKE} --hash=sha256:${CMAKE_SHA256}" "ninja==${NINJA} --hash=sha256:${NINJA_SHA256}" \
    "packaging==${PACKAGING} --hash=sha256:${PACKAGING_SHA256}" >/tmp/tools.txt \
 && python3 -m pip install --break-system-packages --require-hashes -r /tmp/tools.txt \
 && rm /tmp/tools.txt

RUN curl -fsSL -o /tmp/node.tar.xz "https://nodejs.org/dist/v${NODE}/node-v${NODE}-linux-x64.tar.xz" \
 && echo "${NODE_SHA256}  /tmp/node.tar.xz" | sha256sum -c - \
 && tar -xJf /tmp/node.tar.xz -C /usr/local --strip-components 1 \
 && rm /tmp/node.tar.xz

WORKDIR /ort
