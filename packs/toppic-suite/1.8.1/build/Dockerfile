# Container build image for TopPIC Suite 1.8.1 on Ubuntu 22.04 (glibc 2.35).
# Built during the networked prepare phase of deploy.packer; the recipe itself runs with --network none.
FROM ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends \
      build-essential \
      cmake \
      clang-15 \
      g++ \
      make \
      patch \
      patchelf \
      gawk \
      file \
      libboost-chrono1.74-dev \
      libboost-chrono-dev \
      libboost-filesystem1.74-dev \
      libboost-filesystem-dev \
      libboost-iostreams1.74-dev \
      libboost-iostreams-dev \
      libboost-program-options1.74-dev \
      libboost-program-options-dev \
      libboost-serialization1.74-dev \
      libboost-serialization-dev \
      libboost-system1.74-dev \
      libboost-system-dev \
      libboost-thread1.74-dev \
      libboost-thread-dev \
      libsqlite3-dev \
      zlib1g-dev \
      libbz2-dev \
    && rm -rf /var/lib/apt/lists/*
