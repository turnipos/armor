# Third oracle: the x86-64 helper under QEMU user mode (arm64 Linux).
# Build: docker build -t armor-qemu-oracle -f verify/oracle/qemu.Dockerfile verify/oracle/helper
FROM debian:13
RUN apt-get update \
 && apt-get install -y --no-install-recommends qemu-user gcc-x86-64-linux-gnu libc6-dev-amd64-cross \
 && rm -rf /var/lib/apt/lists/*
COPY helper.c enter.S /src/
RUN x86_64-linux-gnu-gcc -O2 -static -Wall -Wextra -Werror -o /helper /src/helper.c /src/enter.S
ENV QEMU_CPU=max
ENTRYPOINT ["qemu-x86_64", "/helper"]
