# A node of the Slurm recipe's cluster: Slurm 24.11 and munge from Debian trixie, with `mag-mar`
# built with `flex` and the `certs` command. One image for the controller and the compute nodes;
# its command says which it is. Build from the repository's root:
#
#   docker build -f examples/slurm/Dockerfile -t mag-slurm .
#
# `cluster.sh` builds it and runs it.

FROM rust:1.97.1-slim-bookworm@sha256:2775a09d208ff0d7c1f50490c45b62db929e87ba1dcbc3f2132ac71a704bcdd3 AS build
WORKDIR /src
COPY . .
RUN cargo build --locked --release -p mag-mar --features flex \
 && cargo build --locked --release -p mag-mar --features issue --example certs \
 && cargo build --locked --release -p mag-by --features graph --example validate

FROM debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        slurmctld=24.11.5-4+deb13u1 slurmd=24.11.5-4+deb13u1 slurm-client=24.11.5-4+deb13u1 \
        munge=0.5.16-1.1~deb13u1 python3 procps \
 && rm -rf /var/lib/apt/lists/*
# The user the pool's jobs run as, and the cluster's one munge key: every node is this image, so
# every node holds the same key, which is what munge asks of a cluster. Made at build, it is this
# image's alone; a real cluster's comes from its administrators.
RUN useradd --uid 1000 --create-home pool \
 && mkdir -p /var/spool/slurmctld /var/spool/slurmd /var/log/slurm /run/munge /shared \
 && chown slurm:slurm /var/spool/slurmctld /var/log/slurm \
 && chown pool:pool /shared \
 && dd if=/dev/urandom of=/etc/munge/munge.key bs=1024 count=1 status=none \
 && chown munge:munge /etc/munge/munge.key /run/munge && chmod 400 /etc/munge/munge.key
COPY --from=build /src/target/release/mag-mar /usr/local/bin/mag-mar
COPY --from=build /src/target/release/examples/certs /usr/local/bin/certs
COPY --from=build /src/target/release/examples/validate /usr/local/bin/validate
COPY examples/slurm/slurm.conf examples/slurm/cgroup.conf /etc/slurm/
COPY examples/slurm/node.sh /usr/local/bin/node
COPY examples/slurm/pool.py examples/slurm/lease.sh /usr/local/lib/mag-slurm/
ENTRYPOINT ["node"]
