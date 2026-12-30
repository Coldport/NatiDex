# Builds the linux/arm64 app. Run through: python pi/build.py
# Bookworm's glibc is the oldest supported, so the result also runs on Trixie.
FROM rust:1-slim-bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends libclang-dev binutils curl python3 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY build.py .
COPY app app
RUN --mount=type=cache,target=/usr/local/cargo/registry --mount=type=cache,target=/src/app/target python3 build.py --package-here /out

FROM scratch
COPY --from=build /out/ /
