#!/usr/bin/env bash
# Usage: build.sh <MCHPRS checkout> <scratch dir>
# Copies this crate into the scratch dir, points it at the checkout and builds it there.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
mchprs="$(cd "$1" && pwd)"
mkdir -p "$2/src"
out="$(cd "$2" && pwd)"
cp "$here/src/main.rs" "$out/src/main.rs"
sed "s#@MCHPRS@#$mchprs#" "$here/Cargo.toml.in" > "$out/Cargo.toml"
cargo build --release --manifest-path "$out/Cargo.toml" -j "${JOBS:-2}"
echo "$out/target/release/mchprs_oracle"
