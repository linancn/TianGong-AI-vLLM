#!/usr/bin/env bash
# This builds local artifacts and can launch an isolated lab. No production commands.
set -euo pipefail
umask 077
export GOWORK=off
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../../.." && pwd)
out="$root/output/prefix-shadow"
if [[ $# != 1 || ($1 != --check && $1 != --replay) ]]; then
  echo "usage: bash run.sh --check | --replay" >&2
  exit 2
fi
cd "$src"
mkdir -p "$out"
go mod verify
go vet ./...
go test -count=1 ./...
GOOS=wasip1 GOARCH=wasm go build -mod=readonly -trimpath -buildmode=c-shared -o "$out/shadow.wasm" .
if [[ $1 == --check ]]; then exit 0; fi
GOOS=wasip1 GOARCH=wasm go build -mod=readonly -trimpath -buildmode=c-shared -o "$out/replay-only.wasm" ./internal/replayload
cd "$root"
test -s "$out/loads.json" || { echo "Missing output/prefix-shadow/loads.json" >&2; exit 1; }
image=$(python3 -c 'import json;print(json.load(open("deploy/gpustack/release.json"))["image"])')
docker run --pull never --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
  --cpus 1.5 --memory=1g --pids-limit 64 --tmpfs /tmp:rw,nosuid,nodev,noexec,size=32m \
  --user "$(id -u):$(id -g)" \
  -v "$src/replay.py:/lab/replay.py:ro" \
  -v "$out/loads.json:/lab/loads.json:ro" \
  -v "$out/shadow.wasm:/lab/shadow.wasm:ro" \
  -v "$out/replay-only.wasm:/lab/replay-only.wasm:ro" \
  --entrypoint python "$image" -B -u /lab/replay.py
