#!/usr/bin/env bash
# Evidence collection commands actually exercised. Run from repo root.
# No registry credentials were used. Docker config has no Docker Hub auth entry.
set -euo pipefail
D=provenancebench/records/sources/cve
IMAGE=vllm/vllm-openai:v0.10.2
INDEX=sha256:607442e407b0fea97f8a132a78b787c121a996dd4de181fa08e8da06e71ec2db
AMD64=sha256:df2607b26bdda2875de4832f4d08da0055b4b6e3570347f3a849bcc652771dd6

# Anonymous Docker Hub token (scope: repository:vllm/vllm-openai:pull)
TOKEN=$(curl -fsS --get 'https://auth.docker.io/token' \
  --data-urlencode 'service=registry.docker.io' \
  --data-urlencode 'scope=repository:vllm/vllm-openai:pull' | jq -r .token)
curl -fsS -D "$D/registry/index.headers" -o "$D/registry/index.json" \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Accept: application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json' \
  "https://registry-1.docker.io/v2/vllm/vllm-openai/manifests/v0.10.2"
curl -fsS -D "$D/registry/linux-amd64-manifest.headers" \
  -o "$D/registry/linux-amd64-manifest.json" \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Accept: application/vnd.docker.distribution.manifest.v2+json' \
  "https://registry-1.docker.io/v2/vllm/vllm-openai/manifests/$AMD64"
curl -fsSL -D "$D/registry/linux-amd64-config.headers" \
  -o "$D/registry/linux-amd64-config.json" \
  -H "Authorization: Bearer $TOKEN" \
  "https://registry-1.docker.io/v2/vllm/vllm-openai/blobs/$(jq -r .config.digest "$D/registry/linux-amd64-manifest.json")"
unset TOKEN
shasum -a 256 "$D/registry/index.json" "$D/registry/linux-amd64-manifest.json" "$D/registry/linux-amd64-config.json"

# Image pull. Docker Desktop has no Docker Hub credential-store entry.
docker pull --platform linux/amd64 "vllm/vllm-openai@$AMD64"
docker image inspect --platform linux/amd64 "vllm/vllm-openai@$AMD64" \
  > "$D/docker-image-inspect.json"

# Grype DB: update once, then freeze (auto-update disabled) for scanning.
GRYPE_CHECK_FOR_APP_UPDATE=false GRYPE_DB_AUTO_UPDATE=true grype db update
GRYPE_CHECK_FOR_APP_UPDATE=false GRYPE_DB_AUTO_UPDATE=false grype db status
GRYPE_CHECK_FOR_APP_UPDATE=false GRYPE_DB_AUTO_UPDATE=false grype db providers
curl -fsS 'https://grype.anchore.io/databases/v6/latest.json' -o "$D/db/v6-latest.json"
# Exact archive is the .source in the installed import.json; checksum pin is its ?checksum=.
curl -fsSL "$(jq -r .source "$D/db/installed-import.json")" -o /tmp/grype-vulnerability-db-v6.tar.zst
shasum -a 256 /tmp/grype-vulnerability-db-v6.tar.zst

# Final scans (platform pinned; all layers).
export GRYPE_CHECK_FOR_APP_UPDATE=false
export GRYPE_DB_AUTO_UPDATE=false
export GRYPE_DB_VALIDATE_BY_HASH=true
grype "docker:vllm/vllm-openai@$AMD64" --platform linux/amd64 --scope all-layers \
  --by-cve -o json --file "$D/grype-report.json"
syft "docker:vllm/vllm-openai@$AMD64" --platform linux/amd64 --scope all-layers \
  --source-name 'vllm/vllm-openai' --source-version 'v0.10.2' \
  -o syft-json="$D/syft-report.json"
shasum -a 256 "$D/grype-report.json" "$D/syft-report.json"
