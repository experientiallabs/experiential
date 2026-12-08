#!/usr/bin/env bash
# Fetch, for the module release main.tf pins: the three Lambda zips (verified
# against the release's build attestation) into lambdas/, and the module's own
# runner install and start scripts into upstream/ for the Packer image.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
version="$(grep -oE 'terraform-aws-github-runner\?ref=v[0-9.]+' "${here}/main.tf" | head -1 | sed 's/.*ref=//')"
[ -n "${version}" ] || { echo "No module ref in main.tf" >&2; exit 1; }
repo="github-aws-runners/terraform-aws-github-runner"
mkdir -p "${here}/lambdas" "${here}/upstream"
for name in webhook runners runner-binaries-syncer; do
  gh release download "${version}" --repo "${repo}" --pattern "${name}.zip" --dir "${here}/lambdas" --clobber
  gh attestation verify "${here}/lambdas/${name}.zip" --repo "${repo}" >/dev/null
  echo "verified ${name}.zip (${version})"
done
for f in images/install-runner.sh images/start-runner.sh modules/runners/templates/install-runner.sh modules/runners/templates/start-runner.sh; do
  gh api "repos/${repo}/contents/${f}?ref=${version}" -q .content | base64 -d > "${here}/upstream/$(echo "${f}" | tr '/' '_')"
done
echo "upstream scripts in ${here}/upstream (${version})"
