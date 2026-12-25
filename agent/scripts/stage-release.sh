#!/usr/bin/env bash
# Run in agent/ after build + bundle. The destination must not already exist.
set -euo pipefail
out="${1:?expected a new staging directory}"
mkdir -- "$out"
out="$(cd "$out" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
version="$(node -p "require('./package.json').version")"

cp dist/runner.mjs "$out/exp-code-runner.mjs"
cp src/runner/protocol.ts "$out/exp-code-protocol.ts"
(cd "$out" && sha256sum exp-code-runner.mjs > exp-code-runner.mjs.sha256)
# Use a directory outside the package with no installed dependencies.
status=0
(cd "$out" && node exp-code-runner.mjs) || status=$?
test "$status" -eq 2

# Build already ran; never repeat it through the prepack lifecycle.
npm pack --ignore-scripts --pack-destination "$work" --silent
mv "$work/experiential-labs-exp-code-${version}.tgz" "$out/scoped.tgz"
mkdir "$work/alias"
cp alias/package.json alias/cli.js alias/README.md "$work/alias/"
(
  cd "$work/alias"
  npm pkg set "version=${version}" "dependencies.@experiential-labs/exp-code=^${version}"
  npm pack --ignore-scripts --pack-destination "$work" --silent
)
mv "$work/exp-code-${version}.tgz" "$out/alias.tgz"
node scripts/check-release-packages.mjs "$out"
