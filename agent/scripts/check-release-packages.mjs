// Check tar metadata, never extract files into the working directory or load package code.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";

const stage = process.argv[2];
const { name, version } = JSON.parse(readFileSync("package.json", "utf8"));
for (const [archive, packageName, bin] of [
  ["scoped.tgz", name, "dist/cli.js"],
  ["alias.tgz", "exp-code", "cli.js"],
]) {
  const options = { cwd: stage, encoding: "utf8" };
  const entries = new Set(execFileSync("tar", ["-tzf", archive], options).trim().split(/\r?\n/));
  const manifest = JSON.parse(execFileSync("tar", ["-xOzf", archive, "package/package.json"], options));
  assert.equal(manifest.name, packageName);
  assert.equal(manifest.version, version);
  assert.equal(manifest.bin["exp-code"].replace(/^\.\//, ""), bin);
  assert.ok(entries.has(`package/${bin}`), `${archive} must include the CLI entrypoint`);
  if (archive === "alias.tgz") {
    assert.equal(manifest.dependencies[name], `^${version}`);
  } else {
    assert.ok(entries.has("package/dist/runner.mjs"), "scoped package must include the built runner");
  }
}
