#!/usr/bin/env node
// `exp-code` on npm is the short name for @experiential-labs/exp-code: this
// starts that package's own binary, so `npx exp-code` and `npx
// @experiential-labs/exp-code` are the same program. The package exports no
// CLI entry, so the binary is loaded by file URL beside its resolved entry.
const entry = import.meta.resolve("@experiential-labs/exp-code");
await import(new URL("./cli.js", entry).href);
