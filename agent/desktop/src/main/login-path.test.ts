import { chmod, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { mergePath, readLoginPath } from "./login-path.js";

let root = "";
afterEach(async () => { if (root) await rm(root, { recursive: true, force: true }); });

describe("login shell PATH", () => {
  it("reads the PATH a login shell sets up and puts its entries first", async () => {
    root = await mkdtemp(join(tmpdir(), "exp-login-path-"));
    const shell = join(root, "fake-shell");
    await writeFile(shell, '#!/bin/sh\necho "welcome noise"\nPATH="/opt/fake/bin:$PATH"; export PATH\nshift\nexec /bin/sh -c "$1"\n');
    await chmod(shell, 0o755);
    const login = await readLoginPath(shell);
    expect(login?.split(":")[0]).toBe("/opt/fake/bin");
    expect(mergePath(login, "/usr/bin:/opt/fake/bin:relative")).toMatch(/^\/opt\/fake\/bin:.*\/usr\/bin/);
    expect(mergePath(login, "/usr/bin").split(":").filter((entry) => entry === "/opt/fake/bin")).toHaveLength(1);
  });
  it("gives nothing for a missing or silent shell", async () => {
    expect(await readLoginPath(undefined)).toBeNull();
    expect(await readLoginPath("/nonexistent/shell")).toBeNull();
  });
});
