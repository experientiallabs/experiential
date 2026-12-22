import { mkdir, mkdtemp, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { isSensitivePath, locate } from "./files-outside.js";

describe("paths outside a chat's folder", () => {
  it("refuses keys, credentials and browser profiles", () => {
    for (const path of ["/Users/me/.ssh/id_rsa", "/Users/me/.ssh/config", "/Users/me/.aws/credentials", "/Users/me/project/.env", "/Users/me/project/.env.local",
      "/Users/me/certs/server.pem", "/Users/me/Library/Application Support/Google/Chrome/Default/Cookies", "/home/me/.config/chromium/Default/Login Data",
      "/Users/me/Library/Safari/History.db", "/Users/me/Library/Keychains/login.keychain-db", "/home/me/.mozilla/firefox/x.default/logins.json", "/Users/me/.netrc"]) {
      expect(isSensitivePath(path), path).toBe(true);
    }
    for (const path of ["/Users/me/notes/todo.txt", "/Users/me/safari-trip/plan.md", "/Users/me/arc/report.pdf", "/Users/me/environment.md"]) {
      expect(isSensitivePath(path), path).toBe(false);
    }
  });

  it("follows links before deciding, and tells inside from outside", async () => {
    const root = await mkdtemp(join(tmpdir(), "outside-"));
    const work = join(root, "work"), secrets = join(root, ".ssh");
    await mkdir(work); await mkdir(secrets);
    await writeFile(join(secrets, "id_ed25519"), "key");
    await writeFile(join(work, "notes.md"), "# Notes");
    await writeFile(join(root, "plan.txt"), "plan");
    await symlink(join(secrets, "id_ed25519"), join(work, "innocent.txt"));
    expect(await locate("notes.md", work)).toMatchObject({ inside: "notes.md", exists: true, refused: false });
    expect(await locate("../plan.txt", work)).toMatchObject({ inside: null, exists: true, refused: false });
    expect(await locate("innocent.txt", work)).toMatchObject({ inside: null, refused: true });
    expect(await locate(join(root, "missing.txt"), work)).toMatchObject({ inside: null, exists: false, refused: false });
  });
});
