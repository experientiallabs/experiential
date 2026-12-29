import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it } from "vitest";
import { ShellConfinement } from "./shell-confinement.js";

const root = mkdtempSync(join(tmpdir(), "shell-confinement-"));
afterEach(() => rmSync(join(root, "setting.json"), { force: true }));

it("is off by default, saves the person's choice, and says whether this computer can enforce it", async () => {
  const stub = join(root, "sandbox-exec-stub");
  writeFileSync(stub, "#!/bin/sh\nshift 2\nexec \"$@\"\n");
  chmodSync(stub, 0o755);
  const setting = new ShellConfinement(join(root, "setting.json"), stub);
  expect(await setting.setting()).toEqual({ enabled: false, available: true });
  expect(setting.enabled).toBe(false);
  expect(await setting.setting(true)).toEqual({ enabled: true, available: true });
  expect(new ShellConfinement(join(root, "setting.json"), stub).enabled).toBe(true);
  expect(setting.sandboxExecOverride).toBe(stub);
  await expect(setting.setting("yes")).rejects.toThrow("Choose on or off.");
  expect(await new ShellConfinement(join(root, "setting.json"), join(root, "missing")).setting()).toEqual({ enabled: true, available: false });
});
