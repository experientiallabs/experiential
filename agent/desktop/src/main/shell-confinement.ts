import { readFileSync } from "node:fs";
import { mkdir } from "node:fs/promises";
import { dirname } from "node:path";
import { confinementAvailable, SANDBOX_EXEC } from "../../../src/runner/confine.js";
import { writeJson } from "./storage.js";

/** What the setting shows: whether it is on, and whether this computer can enforce it. */
export interface ShellConfinementState { enabled: boolean; available: boolean }

/**
 * The opt-in "Keep commands in the chat's folder" setting (off by default). On, every run's shell
 * commands go through macOS sandbox-exec and may write only in the chat's folder and the temporary
 * folders (src/runner/confine.ts). Where sandbox-exec is missing the runner refuses commands
 * instead of running them unconfined, so the setting says it is unavailable.
 */
export class ShellConfinement {
  private on = false;
  constructor(private readonly file: string, private readonly sandboxExec = process.env.EXP_CODE_SANDBOX_EXEC || SANDBOX_EXEC) {
    try { this.on = (JSON.parse(readFileSync(file, "utf8")) as { enabled?: unknown }).enabled === true; } catch { /* off until set */ }
  }
  get enabled(): boolean { return this.on; }
  /** The stand-in the runner should use, when tests name one. */
  get sandboxExecOverride(): string | undefined { return this.sandboxExec === SANDBOX_EXEC ? undefined : this.sandboxExec; }
  /** Reads the setting, or changes it when `enabled` is a boolean. */
  async setting(enabled?: unknown): Promise<ShellConfinementState> {
    if (enabled !== undefined) {
      if (typeof enabled !== "boolean") throw new Error("Choose on or off.");
      await mkdir(dirname(this.file), { recursive: true, mode: 0o700 });
      await writeJson(this.file, { enabled });
      this.on = enabled;
    }
    return { enabled: this.on, available: confinementAvailable(this.sandboxExec) };
  }
}
