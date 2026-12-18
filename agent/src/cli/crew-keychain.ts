/**
 * Where `exp-code crew login` keeps the secret part of a saved key.
 *
 * Every bot run executes shell commands as the same user as this CLI, so an owner-only file is
 * readable from a bot shell. On macOS the key therefore goes into the login keychain as a generic
 * password whose access list trusts no application (`-T ""`): every read shows the system keychain
 * prompt, so a bot shell cannot read it without the user clicking Allow. Clicking "Always Allow"
 * would add `/usr/bin/security` to the item's access list and let any later reader through, so the
 * CLI's messages say to click Allow only.
 *
 * Flags were checked against `man security` on macOS 14:
 * - the secret never goes on argv: `add-generic-password` runs inside `security -i`, which reads
 *   the command from stdin (a `-w` at the end of argv would prompt on a terminal, not read stdin);
 * - `-U` (update) on an item that trusts no app needs the keychain prompt, so a save deletes the
 *   old item first (deleting does not prompt) and then adds;
 * - `security -i` exits 0 even when its command fails, so a save checks the item exists afterwards
 *   with `find-generic-password` without `-w`/`-g` (reads attributes only, no prompt);
 * - exit 44 is "item not found".
 *
 * Other platforms have no store here: saved keys stay in the owner-only file (see
 * docs/reference/exp-code-desktop.md for what that protects against and what it does not).
 */

import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { CrewControlError } from "./crew-client.js";
import { assertOsSecretsAllowed, osSecretsRefused } from "../auth/os-secrets.js";

export const KEYCHAIN_SERVICE = "exp-code-crew";
const KEYCHAIN_LABEL = "exp-code Crew key";
const SECURITY = "/usr/bin/security";
const NOT_FOUND = 44;
/** How long a read may wait on the keychain prompt. */
const READ_WAIT_MS = 2 * 60 * 1000;
/** Characters `security -i` cannot take inside a double-quoted word. */
const UNSAFE = /["\\\u0000-\u001f\u007f]/;
const SAFE_SECRET = /^[A-Za-z0-9_-]+$/;

export interface CrewKeyStore {
  /** The name saved next to the key's metadata. */
  readonly kind: "keychain";
  save(account: string, secret: string): Promise<void>;
  /** The secret, or undefined when there is no such item. Throws when the user denies the prompt. */
  read(account: string): Promise<string | undefined>;
  /** Removes the item; no item is not an error. */
  remove(account: string): Promise<void>;
}

export interface SecurityResult { code: number; stdout: string; stderr: string }
export type RunSecurity = (args: string[], options?: { stdin?: string; timeoutMs?: number }) => Promise<SecurityResult>;

/** Runs `/usr/bin/security` with argv (never a shell). */
export const runSecurity: RunSecurity = (args, options = {}) =>
  new Promise((done, fail) => {
    assertOsSecretsAllowed(`run ${SECURITY} ${args[0] ?? ""}`);
    const child = execFile(SECURITY, args, { timeout: options.timeoutMs ?? 30_000, maxBuffer: 64 * 1024 }, (error, stdout, stderr) => {
      if (error !== null && typeof error.code !== "number") return fail(error);
      done({ code: error === null ? 0 : (error.code as number), stdout: String(stdout), stderr: String(stderr) });
    });
    child.stdin?.end(options.stdin ?? "");
  });

/** The keychain account for a key: `<profile>:<key id>`, or a hash of the profile when the path cannot be quoted. */
export function keychainAccount(profile: string, keyId: string): string {
  if (!UNSAFE.test(profile)) return `${profile}:${keyId}`;
  return `sha256-${createHash("sha256").update(profile).digest("hex").slice(0, 16)}:${keyId}`;
}

function quoted(word: string): string {
  if (UNSAFE.test(word)) throw new CrewControlError("invalid", "This keychain account name cannot be saved.");
  return `"${word}"`;
}

/** The macOS login keychain, through `/usr/bin/security`. */
export function macKeychain(run: RunSecurity = runSecurity): CrewKeyStore {
  const at = (account: string): string[] => ["-a", account, "-s", KEYCHAIN_SERVICE];
  return {
    kind: "keychain",
    async save(account, secret) {
      if (!SAFE_SECRET.test(secret)) throw new CrewControlError("invalid", "This is not a Crew key.");
      await run(["delete-generic-password", ...at(account)]);
      const line = `add-generic-password -a ${quoted(account)} -s ${KEYCHAIN_SERVICE} -l ${quoted(KEYCHAIN_LABEL)} -T "" -w ${secret}\n`;
      await run(["-i"], { stdin: line });
      const check = await run(["find-generic-password", ...at(account)]);
      if (check.code !== 0) throw new CrewControlError("failed", `Could not save the Crew key in the login keychain (security exit ${check.code}). Unlock the keychain and try again, or use --token-file.`);
    },
    async read(account) {
      const result = await run(["find-generic-password", ...at(account), "-w"], { timeoutMs: READ_WAIT_MS });
      if (result.code === NOT_FOUND) return undefined;
      if (result.code !== 0) {
        throw new CrewControlError(
          "forbidden",
          "The login keychain did not give the saved Crew key. When macOS asks, click Allow (not Always Allow). " +
            "Without a desktop session (for example over ssh) use --token-file or EXP_CODE_CREW_TOKEN instead."
        );
      }
      return result.stdout.replace(/\r?\n$/, "");
    },
    async remove(account) {
      const result = await run(["delete-generic-password", ...at(account)]);
      if (result.code !== 0 && result.code !== NOT_FOUND) throw new CrewControlError("failed", `Could not remove the Crew key from the login keychain (security exit ${result.code}).`);
    }
  };
}

let override: CrewKeyStore | null | undefined;

/** Replaces the store (tests). `null` means no store (plaintext file), `undefined` restores the default. */
export function setCrewKeyStore(store: CrewKeyStore | null | undefined): void {
  override = store;
}

/**
 * `EXP_CODE_CREW_KEYCHAIN=off` keeps saved keys in the owner-only file on macOS too, for a Mac with
 * no desktop session to answer the keychain prompt (ssh, CI) and for end-to-end tests. It only
 * chooses where this process saves and reads; a key already in the keychain stays there.
 */
export const KEYCHAIN_SWITCH_ENV = "EXP_CODE_CREW_KEYCHAIN";

/** The store saved keys go into on this platform, if any. */
export function crewKeyStore(env: NodeJS.ProcessEnv): CrewKeyStore | undefined {
  if (override !== undefined) return override ?? undefined;
  if (env[KEYCHAIN_SWITCH_ENV]?.trim() === "off") return undefined;
  // Tests and headless runs keep the key in the owner-only file: never a keychain dialog.
  if (osSecretsRefused(env)) return undefined;
  return process.platform === "darwin" ? macKeychain() : undefined;
}
