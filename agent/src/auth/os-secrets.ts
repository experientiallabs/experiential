/**
 * The one switch that keeps tests and headless runs away from the computer's own secret stores
 * (the macOS login keychain through `/usr/bin/security`, Electron `safeStorage`, which also uses
 * the keychain). A test run on someone's Mac must never show a keychain dialog: under
 * `EXP_CODE_DESKTOP_HEADLESS=1` (every Playwright run and screenshot script) or
 * `EXP_CODE_NO_OS_SECRETS=1`, every secret store falls back to its test or file form, and any code
 * path that still reaches for the real store throws instead of prompting, so the test fails loudly.
 */

/** True when this process (or the environment it hands a child) must not touch the OS secret stores. */
export function osSecretsRefused(env: NodeJS.ProcessEnv = process.env): boolean {
  const on = (value: string | undefined) => value?.trim() === "1";
  return on(env.EXP_CODE_DESKTOP_HEADLESS) || on(env.EXP_CODE_NO_OS_SECRETS)
    || on(process.env.EXP_CODE_DESKTOP_HEADLESS) || on(process.env.EXP_CODE_NO_OS_SECRETS);
}

export class OsSecretsRefused extends Error {
  constructor(what: string) {
    super(`Refused to ${what}: this is a test or headless run (EXP_CODE_DESKTOP_HEADLESS / EXP_CODE_NO_OS_SECRETS), which must never touch the computer's keychain. Use the test encryption or a stub.`);
    this.name = "OsSecretsRefused";
  }
}

/**
 * Throws when the real OS secret store may not be used here. Unit tests (vitest) count too: they
 * inject fakes, so reaching the real store from one is always a bug.
 */
export function assertOsSecretsAllowed(what: string, env: NodeJS.ProcessEnv = process.env): void {
  if (osSecretsRefused(env) || process.env.VITEST !== undefined) throw new OsSecretsRefused(what);
}
