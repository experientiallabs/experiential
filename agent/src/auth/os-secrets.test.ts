import { afterEach, describe, expect, it } from "vitest";
import { assertOsSecretsAllowed, OsSecretsRefused, osSecretsRefused } from "./os-secrets.js";

describe("OS secret stores in tests and headless runs", () => {
  const saved = { headless: process.env.EXP_CODE_DESKTOP_HEADLESS, none: process.env.EXP_CODE_NO_OS_SECRETS };
  afterEach(() => {
    if (saved.headless === undefined) delete process.env.EXP_CODE_DESKTOP_HEADLESS; else process.env.EXP_CODE_DESKTOP_HEADLESS = saved.headless;
    if (saved.none === undefined) delete process.env.EXP_CODE_NO_OS_SECRETS; else process.env.EXP_CODE_NO_OS_SECRETS = saved.none;
  });

  it("is refused under either switch, in the given environment or this process's", () => {
    delete process.env.EXP_CODE_DESKTOP_HEADLESS; delete process.env.EXP_CODE_NO_OS_SECRETS;
    expect(osSecretsRefused({})).toBe(false);
    expect(osSecretsRefused({ EXP_CODE_DESKTOP_HEADLESS: "1" })).toBe(true);
    expect(osSecretsRefused({ EXP_CODE_NO_OS_SECRETS: "1" })).toBe(true);
    process.env.EXP_CODE_DESKTOP_HEADLESS = "1";
    expect(osSecretsRefused({})).toBe(true);
  });

  it("throws in unit tests even without a switch", () => {
    delete process.env.EXP_CODE_DESKTOP_HEADLESS; delete process.env.EXP_CODE_NO_OS_SECRETS;
    expect(() => assertOsSecretsAllowed("read a key")).toThrow(OsSecretsRefused);
  });
});
