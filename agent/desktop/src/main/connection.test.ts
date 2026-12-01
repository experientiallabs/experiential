import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it } from "vitest";
import { saveCredentials } from "../../../src/auth/credentials.js";
import { HOSTED_GATEWAY_BASE_URL } from "../../../src/gateway/config.js";
import { PLATFORM_DEFAULT_URL } from "../../../src/auth/loopback.js";
import { desktopEnvironment, desktopGateway } from "./connection.js";

let root: string | undefined;
afterEach(async () => { if (root) await rm(root, { recursive: true, force: true }); });

it("signs in and runs against the remote gateway despite inherited CLI overrides", () => {
  const env = desktopEnvironment({ EXP_CODE_GATEWAY: "local", EXP_CODE_BASE_URL: "http://127.0.0.1:8000/v1", EXP_PLATFORM_URL: "http://localhost:3000", EXP_GATEWAY_KEY: "local-key", EXP_API_KEY: "old-key" });
  expect(env.EXP_CODE_GATEWAY).toBe("hosted");
  expect(env.EXP_CODE_BASE_URL).toBe(HOSTED_GATEWAY_BASE_URL);
  expect(env.EXP_PLATFORM_URL).toBe(PLATFORM_DEFAULT_URL);
  expect(env.EXP_GATEWAY_KEY).toBeUndefined();
  expect(env.EXP_API_KEY).toBeUndefined();
});

it("uses the saved remote account and refuses keys verified against a different gateway", async () => {
  root = await mkdtemp(join(tmpdir(), "exp-desktop-connection-"));
  const env = { EXP_CODE_HOME: root, EXP_API_KEY: "xpl_stale_environment" };
  const credentials = { hostedKey: "xpl_saved_remote_account", savedAt: new Date().toISOString(), keyName: "test" };
  await saveCredentials(env, credentials);
  expect(await desktopGateway(env)).toMatchObject({ baseUrl: HOSTED_GATEWAY_BASE_URL, apiKey: credentials.hostedKey, kind: "hosted" });
  await saveCredentials(env, { ...credentials, baseUrl: "http://127.0.0.1:8000/v1" });
  await expect(desktopGateway(env)).rejects.toThrow("Sign in with Experiential");
  expect(await desktopGateway({ ...env, EXP_CODE_DESKTOP_GATEWAY_URL: "http://127.0.0.1:8000/v1" })).toMatchObject({ baseUrl: "http://127.0.0.1:8000/v1", apiKey: credentials.hostedKey });
});
