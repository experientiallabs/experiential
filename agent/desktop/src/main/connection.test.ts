import { expect, it } from "vitest";
import { HOSTED_GATEWAY_BASE_URL } from "../../../src/gateway/config.js";
import { PLATFORM_DEFAULT_URL } from "../../../src/auth/loopback.js";
import { desktopEnvironment, desktopGateway } from "./connection.js";

it("signs in and runs against the remote gateway despite inherited CLI overrides", () => {
  const env = desktopEnvironment({ EXP_CODE_GATEWAY: "local", EXP_CODE_BASE_URL: "http://127.0.0.1:8000/v1", EXP_PLATFORM_URL: "http://localhost:3000", EXP_GATEWAY_KEY: "local-key", EXP_API_KEY: "old-key" });
  expect(env.EXP_CODE_GATEWAY).toBe("hosted");
  expect(env.EXP_CODE_BASE_URL).toBe(HOSTED_GATEWAY_BASE_URL);
  expect(env.EXP_PLATFORM_URL).toBe(PLATFORM_DEFAULT_URL);
  expect(env.EXP_GATEWAY_KEY).toBeUndefined();
  expect(env.EXP_API_KEY).toBeUndefined();
});

it("uses the saved remote account and refuses keys verified against a different gateway", () => {
  const env = { EXP_API_KEY: "xpl_stale_environment" };
  const credentials = { hostedKey: "xpl_saved_remote_account", savedAt: new Date().toISOString(), keyName: "test" };
  expect(desktopGateway(env, credentials)).toMatchObject({ baseUrl: HOSTED_GATEWAY_BASE_URL, apiKey: credentials.hostedKey, kind: "hosted" });
  const local = { ...credentials, baseUrl: "http://127.0.0.1:8000/v1" };
  expect(desktopGateway(env, local)).toBeNull();
  expect(desktopGateway({ ...env, EXP_CODE_DESKTOP_GATEWAY_URL: local.baseUrl }, local)).toMatchObject({ baseUrl: local.baseUrl, apiKey: credentials.hostedKey });
  expect(desktopGateway(env, null)).toBeNull();
});
