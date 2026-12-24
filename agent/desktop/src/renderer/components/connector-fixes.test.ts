import { expect, it } from "vitest";
import type { ConnectorStatus } from "../../shared.js";
import { keyNames, withScheme } from "./connector-fixes.js";

it("gives a bare key in an Authorization header its Bearer scheme, and leaves every other value as typed", () => {
  expect(withScheme("Authorization", "abc123")).toBe("Bearer abc123");
  expect(withScheme("authorization", " abc123 ")).toBe("Bearer abc123");
  expect(withScheme("Authorization", "Basic dXNlcjpwYXNz")).toBe("Basic dXNlcjpwYXNz");
  expect(withScheme("Authorization", "")).toBe("");
  expect(withScheme("X-Api-Key", "abc123")).toBe("abc123");
});

it("asks for the keys saved blank first, then the refused ones, then every saved name", () => {
  const server = { transport: "http" as const, headerNames: ["Authorization", "X-Team"], envNames: [], signsIn: false, timeoutMs: 60_000, resultLimit: 1 };
  const row = (extra: Partial<ConnectorStatus>): ConnectorStatus => ({ id: "custom-0123456789abcdef", name: "docs", kind: "remote", description: "", configured: true, custom: true, server, ...extra });
  expect(keyNames(row({ missingKeys: ["Authorization"] }))).toEqual(["Authorization"]);
  expect(keyNames(row({ keysRefused: { status: 401, names: ["X-Team"] } }))).toEqual(["X-Team"]);
  expect(keyNames(row({}))).toEqual(["Authorization", "X-Team"]);
  expect(keyNames({ ...row({}), server: undefined })).toEqual([]);
});
