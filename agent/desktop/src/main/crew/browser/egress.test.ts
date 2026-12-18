import { expect, it } from "vitest";
import { addressKind, appPorts, EgressGate, judge, parseProxy } from "./egress.js";

it("classifies addresses", () => {
  expect(addressKind("127.0.0.1")).toBe("loopback");
  expect(addressKind("::1")).toBe("loopback");
  expect(addressKind("::ffff:10.0.0.4")).toBe("private");
  expect(addressKind("192.168.1.2")).toBe("private");
  expect(addressKind("169.254.169.254")).toBe("reserved");
  expect(addressKind("224.0.0.1")).toBe("reserved");
  expect(addressKind("fe80::1")).toBe("reserved");
  expect(addressKind("fd00::1")).toBe("private");
  expect(addressKind("93.184.216.34")).toBe("public");
});

it("blocks local sites unless allowed, and the app's own ports always", async () => {
  const policy = { allowLocal: false, appPorts: new Set([7000]) };
  expect(judge(["127.0.0.1"], 80, policy)).toBe("local");
  expect(judge(["127.0.0.1"], 80, { ...policy, allowLocal: true })).toBeNull();
  expect(judge(["127.0.0.1"], 7000, { ...policy, allowLocal: true })).toBe("app");
  expect(judge(["169.254.169.254"], 80, { ...policy, allowLocal: true })).toBe("reserved");
  const gate = new EgressGate(() => policy, async (host) => host === "intranet.test" ? ["10.0.0.5"] : ["93.184.216.34"]);
  expect(await gate.check(new URL("https://example.com/"))).toBeNull();
  expect(await gate.check(new URL("http://intranet.test/"))).toBe("local");
  expect(await gate.check(new URL("http://localhost:3000/"))).toBe("local");
  expect(await gate.check(new URL("data:text/plain,hi"))).toBeNull();
  expect(gate.drain().map((entry) => entry.host)).toEqual(["intranet.test", "localhost"]);
  expect(gate.drain()).toEqual([]);
});

it("knows the gateway's loopback port, and checks proxies", () => {
  expect([...appPorts({ EXP_CODE_DESKTOP_GATEWAY_URL: "http://127.0.0.1:4100/v1" })]).toEqual([4100]);
  expect([...appPorts({ EXP_CODE_DESKTOP_GATEWAY_URL: "https://api.example.com" })]).toEqual([]);
  expect(parseProxy(" socks5://127.0.0.1:1080 ")).toBe("socks5://127.0.0.1:1080");
  expect(() => parseProxy("socks5://user:pw@host:1")).toThrow(/SOCKS5/);
  expect(() => parseProxy("http://host:1")).toThrow(/SOCKS5/);
});
