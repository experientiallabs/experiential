import type { APIRequestContext } from "playwright-core";
import { expect, it } from "vitest";
import { EgressGate } from "./egress.js";
import { decodeDataUrl, fetchImage, imageName, savedName } from "./image.js";

it("names images from their address and type", () => {
  expect(imageName("https://example.com/photos/cat%20one.jpg?x=1")).toBe("cat one.jpg");
  expect(imageName("data:image/png;base64,AA==")).toBe("image");
  expect(imageName("https://example.com/")).toBe("image");
  expect(savedName("cat.jpeg", "image/png")).toBe("cat.png");
  expect(savedName("photo", "image/webp")).toBe("photo.webp");
  expect(savedName("file.bin", "application/octet-stream")).toBe("file.bin");
});

it("decodes data: addresses", () => {
  expect(decodeDataUrl("data:image/png;base64,AQI=")).toEqual({ data: Buffer.from([1, 2]), mimeType: "image/png" });
  expect(decodeDataUrl("data:image/svg+xml,%3Csvg%2F%3E").data.toString()).toBe("<svg/>");
  expect(() => decodeDataUrl("data:nothing")).toThrow(/could not be read/);
});

it("fetches with the browser's cookies, follows redirects through the egress gate, and blocks local addresses", async () => {
  const gate = new EgressGate(() => ({ allowLocal: false, appPorts: new Set() }), async (host) => host === "example.com" ? ["93.184.216.34"] : ["127.0.0.1"]);
  const asked: string[] = [];
  const response = (status: number, headers: Record<string, string>, body = Buffer.alloc(0)) => ({ status: () => status, ok: () => status < 300, headers: () => headers, body: async () => body });
  const request = { get: async (url: string) => {
    asked.push(url);
    if (url.endsWith("/moved")) return response(302, { location: "/pic.png" });
    if (url.endsWith("/local")) return response(302, { location: "http://intranet.test/pic.png" });
    return response(200, { "content-type": "image/png; charset=binary" }, Buffer.from([1, 2, 3]));
  } } as unknown as APIRequestContext;
  expect(await fetchImage("https://example.com/moved", request, null, gate)).toEqual({ data: Buffer.from([1, 2, 3]), mimeType: "image/png" });
  expect(asked).toEqual(["https://example.com/moved", "https://example.com/pic.png"]);
  await expect(fetchImage("https://example.com/local", request, null, gate)).rejects.toThrow(/intranet\.test is on this computer/);
  await expect(fetchImage("blob:https://example.com/x", request, null, gate)).rejects.toThrow(/no longer on the page/);
});
