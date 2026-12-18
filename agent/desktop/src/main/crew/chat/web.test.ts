import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import type { CrewFeatureContext } from "../../crew-features/types.js";
import { httpsUrl, IMAGE_BYTES, loadImageData, saveName, webPart } from "./web.js";

const ctx = {} as CrewFeatureContext;
const png = (bytes: number, headers: Record<string, string> = {}) => new Response(new Uint8Array(bytes).fill(7), { status: 200, headers: { "content-type": "image/png", ...headers } });
let dir: string | undefined;
afterEach(async () => { if (dir) await rm(dir, { recursive: true, force: true }); dir = undefined; });

it("accepts only https links without credentials", () => {
  expect(httpsUrl("https://github.com/a/b").href).toBe("https://github.com/a/b");
  for (const bad of ["http://x.com", "javascript:alert(1)", "file:///etc/passwd", "https://u:p@x.com", "not a url", 42, null]) {
    expect(() => httpsUrl(bad)).toThrow();
  }
});

it("opens https links through the app and refuses the rest", async () => {
  const openExternal = vi.fn(async () => {});
  const { handlers } = webPart({ openExternal });
  await handlers.openLink!(ctx, "https://example.com/docs");
  expect(openExternal).toHaveBeenCalledWith("https://example.com/docs");
  await expect(handlers.openLink!(ctx, "http://example.com")).rejects.toThrow(/https/);
  await expect(handlers.openLink!(ctx, { href: "https://x" })).rejects.toThrow();
  expect(openExternal).toHaveBeenCalledTimes(1);
});

it("loads an https image as a data URL", async () => {
  const fetcher = vi.fn(async () => png(4));
  const url = await loadImageData("https://img.example.com/a.png", fetcher as unknown as typeof fetch);
  expect(url).toBe(`data:image/png;base64,${Buffer.from([7, 7, 7, 7]).toString("base64")}`);
  const init = (fetcher.mock.calls[0] as unknown as [string, RequestInit])[1];
  expect(init.credentials).toBe("omit");
});

it("refuses non-https, non-image, failed and oversized images", async () => {
  const fetcher = (response: Response) => (async () => response) as unknown as typeof fetch;
  await expect(loadImageData("http://x.com/a.png", fetcher(png(1)))).rejects.toThrow(/https/);
  await expect(loadImageData("https://x.com/a", fetcher(new Response("<html>", { headers: { "content-type": "text/html" } })))).rejects.toThrow(/not an image/);
  await expect(loadImageData("https://x.com/a", fetcher(new Response("no", { status: 404, headers: { "content-type": "image/png" } })))).rejects.toThrow(/404/);
  await expect(loadImageData("https://x.com/a", fetcher(png(1, { "content-length": String(IMAGE_BYTES + 1) })))).rejects.toThrow(/10 MB/);
  await expect(loadImageData("https://x.com/a", fetcher(png(IMAGE_BYTES + 1)))).rejects.toThrow(/10 MB/);
  const failing = (async () => { throw new TypeError("network"); }) as unknown as typeof fetch;
  await expect(loadImageData("https://x.com/a", failing)).rejects.toThrow(/could not be loaded/);
});

it("gives up on a slow image after the timeout", async () => {
  vi.useFakeTimers();
  try {
    const hanging = ((_url: string, init: RequestInit) => new Promise<Response>((_resolve, reject) => {
      init.signal!.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
    })) as unknown as typeof fetch;
    const pending = loadImageData("https://x.com/slow.png", hanging);
    const check = expect(pending).rejects.toThrow(/too long/);
    await vi.advanceTimersByTimeAsync(15_001);
    await check;
  } finally {
    vi.useRealTimers();
  }
});

it("saves text through the save dialog with a safe name", async () => {
  dir = await mkdtemp(join(tmpdir(), "crew-web-"));
  const target = join(dir, "out.ts");
  const saveFileAs = vi.fn(async () => target);
  const { handlers } = webPart({ openExternal: async () => {}, saveFileAs });
  expect(await handlers.saveText!(ctx, "../../evil/a.ts", "const a = 1;\n")).toBe(target);
  expect(saveFileAs).toHaveBeenCalledWith("a.ts");
  expect(await readFile(target, "utf8")).toBe("const a = 1;\n");
  await expect(handlers.saveText!(ctx, "a.ts", 3)).rejects.toThrow();
  expect(saveName("")).toBe("snippet.txt");
  await expect(webPart({ openExternal: async () => {} }).handlers.saveText!(ctx, "a.txt", "x")).rejects.toThrow(/not available/);
});
