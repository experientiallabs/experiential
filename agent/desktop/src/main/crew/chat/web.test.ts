import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import type { CrewFeatureContext } from "../../crew-features/types.js";
import { GITHUB_MISS_MS, HtmlPreviews, PREVIEW_CHARS, PREVIEW_POLICY, githubRefArgs, githubRefInfo, httpsUrl, IMAGE_BYTES, loadImageData, saveName, webPart } from "./web.js";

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

it("copies only a bounded PNG data URL through the host clipboard", async () => {
  const copyImage = vi.fn(async () => {});
  const { handlers } = webPart({ openExternal: async () => {}, copyImage });
  await handlers.copyImage!(ctx, `data:image/png;base64,${Buffer.from("png").toString("base64")}`);
  expect(copyImage).toHaveBeenCalledWith(Buffer.from("png"));
  await expect(handlers.copyImage!(ctx, "data:image/gif;base64,AAAA")).rejects.toThrow(/PNG/);
  await expect(handlers.copyImage!(ctx, "https://example.com/a.png")).rejects.toThrow(/PNG/);
  await expect(webPart({ openExternal: async () => {} }).handlers.copyImage!(ctx, "data:image/png;base64,AAAA")).rejects.toThrow(/not available/);
});

const issue = (extra: Record<string, unknown> = {}) => new Response(JSON.stringify({ title: "Crash\u0007 on start", state: "open", ...extra }), { status: 200, headers: { "content-type": "application/json" } });

it("reads issues and pull requests from GitHub's issue shape", () => {
  expect(githubRefInfo({ title: "A", state: "open" })).toEqual({ kind: "issue", title: "A", state: "open" });
  expect(githubRefInfo({ title: "B", state: "closed", pull_request: { merged_at: null } })).toEqual({ kind: "pull", title: "B", state: "closed" });
  expect(githubRefInfo({ title: "C", state: "closed", pull_request: { merged_at: "2026-01-01T00:00:00Z" } })).toEqual({ kind: "pull", title: "C", state: "merged" });
  expect(githubRefInfo({ title: 3, state: "open" })).toBeNull();
  expect(githubRefInfo("nope")).toBeNull();
});

it("checks owner, repo and number before any request", () => {
  expect(githubRefArgs("acme", "rocket.js", 12)).toEqual({ owner: "acme", repo: "rocket.js", number: 12 });
  for (const args of [["a/b", "r", 1], ["acme", "..", 1], ["acme", "r/x", 1], ["acme", "r", 0], ["acme", "r", 1.5], ["acme", "r", "1"], ["", "r", 1]] as const) {
    expect(() => githubRefArgs(args[0], args[1], args[2])).toThrow();
  }
});

it("makes no request when GitHub is not connected", async () => {
  const fetcher = vi.fn(async () => issue());
  const noToken = webPart({ openExternal: async () => {}, fetch: fetcher as unknown as typeof fetch, githubToken: async () => null });
  expect(await noToken.handlers.githubRef!(ctx, "acme", "rocket", 12)).toBeNull();
  const noDep = webPart({ openExternal: async () => {}, fetch: fetcher as unknown as typeof fetch });
  expect(await noDep.handlers.githubRef!(ctx, "acme", "rocket", 12)).toBeNull();
  expect(fetcher).not.toHaveBeenCalled();
});

it("asks GitHub once per ref with the connector token and caches the answer", async () => {
  const fetcher = vi.fn(async () => issue({ pull_request: { url: "x" } }));
  const { handlers } = webPart({ openExternal: async () => {}, fetch: fetcher as unknown as typeof fetch, githubToken: async () => "gho_test" });
  expect(await handlers.githubRef!(ctx, "acme", "rocket", 42)).toEqual({ kind: "pull", title: "Crash  on start", state: "open" });
  expect(await handlers.githubRef!(ctx, "ACME", "Rocket", 42)).toMatchObject({ kind: "pull" });
  expect(fetcher).toHaveBeenCalledTimes(1);
  const [url, init] = fetcher.mock.calls[0] as unknown as [string, RequestInit];
  expect(url).toBe("https://api.github.com/repos/acme/rocket/issues/42");
  expect((init.headers as Record<string, string>).authorization).toBe("Bearer gho_test");
  expect(init.credentials).toBe("omit");
});

it("retries a failed lookup only after a while", async () => {
  let clock = 0;
  const fetcher = vi.fn(async () => new Response("no", { status: 404 }));
  const { handlers } = webPart({ openExternal: async () => {}, fetch: fetcher as unknown as typeof fetch, githubToken: async () => "t", now: () => clock });
  expect(await handlers.githubRef!(ctx, "acme", "rocket", 7)).toBeNull();
  expect(await handlers.githubRef!(ctx, "acme", "rocket", 7)).toBeNull();
  expect(fetcher).toHaveBeenCalledTimes(1);
  clock = GITHUB_MISS_MS + 1;
  await handlers.githubRef!(ctx, "acme", "rocket", 7);
  expect(fetcher).toHaveBeenCalledTimes(2);
  const failing = webPart({ openExternal: async () => {}, fetch: (async () => { throw new TypeError("net"); }) as unknown as typeof fetch, githubToken: async () => "t" });
  expect(await failing.handlers.githubRef!(ctx, "acme", "rocket", 8)).toBeNull();
  await expect(handlers.githubRef!(ctx, "acme/x", "rocket", 8)).rejects.toThrow();
});

it("serves previewed HTML on its own origin with a no-script, no-network policy", async () => {
  let clock = 0;
  const previews = new HtmlPreviews(() => clock);
  const { handlers } = webPart({ openExternal: async () => {}, previews });
  const url = await handlers.previewHtml!(ctx, '<meta http-equiv="refresh" content="0;url=https://x"><h1>Hi</h1>') as string;
  expect(url).toMatch(/^exp-code:\/\/preview\/[0-9a-f]{32}$/);
  const response = previews.response({ method: "GET", url });
  expect(response.status).toBe(200);
  expect(response.headers.get("content-security-policy")).toBe(PREVIEW_POLICY);
  expect(PREVIEW_POLICY).toMatch(/default-src 'none'/);
  expect(PREVIEW_POLICY).toMatch(/; sandbox$/);
  expect(PREVIEW_POLICY).not.toMatch(/script|unsafe-eval/);
  expect(await response.text()).toBe("<h1>Hi</h1>");
  expect(previews.response({ method: "POST", url }).status).toBe(404);
  expect(previews.response({ method: "GET", url: "exp-code://preview/../app/index.html" }).status).toBe(404);
  clock = 31 * 60_000;
  expect(previews.response({ method: "GET", url }).status).toBe(404);
  await expect(handlers.previewHtml!(ctx, "x".repeat(PREVIEW_CHARS + 1))).rejects.toThrow(/too large/);
  await expect(handlers.previewHtml!(ctx, 3)).rejects.toThrow();
  await expect(webPart({ openExternal: async () => {} }).handlers.previewHtml!(ctx, "<p>")).rejects.toThrow(/not available/);
  const first = previews.put("a");
  for (let index = 0; index < 20; index++) previews.put("b");
  expect(previews.response({ method: "GET", url: first }).status).toBe(404);
});
