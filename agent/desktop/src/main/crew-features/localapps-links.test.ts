import { expect, it, vi } from "vitest";

const openExternal = vi.fn(async () => {});
vi.mock("electron", () => ({ shell: { openExternal }, BrowserWindow: class {}, session: {}, app: {} }));
vi.mock("../crew/local-apps-electron.js", () => ({ clearLocalAppStorage: vi.fn(), openLocalAppWindow: vi.fn(), reloadLocalAppWindow: vi.fn() }));

const { localapps } = await import("./localapps.js");
const { testServices } = await import("./services.js");
type Ctx = Parameters<NonNullable<typeof localapps.handlers>[string]>[0];

it("opens a link a page asks for only after the person confirms it, and never a non-https one", async () => {
  const openLink = localapps.handlers!.openLink!;
  const confirm = vi.fn(async () => false);
  const ctx = { app: testServices({ confirm }) } as unknown as Ctx;
  await expect(openLink(ctx, "https://example.invalid/page")).rejects.toThrow("The link was not opened.");
  expect(confirm).toHaveBeenCalledWith("Open this link in your browser?", expect.stringContaining("https://example.invalid/page"), "Open link");
  expect(openExternal).not.toHaveBeenCalled();
  confirm.mockResolvedValueOnce(true);
  await openLink(ctx, "https://example.invalid/page");
  expect(openExternal).toHaveBeenCalledWith("https://example.invalid/page");
  for (const url of ["http://example.invalid", "file:///etc/passwd", "javascript:alert(1)"]) await expect(openLink(ctx, url)).rejects.toThrow("Only https links");
  expect(openExternal).toHaveBeenCalledTimes(1);
});
