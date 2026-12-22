import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { cp, mkdir, mkdtemp, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { build } from "esbuild";

// Renders every component of src/renderer/ui in light, dark and at the 780px minimum width, and saves
// screenshots for design review. HEADLESS ONLY: the app's headless mode keeps the window off screen and
// out of the Dock, and --use-mock-keychain keeps Chromium away from the login keychain (no system prompt).
// Opt in with EXP_UI_GALLERY=1; screenshots go to EXP_UI_GALLERY_OUT (default ~/.explabs-ops/desktop-ui/parity/ds).
test.skip(process.env.EXP_UI_GALLERY !== "1", "Set EXP_UI_GALLERY=1 to render the ui gallery.");

const root = resolve(".");
const out = process.env.EXP_UI_GALLERY_OUT ?? join(homedir(), ".explabs-ops/desktop-ui/parity/ds");
const overlays = ["dialog", "confirm", "menu", "submenu", "select", "tabs-more", "media", "toast", "popover", "date", "time", "datetime"];
let app: ElectronApplication;
let page: Page;
let pagePath: string;

test.beforeAll(async () => {
  const work = await mkdtemp(join(tmpdir(), "ui-gallery-"));
  await build({ entryPoints: [join(root, "tests/ui-gallery/Gallery.tsx")], outfile: join(work, "gallery.js"), bundle: true, platform: "browser", target: "chrome140",
    format: "esm", jsx: "automatic", loader: { ".svg": "dataurl", ".png": "dataurl" }, define: { "process.env.NODE_ENV": '"production"' } });
  await build({ entryPoints: [join(root, "tests/ui-gallery/main.ts")], outfile: join(work, "main.cjs"), bundle: true, platform: "node", target: "node22.19", format: "cjs", external: ["electron"] });
  // The app's compiled stylesheet and fonts (run `node scripts/build.mjs` first).
  await cp(join(root, "dist/renderer/app.css"), join(work, "app.css"));
  await cp(join(root, "dist/renderer/fonts"), join(work, "fonts"), { recursive: true });
  pagePath = join(work, "index.html");
  await writeFile(pagePath, `<!doctype html><html lang="en"><head><meta charset="utf-8"><link rel="stylesheet" href="app.css">
<style>@font-face{font-family:Geist;font-weight:100 900;src:url(fonts/geist.woff2) format("woff2")}@font-face{font-family:"Geist Mono";font-weight:100 900;src:url(fonts/geist-mono.woff2) format("woff2")}</style>
</head><body><div id="root"></div><script type="module" src="gallery.js"></script></body></html>`);
  await mkdir(out, { recursive: true });
  app = await electron.launch({ args: [join(work, "main.cjs"), "--use-mock-keychain"], env: {
    PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: work, TMPDIR: tmpdir(), EXP_CODE_DESKTOP_HEADLESS: "1", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_UI_GALLERY_PAGE: pagePath,
  } });
  page = await app.firstWindow();
});

test.afterAll(async () => { await app?.close(); });

async function open(query: string, width: number, scheme: "light" | "dark") {
  await page.setViewportSize({ width, height: 900 });
  await page.emulateMedia({ colorScheme: scheme });
  await page.goto(`file://${pagePath}${query}`);
  await page.evaluate(() => document.fonts.ready);
  await expect(page.getByRole("heading", { name: "Design system" })).toBeVisible();
}

for (const scheme of ["light", "dark"] as const) {
  for (const width of [1200, 780]) {
    test(`gallery ${scheme} ${width}`, async () => {
      await open("", width, scheme);
      await page.screenshot({ path: join(out, `gallery-${scheme}-${width}.png`), fullPage: true });
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
    });
  }
  for (const overlay of overlays) {
    test(`${overlay} ${scheme}`, async () => {
      await open(`?show=${overlay}`, overlay === "dialog" || overlay === "media" ? 780 : 1200, scheme);
      await page.waitForTimeout(300);
      await page.screenshot({ path: join(out, `${overlay}-${scheme}.png`) });
    });
  }
}

test("the window never became visible", async () => {
  // Headless mode records show() without showing; the window must never have been put on screen or focused.
  const state = await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().map((window) => ({ focused: window.isFocused(), bounds: window.getBounds() })));
  for (const window of state) {
    expect(window.focused).toBe(false);
    expect(window.bounds.x).toBeLessThan(-10000);
  }
});
