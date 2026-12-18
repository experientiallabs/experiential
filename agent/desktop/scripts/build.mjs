import { execFileSync } from "node:child_process";
import { cp, mkdir, rm } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";
import { bundleMetadata } from "../../scripts/bundle-runner.mjs";
import { writeNotices } from "./notices.mjs";
import { buildBranding } from "./branding.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const dist = join(root, "dist");
await rm(dist, { recursive: true, force: true });
await mkdir(join(dist, "renderer"), { recursive: true });
await mkdir(join(dist, "runtime"), { recursive: true });
await cp(join(root, "../skills"), join(dist, "runtime/skills"), { recursive: true });
await buildBranding(root, dist);
await mkdir(join(dist, "renderer/fonts"), { recursive: true });
const fonts = ["geist", "geist-mono"].map((name) => join(root, `node_modules/@fontsource-variable/${name}/files/${name}-latin-wght-normal.woff2`));
await Promise.all(fonts.map((font, index) => cp(font, join(dist, "renderer/fonts", `${index === 0 ? "geist" : "geist-mono"}.woff2`))));
await build({ entryPoints: [join(root, "src/main/runner-entry.ts")], outfile: join(dist, "runtime/desktop-runner.mjs"), bundle: true, platform: "node", target: "node22.19", format: "esm" });
const connectorClientIds = { github: process.env.EXP_CODE_GITHUB_CLIENT_ID, slack: process.env.EXP_CODE_SLACK_CLIENT_ID };
// Playwright resolves its driver resources relative to its package. Stage the runtime and its licenses.
const driver = join(root, "node_modules/playwright-core");
const driverDest = join(dist, "runtime/playwright-core");
await mkdir(driverDest, { recursive: true });
await Promise.all(["index.js", "index.mjs", "package.json", "browsers.json", "lib", "LICENSE", "NOTICE", "ThirdPartyNotices.txt"]
  .map((file) => cp(join(driver, file), join(driverDest, file), { recursive: true })));
const main = await build({ entryPoints: [join(root, "src/main/index.ts")], outfile: join(dist, "main.cjs"), bundle: true, platform: "node", target: "node22.19", format: "cjs", external: ["electron"], legalComments: "eof", metafile: true,
  define: { __CONNECTOR_CLIENT_IDS__: JSON.stringify(connectorClientIds) },
  plugins: [{ name: "installed-browser-driver", setup(builder) {
    builder.onResolve({ filter: /^playwright-core$/ }, () => ({ path: "./runtime/playwright-core/index.mjs", external: true }));
  } }],
});
// Crew's macOS native helper (held modifier keys from any app, pointer, Quartz input), built from our
// own Swift source with the system compiler; it links only Apple frameworks. Without swiftc the app
// still builds and those features say the helper is missing.
if (process.platform === "darwin") {
  await mkdir(join(dist, "native"), { recursive: true });
  try { execFileSync("/usr/bin/swiftc", ["-O", "-o", join(dist, "native/crew-helper"), join(root, "src/native/macos/crew-helper.swift")], { stdio: ["ignore", "ignore", "inherit"] }); }
  catch { console.warn("Crew's native helper was not built: install the Xcode command line tools."); }
}
await build({ entryPoints: [join(root, "src/preload.ts")], outfile: join(dist, "preload.cjs"), bundle: true, platform: "node", target: "node22.19", format: "cjs", external: ["electron"] });
// Crew's show-and-tell recorder window: its own small bridge.
await build({ entryPoints: [join(root, "src/recorder-preload.ts")], outfile: join(dist, "recorder-preload.cjs"), bundle: true, platform: "node", target: "node22.19", format: "cjs", external: ["electron"] });
await build({ entryPoints: [join(root, "src/browser-pip-preload.ts")], outfile: join(dist, "browser-pip-preload.cjs"), bundle: true, platform: "node", target: "node22.19", format: "cjs", external: ["electron"] });
const renderer = await build({ entryPoints: [join(root, "src/renderer/index.tsx")], outfile: join(dist, "renderer/app.js"), bundle: true, platform: "browser", target: "chrome140", format: "esm", jsx: "automatic", minify: true, legalComments: "eof", metafile: true, loader: { ".svg": "dataurl", ".png": "dataurl" }, define: { "process.env.NODE_ENV": '"production"' } });
const crew = await build({ entryPoints: [join(root, "src/renderer/crew/index.tsx")], outfile: join(dist, "renderer/crew.js"), bundle: true, platform: "browser", target: "chrome140", format: "esm", jsx: "automatic", minify: true, legalComments: "eof", metafile: true, loader: { ".svg": "dataurl", ".png": "dataurl" }, define: { "process.env.NODE_ENV": '"production"' } });
// Mermaid is large, so diagrams are their own chunk; crew.js imports it at run time only when a reply draws one.
const diagrams = await build({ entryPoints: [join(root, "src/renderer/crew/chat/markdown/diagrams-entry.ts")], outfile: join(dist, "renderer/diagrams.js"), bundle: true, platform: "browser", target: "chrome140", format: "esm", minify: true, legalComments: "eof", metafile: true, define: { "process.env.NODE_ENV": '"production"' } });
if (Object.keys(crew.metafile.inputs).some((input) => input.includes("node_modules/mermaid/"))) throw new Error("crew.js must not bundle mermaid; it loads from diagrams.js.");
// The private desktop viewer: its own page with a bundled VNC client, served by the app's loopback relay.
const viewer = await build({ entryPoints: [join(root, "src/viewer/viewer.ts")], outfile: join(dist, "renderer/viewer.js"), bundle: true, platform: "browser", target: "chrome140", format: "esm", minify: true, legalComments: "eof", metafile: true });
await Promise.all(["viewer.html", "viewer.css"].map((file) => cp(join(root, "src/viewer", file), join(dist, "renderer", file))));
execFileSync(process.execPath, [join(root, "node_modules/@tailwindcss/cli/dist/index.mjs"), "-i", join(root, "src/renderer/style.css"), "-o", join(dist, "renderer/app.css"), "--minify"], { cwd: root, stdio: "inherit" });
await cp(join(root, "src/renderer/index.html"), join(dist, "renderer/index.html"));
await cp(join(root, "../dist/runner.mjs"), join(dist, "runtime/runner.mjs"));
await writeNotices([bundleMetadata, main.metafile, renderer.metafile, crew.metafile, diagrams.metafile, viewer.metafile], join(dist, "THIRD_PARTY_NOTICES.txt"), fonts);
console.log("Built exp-code desktop.");
