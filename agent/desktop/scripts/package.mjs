import { build, Platform } from "electron-builder";
import { cp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { buildConfiguration, writeChecksums } from "./distribution.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const manifest = JSON.parse(await readFile(join(root, "package.json"), "utf8"));
const flags = new Set(process.argv.slice(2));
if ([...flags].some((flag) => !["--installers", "--release"].includes(flag))) throw new Error("Use --installers and optionally --release.");
const installers = flags.has("--installers");
const release = flags.has("--release");
if (release && !installers) throw new Error("Release builds require --installers.");
const config = buildConfiguration({ root, manifest, installers, release });
const output = join(root, "out");
const stage = join(output, "stage");
await rm(output, { recursive: true, force: true });
await mkdir(stage, { recursive: true });
try {
  // Stage only built public assets. Builder never collects dependencies from the checkout.
  await cp(join(root, "dist"), join(stage, "dist"), { recursive: true });
  await cp(join(root, "../LICENSE"), join(stage, "LICENSE"));
  await writeFile(join(stage, "package.json"), JSON.stringify({
    // Electron reads this profile name before main loads. The builder sets the displayed name.
    name: "exp-code-desktop", productName: "EXP Code", version: manifest.version,
    desktopName: "ai.experientiallabs.exp-code.desktop",
    main: manifest.main, license: manifest.license, description: manifest.description,
    author: { name: "Experiential Labs", email: "support@experientiallabs.ai" },
    homepage: "https://github.com/experientiallabs/experiential",
  }));
  const platform = process.platform === "darwin" ? Platform.MAC : Platform.LINUX;
  await build({ projectDir: root, config, targets: platform.createTarget(installers ? undefined : ["dir"]), publish: "never" });
  if (installers) await writeChecksums(output, manifest.version, process.platform);
} finally {
  await rm(stage, { recursive: true, force: true });
}
