import { packager } from "@electron/packager";
import { cp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

if (!["darwin", "linux"].includes(process.platform)) throw new Error("Build EXP Code desktop on macOS or Linux.");
const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const manifest = JSON.parse(await readFile(join(root, "package.json"), "utf8"));
const stage = join(root, "out", "stage");
await rm(stage, { recursive: true, force: true });
await mkdir(stage, { recursive: true });
// Ship only the built application and public licenses, never the checkout or its dependencies.
await cp(join(root, "dist"), join(stage, "dist"), { recursive: true });
await cp(join(root, "../LICENSE"), join(stage, "LICENSE"));
await writeFile(join(stage, "package.json"), JSON.stringify({ name: manifest.name, version: manifest.version, main: manifest.main, license: manifest.license }));
const outputs = await packager({ dir: stage, out: join(root, "out"), name: "EXP Code", executableName: "exp-code-desktop", appBundleId: "ai.experientiallabs.exp-code", icon: join(root, "dist/branding", process.platform === "darwin" ? "experiential.icns" : "experiential.png"), electronVersion: manifest.devDependencies.electron, platform: process.platform, arch: process.arch, asar: false, prune: false, overwrite: true });
await rm(stage, { recursive: true, force: true });
console.log(outputs.join("\n"));
