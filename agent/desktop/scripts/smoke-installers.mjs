import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtemp, mkdir, readFile, readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { assetNames, digest } from "./distribution.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const { version } = JSON.parse(await readFile(join(root, "package.json"), "utf8"));
const temporary = await mkdtemp(join(tmpdir(), "exp-code-installer-"));
const run = (file, args, options = {}) => execFileSync(file, args, { stdio: "inherit", timeout: 600_000, ...options });
try {
  for (const name of assetNames(version, process.platform)) {
    const asset = join(root, "out", name);
    assert.equal(await readFile(`${asset}.sha256`, "utf8"), `${await digest(asset)}  ${name}\n`);
    const extracted = join(temporary, name);
    await mkdir(extracted);
    let executable;
    let launcher;
    let resources;
    if (process.platform === "darwin") {
      const app = join(extracted, "Exp Desktop.app");
      if (name.endsWith(".dmg")) {
        const mount = join(temporary, "mount");
        await mkdir(mount);
        run("hdiutil", ["attach", "-readonly", "-nobrowse", "-mountpoint", mount, asset]);
        assert.ok((await readdir(mount)).includes("Exp Desktop.app"));
        try { run("ditto", [join(mount, "Exp Desktop.app"), app]); }
        finally { run("hdiutil", ["detach", mount]); }
      } else {
        run("ditto", ["-x", "-k", asset, extracted]);
      }
      assert.deepEqual((await readdir(extracted)).filter((entry) => entry.endsWith(".app")), ["Exp Desktop.app"]);
      executable = join(app, "Contents/MacOS/Exp Desktop");
      // Electron finds its helpers by the bundle name, so they must be renamed with it.
      const helpers = (await readdir(join(app, "Contents/Frameworks"))).filter((entry) => entry.includes(" Helper"));
      assert.deepEqual(helpers.sort(), ["Exp Desktop Helper (GPU).app", "Exp Desktop Helper (Plugin).app", "Exp Desktop Helper (Renderer).app", "Exp Desktop Helper.app"]);
      const plist = await readFile(join(app, "Contents/Info.plist"), "utf8");
      for (const key of ["CFBundleName", "CFBundleDisplayName", "CFBundleExecutable"]) assert.match(plist, new RegExp(`<key>${key}</key>\\s*<string>Exp Desktop</string>`));
      assert.match(plist, /<key>CFBundleIdentifier<\/key>\s*<string>ai\.experientiallabs\.exp-code<\/string>/);
      resources = join(app, "Contents/Resources/app");
      if (process.env.EXP_DESKTOP_VERIFY_SIGNATURE === "1") {
        run("codesign", ["--verify", "--deep", "--strict", app]);
        run("spctl", ["--assess", "--type", "execute", "--verbose", app]);
        run("xcrun", ["stapler", "validate", app]);
      }
    } else {
      if (name.endsWith(".AppImage")) {
        run(asset, ["--appimage-extract"], { cwd: extracted, stdio: ["ignore", "ignore", "inherit"] });
        executable = join(extracted, "squashfs-root/exp-code-desktop");
        launcher = join(extracted, "squashfs-root/AppRun");
      } else {
        run("dpkg-deb", ["--extract", asset, extracted]);
        executable = join(extracted, "opt/exp-code/exp-code-desktop");
      }
      resources = join(dirname(executable), "resources/app");
      const desktopFile = join(extracted, name.endsWith(".AppImage") ? "squashfs-root" : "usr/share/applications", "ai.experientiallabs.exp-code.desktop");
      const entry = await readFile(desktopFile, "utf8");
      assert.match(entry, /^Name=Exp Desktop$/m);
      assert.match(entry, /^StartupWMClass=ai\.experientiallabs\.exp-code$/m);
      assert.match(entry, /^Icon=exp-code-desktop$/m);
      assert.ok(!entry.includes("--no-sandbox"));
    }
    assert.deepEqual((await readdir(resources)).sort(), ["LICENSE", "dist", "package.json"]);
    assert.equal(JSON.parse(await readFile(join(resources, "package.json"), "utf8")).version, version);
    const arch = execFileSync(executable, ["-p", "process.arch"], { env: { ...process.env, ELECTRON_RUN_AS_NODE: "1" }, encoding: "utf8" }).trim();
    assert.equal(arch, process.platform === "darwin" ? "arm64" : "x64");
    const driver = pathToFileURL(join(resources, "dist/runtime/playwright-core/index.mjs")).href;
    const browserName = execFileSync(executable, ["--input-type=module", "-e", "console.log((await import(process.argv[1])).chromium.name())", driver],
      { env: { ...process.env, ELECTRON_RUN_AS_NODE: "1" }, encoding: "utf8" }).trim();
    assert.equal(browserName, "chromium");
    console.log(`Testing installed contents of ${name}`);
    run(process.execPath, [join(root, "node_modules/@playwright/test/cli.js"), "test"], {
      cwd: root,
      env: { ...process.env, EXP_DESKTOP_EXECUTABLE: launcher ?? executable },
    });
  }
} finally {
  await rm(temporary, { recursive: true, force: true });
}
