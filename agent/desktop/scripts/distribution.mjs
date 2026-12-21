import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { lstat, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

export function validateVersion(version) {
  if (typeof version !== "string" || !/^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-[a-zA-Z0-9]+(?:[.-][a-zA-Z0-9]+)*)?$/.test(version)) {
    throw new Error("Desktop version must be a release version such as 0.1.0 or 0.1.0-beta.1.");
  }
  return version;
}

export function assetNames(version, platform) {
  validateVersion(version);
  if (platform === "darwin") return ["dmg", "zip"].map((ext) => `exp-code-${version}-macos-arm64.${ext}`);
  if (platform === "linux") return ["AppImage", "deb"].map((ext) => `exp-code-${version}-linux-x64.${ext}`);
  throw new Error("Installers support Apple Silicon macOS and Linux x64.");
}

export function buildConfiguration({ root, manifest, installers, release, platform = process.platform, arch = process.arch, env = process.env }) {
  validateVersion(manifest.version);
  if (!((platform === "darwin" && arch === "arm64") || (platform === "linux" && arch === "x64"))) {
    throw new Error("Build on Apple Silicon macOS or Linux x64. Cross-compilation is not supported.");
  }
  if (release && platform === "darwin") {
    for (const name of ["CSC_LINK", "CSC_KEY_PASSWORD", "APPLE_API_KEY", "APPLE_API_KEY_ID", "APPLE_API_ISSUER"]) {
      if (!env[name]) throw new Error(`Signed release builds require ${name}. Configure the desktop-release environment first.`);
    }
  }
  return {
    extends: null,
    appId: "ai.experientiallabs.exp-code",
    // macOS shows the bundle name in the menu bar and the Dock. Builder names the bundle, its executable
    // and the helper apps Electron looks up from this one value. Linux keeps exp-code, so the Debian
    // package installs to /opt/exp-code as before; its launcher already reads Exp Desktop.
    productName: platform === "darwin" ? "Exp Desktop" : "exp-code",
    electronVersion: manifest.devDependencies.electron,
    directories: { app: join(root, "out/stage"), output: join(root, "out"), buildResources: join(root, "dist/branding") },
    files: ["dist/**/*", "LICENSE", "package.json", "!node_modules/**/*"],
    asar: false,
    // All runtime imports are bundled. Returning false also disables dependency collection.
    beforeBuild: async () => false,
    publish: null,
    // Crew's links (exp-crew://bot/<id>) open the app; they never send or change anything.
    protocols: [{ name: "Exp Desktop Crew link", schemes: ["exp-crew"] }],
    forceCodeSigning: release && platform === "darwin",
    mac: {
      target: installers ? [{ target: "dmg", arch: ["arm64"] }, { target: "zip", arch: ["arm64"] }] : ["dir"],
      artifactName: "exp-code-${version}-macos-${arch}.${ext}",
      icon: join(root, "dist/branding/experiential.icns"),
      category: "public.app-category.developer-tools",
      type: "distribution",
      hardenedRuntime: true,
      // Crew's dictation and calls record from the microphone; the hardened runtime needs the
      // audio-input entitlement. macOS shows each usage line when it asks for that permission: computer
      // use needs Screen Recording and Accessibility; voice and show-and-tell narration use the microphone.
      entitlements: join(root, "assets/entitlements.mac.plist"),
      entitlementsInherit: join(root, "assets/entitlements.mac.plist"),
      extendInfo: {
        NSScreenCaptureUsageDescription: "Bots you allow can see your screen to work in your apps.",
        NSAccessibilityUsageDescription: "Bots you allow can click and type in your apps, one approved action at a time.",
        NSAppleEventsUsageDescription: "Exp Desktop uses macOS scripting to send the input bots are allowed to make.",
        NSMicrophoneUsageDescription: "Exp Desktop records your voice for dictation, calls and show-and-tell, then sends the clip to the Experiential gateway to be transcribed.",
      },
      notarize: release,
      ...(release ? {} : { identity: null }),
    },
    dmg: { backgroundColor: "#fafafa", icon: join(root, "dist/branding/experiential.icns"), sign: false },
    // The AppImage maker otherwise puts --no-sandbox in its desktop launcher.
    appImage: { executableArgs: [] },
    linux: {
      executableName: "exp-code-desktop",
      target: installers ? [{ target: "AppImage", arch: ["x64"] }, { target: "deb", arch: ["x64"] }] : ["dir"],
      artifactName: "exp-code-${version}-linux-x64.${ext}",
      icon: join(root, "dist/branding/experiential.png"),
      category: "Development",
      syncDesktopName: true,
      desktop: { entry: { Name: "Exp Desktop", Comment: "Work locally with Exp Desktop" } },
    },
    deb: { depends: ["libgtk-3-0", "libnotify4", "libnss3", "libxss1", "libxtst6", "xdg-utils", "libatspi2.0-0", "libuuid1", "libsecret-1-0", "libasound2 | libasound2t64", "bash"] },
  };
}

export async function digest(path) {
  const info = await lstat(path);
  if (!info.isFile() || info.size === 0) throw new Error("Release assets must be nonempty regular files.");
  const hash = createHash("sha256");
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest("hex");
}

export async function writeChecksums(directory, version, platform) {
  for (const name of assetNames(version, platform)) {
    await writeFile(join(directory, `${name}.sha256`), `${await digest(join(directory, name))}  ${name}\n`);
  }
}

export async function verifiedReleaseAssets(directory, version) {
  const names = [...assetNames(version, "darwin"), ...assetNames(version, "linux")];
  const paths = [];
  for (const name of names) {
    const file = join(directory, name);
    const checksum = `${file}.sha256`;
    if (!(await lstat(checksum)).isFile()) throw new Error("Checksums must be regular files.");
    if (await readFile(checksum, "utf8") !== `${await digest(file)}  ${name}\n`) throw new Error(`Checksum mismatch for ${name}. Rebuild the installers.`);
    paths.push(file, checksum);
  }
  return paths;
}
