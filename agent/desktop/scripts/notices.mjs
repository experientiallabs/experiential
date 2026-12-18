import { readFile, readdir, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

async function licenseText(path) {
  const entries = await readdir(path).catch((error) => {
    if (error.code === "ENOTDIR") return null;
    throw error;
  });
  return entries ? (await Promise.all(entries.sort().map((name) => licenseText(join(path, name))))).join("\n") : readFile(path, "utf8");
}

/** Include the license files for every dependency actually included by esbuild. */
export async function writeNotices(metafiles, destination, extraInputs = []) {
  const packages = new Map();
  for (const input of [...metafiles.flatMap((metadata) => Object.keys(metadata.inputs)), ...extraInputs]) {
    if (!input.includes("node_modules/")) continue;
    let directory = dirname(resolve(input));
    while (directory !== dirname(directory)) {
      const manifest = await readFile(join(directory, "package.json"), "utf8").then(JSON.parse).catch((error) => {
        if (error.code === "ENOENT") return null;
        throw error;
      });
      if (manifest?.name && manifest.version) {
        packages.set(`${manifest.name}@${manifest.version}`, { directory, manifest });
        break;
      }
      directory = dirname(directory);
    }
  }
  const sections = ["Third-party dependencies bundled with exp-code desktop. Electron supplies its own license notices."];
  const octiconsLicense = await readFile(join(dirname(fileURLToPath(import.meta.url)), "octicons-license.txt"), "utf8");
  sections.push("GitHub mark, Primer Octicons\n" + octiconsLicense, "Slack logo is a trademark of Slack Technologies.");
  const missing = [];
  for (const [name, { directory, manifest }] of [...packages].sort(([a], [b]) => a.localeCompare(b))) {
    const files = (await readdir(directory)).filter((file) => /^(licen[cs]e|copying|notice)([.-]|$)|^THIRD_PARTY_NOTICES$/i.test(file)).sort();
    const texts = await Promise.all(files.map((file) => licenseText(join(directory, file))));
    // The pinned Pi npm packages omit their repository's root MIT license.
    if (manifest.repository?.url === "git+https://github.com/earendil-works/pi.git" && manifest.version === "1.5.1") {
      texts.unshift(await readFile(join(dirname(fileURLToPath(import.meta.url)), "pi-license.txt"), "utf8"));
    }
    if (name === "data-uri-to-buffer@4.0.1") {
      const readme = await readFile(join(directory, "README.md"), "utf8");
      const start = readme.indexOf("(The MIT License)");
      if (start < 0) throw new Error(`Missing README license in ${name}`);
      texts.push(readme.slice(start));
    }
    // remark-math's package names its MIT license in the readme without the text.
    if (name === "remark-math@6.0.0") {
      texts.push(await readFile(join(dirname(fileURLToPath(import.meta.url)), "remark-math-license.txt"), "utf8"));
    }
    if (name === "standardwebhooks@1.1.1") {
      texts.push(await readFile(join(dirname(fileURLToPath(import.meta.url)), "standardwebhooks-license.txt"), "utf8"));
    }
    if (!texts.length) { missing.push(name); continue; }
    sections.push(`${name}\nLicense: ${manifest.license ?? "See below"}\n${texts.join("\n")}`);
  }
  if (missing.length) throw new Error(`Missing license text for bundled dependencies: ${missing.join(", ")}`);
  await writeFile(destination, `${sections.join("\n\n========================================\n\n")}\n`);
}
