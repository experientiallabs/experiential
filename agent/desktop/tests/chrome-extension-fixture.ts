import { createHash } from "node:crypto";
import { execFile } from "node:child_process";
import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { promisify } from "node:util";

// Immutable Chrome Web Store build of Microsoft's Playwright Extension 0.7.0.
const artifact = "https://clients2.googleusercontent.com/crx/blobs/ARGaeZIsvifXm_cP6w--SKnZp7G2OiVox8Xy3DCLALNdy1wqeNP4iMWakU9ZF-9nb973CNqhf5w8n-zDZB7vnPqd536rPz-oJcZiFPHhMzZsBkW9G1mdZfIKef7fu2XcI2gAxlKa5dxNdjU4xUtIcsib-AiDUdOdXV0x/MMLMFJHMONKOCBJADBFPLNIGMAGLDCKM_0_7_0_0.crx";
const sha256 = "5d917cdc64b849d9f431c6e217a458bd84207dc7f78a78b873ba05f804d2d8ad";
const digest = (bytes: Buffer) => createHash("sha256").update(bytes).digest("hex");

/** Unpack the verified store extension in the test's temporary directory. */
export async function unpackExtension(directory: string): Promise<string> {
  const cache = join(process.cwd(), "node_modules", ".cache", "exp-code-extension");
  const cached = join(cache, sha256 + ".crx");
  let crx = await readFile(cached).catch(() => undefined);
  if (!crx || digest(crx) !== sha256) {
    const response = await fetch(artifact, { signal: AbortSignal.timeout(30_000) });
    if (!response.ok) throw new Error("Could not download the Playwright Extension test fixture: HTTP " + response.status);
    crx = Buffer.from(await response.arrayBuffer());
    if (digest(crx) !== sha256) throw new Error("Unexpected Playwright Extension test fixture digest.");
    await mkdir(cache, { recursive: true });
    const download = cached + "." + process.pid;
    await writeFile(download, crx);
    await rename(download, cached);
  }
  const zip = join(directory, "extension.zip");
  // The CRX3 header precedes the ordinary extension ZIP.
  await writeFile(zip, crx.subarray(12 + crx.readUInt32LE(8)));
  const extension = join(directory, "extension");
  await promisify(execFile)("unzip", ["-qo", zip, "-d", extension]);
  return extension;
}
