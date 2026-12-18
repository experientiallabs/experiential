import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { Resvg } from "@resvg/resvg-js";

/** Render every native icon from the same vector used throughout the UI. */
export async function buildBranding(root, dist) {
  const mark = await readFile(join(root, "assets/experiential.svg"), "utf8");
  // The native tile needs transparent margins to match the other icons in the Dock.
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024"><rect x="100" y="100" width="824" height="824" rx="180" fill="#ededed"/>${mark.replace("<svg ", '<svg x="222" y="222" width="580" height="580" ')}</svg>`;
  const directory = join(dist, "branding");
  await mkdir(directory, { recursive: true });
  const chunks = [];
  for (const [kind, size] of [["ic07", 128], ["ic08", 256], ["ic09", 512], ["ic10", 1024]]) {
    const png = new Resvg(svg, { fitTo: { mode: "width", value: size }, font: { loadSystemFonts: false } }).render().asPng();
    if (size === 1024) await writeFile(join(directory, "experiential.png"), png);
    const header = Buffer.alloc(8);
    header.write(kind); header.writeUInt32BE(png.length + 8, 4);
    chunks.push(header, png);
  }
  // The tray and menu bar item: the mark alone, as a template image macOS tints for light and dark bars.
  const tray = mark.replace(/fill="#[0-9a-fA-F]{3,6}"/g, 'fill="#000000"');
  for (const [name, size] of [["trayTemplate.png", 16], ["trayTemplate@2x.png", 32]]) {
    await writeFile(join(directory, name), new Resvg(tray, { fitTo: { mode: "width", value: size }, font: { loadSystemFonts: false } }).render().asPng());
  }
  const header = Buffer.alloc(8);
  header.write("icns"); header.writeUInt32BE(8 + chunks.reduce((size, chunk) => size + chunk.length, 0), 4);
  await writeFile(join(directory, "experiential.icns"), Buffer.concat([header, ...chunks]));
}
