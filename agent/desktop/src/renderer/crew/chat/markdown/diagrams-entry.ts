/**
 * The diagram chunk (dist/renderer/diagrams.js): mermaid, built and loaded apart from crew.js so the
 * chat does not pay for it until a reply holds a ```mermaid fence. `diagram.ts` imports it at run time.
 */
import DOMPurify from "dompurify";
import mermaid from "mermaid";
import { diagramConfig, sizedSvg, type DiagramPalette, type RenderedDiagram } from "./diagram.js";

let queue: Promise<unknown> = Promise.resolve();
let counter = 0;

async function renderOne(code: string, palette: DiagramPalette): Promise<RenderedDiagram> {
  mermaid.initialize(diagramConfig(palette));
  const id = `exp-diagram-${++counter}`;
  try {
    const { svg } = await mermaid.render(id, code);
    // Mermaid's strict mode already runs labels through DOMPurify; the whole drawing goes through it again.
    const clean = DOMPurify.sanitize(svg, { USE_PROFILES: { svg: true, svgFilters: true }, ADD_TAGS: ["style"], FORBID_TAGS: ["foreignObject", "a", "image", "use"] });
    const document = new DOMParser().parseFromString(clean, "image/svg+xml");
    const result = sizedSvg(document);
    if (!result) throw new Error("The diagram was empty.");
    return result;
  } finally {
    // A failed render can leave mermaid's scratch element behind.
    globalThis.document?.getElementById(`d${id}`)?.remove();
  }
}

/** Draws mermaid source as a standalone SVG. Renders run one at a time, since mermaid's settings are global. */
export function renderDiagram(code: string, palette: DiagramPalette): Promise<RenderedDiagram> {
  const run = queue.then(() => renderOne(code, palette));
  queue = run.catch(() => undefined);
  return run;
}
