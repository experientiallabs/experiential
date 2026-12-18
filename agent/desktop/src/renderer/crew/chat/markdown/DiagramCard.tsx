import { Check, Code2, Copy } from "lucide-react";
import { useEffect, useState, useSyncExternalStore } from "react";
import { copyText, flashedDone, useFlash } from "./api.js";
import { t, useT } from "../../locales/use-locale.js";
import { DIAGRAM_MAX_CHARS, loadDiagrams, readPalette, svgDataUrl } from "./diagram.js";
import { highlightCode } from "./highlight.js";

const DARK = "(prefers-color-scheme: dark)";

function subscribeScheme(listener: () => void): () => void {
  const query = globalThis.matchMedia?.(DARK);
  query?.addEventListener("change", listener);
  return () => query?.removeEventListener("change", listener);
}

/** Whether the app shows its dark colors, following the system setting live. */
export function useDarkScheme(): boolean {
  return useSyncExternalStore(subscribeScheme, () => Boolean(globalThis.matchMedia?.(DARK).matches), () => false);
}

/** The alt text of a drawn diagram: its kind from the first line ("Flowchart diagram"). */
export function diagramAlt(code: string): string {
  const first = (code.trim().split(/\s+/)[0] ?? "").replace(/-?(?:v\d+|beta)$/i, "").replace(/diagram$/i, "").replace(/[^A-Za-z]/g, "");
  const kind = first.replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase();
  return kind && kind !== "graph" && kind !== "flowchart" ? t("chatui.diagram.alt", { kind: `${kind[0]!.toUpperCase()}${kind.slice(1)}` }) : t("chatui.diagram.flowchart");
}

type State = { kind: "loading" } | { kind: "ready"; url: string; width: number; height: number } | { kind: "error" };

/**
 * A ```mermaid fence drawn as a diagram, loaded from the separate diagram chunk. It follows light and
 * dark, offers Show source and Copy source, and falls back to the source when it cannot be drawn.
 */
export function DiagramCard({ code }: { code: string }) {
  const t = useT();
  const dark = useDarkScheme();
  const tooLong = code.length > DIAGRAM_MAX_CHARS;
  const [state, setState] = useState<State>(tooLong ? { kind: "error" } : { kind: "loading" });
  const [source, setSource] = useState(false);
  const [copied, flashCopy] = useFlash();
  useEffect(() => {
    if (tooLong) return;
    let live = true;
    loadDiagrams()
      .then((module) => module.renderDiagram(code, readPalette(dark)))
      .then((drawn) => { if (live) setState({ kind: "ready", url: svgDataUrl(drawn.svg), width: drawn.width, height: drawn.height }); })
      .catch(() => { if (live) setState({ kind: "error" }); });
    return () => { live = false; };
  }, [code, dark, tooLong]);
  const failed = state.kind === "error";
  const html = (source || failed) ? highlightCode(code, "mermaid") : null;
  return <figure className="md-card md-diagram" data-state={state.kind}>
    <div className="md-card-head">
      <span className="md-card-label">{t("chatui.diagram.label")}</span>
      <div className="md-card-actions">
        {!failed && <button type="button" className="md-action" aria-pressed={source} onClick={() => setSource(!source)}>
          <Code2 size={13} aria-hidden /><span>{source ? t("chatui.diagram.hideSource") : t("chatui.diagram.showSource")}</span>
        </button>}
        <button type="button" className="md-action" aria-label={t("chatui.diagram.copySource")} onClick={() => { void copyText(code).then(flashCopy); }}>
          {flashedDone(copied) ? <Check size={13} aria-hidden /> : <Copy size={13} aria-hidden />}<span>{copied ?? t("chatui.diagram.copySource")}</span>
        </button>
      </div>
    </div>
    {state.kind === "ready" && !source && <div className="md-diagram-view">
      <img src={state.url} alt={diagramAlt(code)} width={state.width} height={state.height} draggable={false} />
    </div>}
    {state.kind === "loading" && !source && <div className="md-diagram-view md-diagram-wait" role="status">{t("chatui.diagram.drawing")}</div>}
    {failed && <p className="md-diagram-error" role="status">{t("chatui.diagram.failed")}</p>}
    {(source || failed) && <pre className="md-pre">{html !== null ? <code className="hljs" dangerouslySetInnerHTML={{ __html: html }} /> : <code>{code}</code>}</pre>}
  </figure>;
}
