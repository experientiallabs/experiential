import { FileText, ImageOff } from "lucide-react";
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { webApi } from "./api.js";
import { summarizeLink } from "./text.js";

/** How long a pointer rests on a link before its card opens. */
export const HOVER_DELAY_MS = 300;

function errorText(error: unknown, fallback: string): string {
  return error instanceof Error ? error.message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "") : fallback;
}

/** A link in a reply. https opens in the browser; a hover (300 ms) or keyboard focus shows a static card. */
export function WebLink({ href, children }: { href: string; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const id = useId();
  useEffect(() => () => clearTimeout(timer.current), []);
  const summary = summarizeLink(href);
  if (!/^https:\/\//i.test(href) || !summary) return <span className="md-link-inert" title={href}>{children}</span>;
  const show = (delay: number) => { clearTimeout(timer.current); timer.current = setTimeout(() => setOpen(true), delay); };
  const hide = () => { clearTimeout(timer.current); setOpen(false); };
  return <span className="md-link-wrap" onMouseEnter={() => show(HOVER_DELAY_MS)} onMouseLeave={hide}>
    <a
      href={href}
      className="md-link"
      aria-describedby={open ? id : undefined}
      onFocus={() => show(0)}
      onBlur={hide}
      onKeyDown={(event) => { if (event.key === "Escape") hide(); }}
      onClick={(event) => { event.preventDefault(); setError(null); void webApi.openLink(href).catch((reason) => setError(errorText(reason, "Could not open this link."))); }}
    >{children}</a>
    {open && <span id={id} role="tooltip" className="md-hovercard">
      <span className="md-hovercard-title">{summary.title}</span>
      <span className="md-hovercard-place">{summary.place}</span>
      {summary.detail && <span className="md-hovercard-detail">{summary.detail}</span>}
    </span>}
    {error && <span role="status" className="md-inline-error"> {error}</span>}
  </span>;
}

/** An image in a reply. data: images show at once; https images wait for "Load image" and load through the app. */
export function GatedImage({ src, alt }: { src: string; alt: string }) {
  const [state, setState] = useState<{ kind: "idle" } | { kind: "loading" } | { kind: "ready"; url: string } | { kind: "error"; message: string }>(
    /^data:image\//i.test(src) ? { kind: "ready", url: src } : { kind: "idle" },
  );
  let host = "";
  try { host = new URL(src).hostname; } catch { /* not a URL */ }
  if (state.kind === "ready") return <img className="md-image" src={state.url} alt={alt} />;
  if (!/^https:\/\//i.test(src) || !host) {
    return <span className="md-image-gate" title={src}><ImageOff size={13} aria-hidden /><span>{alt ? `Image: ${alt}` : "Image"} (not shown)</span></span>;
  }
  const load = () => {
    setState({ kind: "loading" });
    webApi.loadImage(src).then((url) => setState({ kind: "ready", url }), (error) => setState({ kind: "error", message: errorText(error, "The image could not be loaded.") }));
  };
  return <span className="md-image-gate">
    <ImageOff size={13} aria-hidden />
    <span className="md-image-host">{alt ? `${alt} \u00b7 ` : ""}{host}</span>
    <button type="button" className="md-link-button" disabled={state.kind === "loading"} onClick={load} aria-label={`Load image from ${host}`}>
      {state.kind === "loading" ? "Loading..." : state.kind === "error" ? "Try again" : "Load image"}
    </button>
    {state.kind === "error" && <span role="status" className="md-inline-error">{state.message}</span>}
  </span>;
}

/** A local file path; opens through `onOpenFile` when the chat offers it. */
export function FileLink({ path, label, code, onOpenFile }: { path: string; label: string; code?: boolean; onOpenFile?(path: string): void }) {
  if (!onOpenFile) return code ? <code className="md-code-inline">{label}</code> : <>{label}</>;
  return <button type="button" className={code ? "md-file md-code-inline" : "md-file"} title={`Open ${path}`} onClick={() => onOpenFile(path)}>
    {!code && <FileText size={12} aria-hidden />}{label}
  </button>;
}

/** ||hidden text|| with Reveal / Hide. */
export function Spoiler({ children }: { children: ReactNode }) {
  const [shown, setShown] = useState(false);
  return <span className="md-spoiler" data-shown={shown || undefined}>
    <span className="md-spoiler-text" aria-hidden={!shown}>{children}</span>
    <button type="button" className="md-spoiler-toggle" aria-label={shown ? "Hide spoiler" : "Reveal spoiler"} onClick={() => setShown(!shown)}>{shown ? "Hide" : "Reveal"}</button>
  </span>;
}
