import { Check, Copy, Download } from "lucide-react";
import { useState } from "react";
import { copyText, saveText, useFlash } from "./api.js";
import { highlightCode } from "./highlight.js";

/** The preview's own policy: no scripts, no network; inline styles and data: images only. */
export const PREVIEW_CSP = "default-src 'none'; img-src data:; style-src 'unsafe-inline'";
/** Pages larger than this show as source only. */
export const PREVIEW_MAX_CHARS = 2 * 1024 * 1024;

/**
 * The document a preview frame loads: the policy first (so the parser puts it in the head before
 * anything else), with refresh and policy tags of the page itself removed.
 */
export function previewDocument(html: string): string {
  const cleaned = html.replace(/<meta\b[^>]*http-equiv\s*=\s*["']?\s*(?:refresh|content-security-policy)\b[^>]*>/gi, "");
  return `<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="${PREVIEW_CSP}"><meta name="referrer" content="no-referrer">${cleaned}`;
}

/** A name for "Save a copy": the title with `.html`, or page.html. */
export function htmlFileName(title: string | undefined): string {
  const base = (title ?? "").trim().replace(/[\\/]/g, "_");
  if (!base) return "page.html";
  return /\.html?$/i.test(base) ? base : `${base}.html`;
}

export interface HtmlPreviewProps {
  /** The page's HTML, as the bot wrote it. */
  html: string;
  /** Shown in the card head and used for "Save a copy" (a file name, for example "report.html"). */
  title?: string;
  /** Which view opens first: a file opens on Preview, a ```html fence on Source. */
  initialView?: "preview" | "source";
}

/**
 * An HTML page shown safely: a sandboxed frame (no scripts, no same origin, no forms or popups) whose
 * own policy blocks every network load, with a Preview / Source toggle, Copy and Save a copy.
 */
export function HtmlPreview({ html, title, initialView = "preview" }: HtmlPreviewProps) {
  const tooLarge = html.length > PREVIEW_MAX_CHARS;
  const [view, setView] = useState<"preview" | "source">(tooLarge ? "source" : initialView);
  const [copied, flashCopy] = useFlash();
  const [saved, flashSave] = useFlash();
  const label = title?.trim() || "HTML";
  const highlighted = view === "source" ? highlightCode(html, "html") : null;
  return <figure className="md-card md-html" data-view={view}>
    <div className="md-card-head">
      <span className="md-card-label" title={label}>{label}</span>
      <div className="md-card-actions">
        {!tooLarge && <div className="md-segmented" role="group" aria-label="View">
          <button type="button" aria-pressed={view === "preview"} onClick={() => setView("preview")}>Preview</button>
          <button type="button" aria-pressed={view === "source"} onClick={() => setView("source")}>Source</button>
        </div>}
        <button type="button" className="md-action" aria-label="Copy" onClick={() => { void copyText(html).then(flashCopy); }}>
          {copied === "Copied" ? <Check size={13} aria-hidden /> : <Copy size={13} aria-hidden />}<span>{copied ?? "Copy"}</span>
        </button>
        <button type="button" className="md-action" aria-label="Save a copy" onClick={() => { void saveText(htmlFileName(title), html).then((text) => text && flashSave(text)); }}>
          {saved === "Saved" ? <Check size={13} aria-hidden /> : <Download size={13} aria-hidden />}<span>{saved ?? "Save a copy"}</span>
        </button>
      </div>
    </div>
    {view === "preview"
      ? <iframe className="md-html-frame" sandbox="" srcDoc={previewDocument(html)} title={`Preview of ${label}`} referrerPolicy="no-referrer" loading="lazy" />
      : <pre className="md-pre">{highlighted !== null ? <code className="hljs" dangerouslySetInnerHTML={{ __html: highlighted }} /> : <code>{html}</code>}</pre>}
    {tooLarge && <figcaption className="md-caption">Too large to preview, shown as source</figcaption>}
  </figure>;
}
