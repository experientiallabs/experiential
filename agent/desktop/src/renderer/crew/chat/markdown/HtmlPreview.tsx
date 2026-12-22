import { Check, Copy, Download } from "lucide-react";
import { useEffect, useState } from "react";
import { copyText, flashedDone, saveText, useFlash, webApi } from "./api.js";
import { useT } from "../../locales/use-locale.js";
import { highlightCode } from "./highlight.js";

/** The preview's own policy: no scripts, no network; inline styles and data: images only. */
export const PREVIEW_CSP = "default-src 'none'; img-src data:; style-src 'unsafe-inline'";
/** The host's preview origin; any other URL from the host is ignored. */
const PREVIEW_URL = /^exp-code:\/\/preview\/[0-9a-f]{32}$/;
/** Pages larger than this show as source only. */
export const PREVIEW_MAX_CHARS = 2 * 1024 * 1024;

/**
 * The srcdoc fallback, used only when the host cannot serve the page on its preview origin. A srcdoc
 * frame inherits the window's policy, so the page's inline styles do not apply there.
 *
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
  /** Inside a file pane that names the file and has its own copy and save actions: only the view switch shows. */
  embedded?: boolean;
}

/**
 * An HTML page shown safely: a sandboxed frame (no scripts, no same origin, no forms or popups) on the
 * host's preview origin, whose policy blocks scripts and every network load. Preview / Source toggle,
 * Copy and Save a copy.
 */
export function HtmlPreview({ html, title, initialView = "preview", embedded = false }: HtmlPreviewProps) {
  const t = useT();
  const tooLarge = html.length > PREVIEW_MAX_CHARS;
  const [view, setView] = useState<"preview" | "source">(tooLarge ? "source" : initialView);
  const [copied, flashCopy] = useFlash();
  const [saved, flashSave] = useFlash();
  const label = title?.trim() || "HTML";
  const highlighted = view === "source" ? highlightCode(html, "html") : null;
  const [frame, setFrame] = useState<{ html: string; src: string | null } | null>(null);
  const [tall, setTall] = useState(false);
  useEffect(() => {
    if (view !== "preview" || frame?.html === html) return;
    let live = true;
    webApi.previewHtml(html).then((src) => live && setFrame({ html, src: PREVIEW_URL.test(src) ? src : null }), () => live && setFrame({ html, src: null }));
    return () => { live = false; };
  }, [view, html, frame?.html]);
  const ready = frame?.html === html ? frame : null;
  return <figure className="md-card md-html" data-view={view}>
    <div className="md-card-head">
      {embedded ? <span className="flex-1" /> : <span className="md-card-label" title={label}>{label}</span>}
      <div className="md-card-actions">
        {!tooLarge && <div className="md-segmented" role="group" aria-label={t("chatui.html.view")}>
          <button type="button" aria-pressed={view === "preview"} onClick={() => setView("preview")}>{t("chatui.html.preview")}</button>
          <button type="button" aria-pressed={view === "source"} onClick={() => setView("source")}>{t("chatui.html.source")}</button>
        </div>}
        {!embedded && <>
        <button type="button" className="md-action" aria-label={t("chatui.code.copy")} onClick={() => { void copyText(html).then(flashCopy); }}>
          {flashedDone(copied) ? <Check size={13} aria-hidden /> : <Copy size={13} aria-hidden />}<span>{copied ?? t("chatui.code.copy")}</span>
        </button>
        <button type="button" className="md-action" aria-label={t("chatui.filePane.save")} onClick={() => { void saveText(htmlFileName(title), html).then((text) => text && flashSave(text)); }}>
          {flashedDone(saved) ? <Check size={13} aria-hidden /> : <Download size={13} aria-hidden />}<span>{saved ?? t("chatui.filePane.save")}</span>
        </button>
        </>}
      </div>
    </div>
    {view === "preview"
      ? ready
        ? <iframe className="md-html-frame" data-tall={tall || undefined} sandbox="" {...ready.src ? { src: ready.src } : { srcDoc: previewDocument(html) }} title={t("chatui.html.previewOf", { label })} referrerPolicy="no-referrer" />
        : <div className="md-html-frame md-html-wait" role="status">{t("crew.preview.loading")}</div>
      : <pre className="md-pre">{highlighted !== null ? <code className="hljs" dangerouslySetInnerHTML={{ __html: highlighted }} /> : <code>{html}</code>}</pre>}
    {tooLarge ? <figcaption className="md-caption">{t("chatui.html.tooLarge")}</figcaption>
      : view === "preview" && <figcaption className="md-caption"><button type="button" className="md-link-button" aria-expanded={tall} onClick={() => setTall(!tall)}>
        {tall ? t("chatui.message.showLess") : t("chatui.question.showMore")}</button></figcaption>}
  </figure>;
}
