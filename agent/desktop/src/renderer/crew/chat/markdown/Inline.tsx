import { FileText, ImageOff } from "lucide-react";
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import type { GithubRefInfo } from "../../../../crew-chat-web-types.js";
import { openSettings, settingsSections as builtInSections } from "../../../components/SettingsDialog.js";
import { settingsSections as crewSections } from "../../slots/settings.js";
import { webApi } from "./api.js";
import { ImageLightbox, type LightboxImage } from "./ImageLightbox.js";
import { githubRefOf, resolveSettingsSection, settingsLinkSection, summarizeLink } from "./text.js";
import { t, useT } from "../../locales/use-locale.js";
import { Popover, rectOf } from "../../../ui/index.js";

/** How long a pointer rests on a link before its card opens. */
export const HOVER_DELAY_MS = 300;

function errorText(error: unknown, fallback: string): string {
  return error instanceof Error ? error.message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "") : fallback;
}

const githubRefs = new Map<string, Promise<GithubRefInfo | null>>();

/** Asks the host once per ref (per window) whether a GitHub number is an issue or a pull request. */
function lookupGithubRef(ref: { owner: string; repo: string; number: number }): Promise<GithubRefInfo | null> {
  const key = `${ref.owner}/${ref.repo}#${ref.number}`.toLowerCase();
  let pending = githubRefs.get(key);
  if (!pending) {
    pending = webApi.githubRef(ref.owner, ref.repo, ref.number).catch(() => null);
    githubRefs.set(key, pending);
    // A miss (not connected, offline) is asked again on a later hover.
    void pending.then((info) => { if (!info) githubRefs.delete(key); });
  }
  return pending;
}

/** Locale keys of a GitHub issue or pull request state. */
const STATE_LABEL: Record<GithubRefInfo["state"], string> = { open: "chatui.link.open", closed: "chatui.link.closed", merged: "chatui.link.merged" };

/** The hover card title of a GitHub number: "Pull request 12" or "Issue 12" once GitHub says, else "#12". */
export function githubRefTitle(number: number, kind: "issues" | "pull", info: GithubRefInfo | null): string {
  const id = String(number);
  if (info) return t(info.kind === "pull" ? "chatui.link.pull" : "chatui.link.issue", { id });
  return kind === "pull" ? t("chatui.link.pull", { id }) : `#${number}`;
}

/** A link in a reply. https opens in the browser; a hover (300 ms) or keyboard focus shows a static card. */
export function WebLink({ href, children }: { href: string; children: ReactNode }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [ref, setRef] = useState<GithubRefInfo | null>(null);
  const link = useRef<HTMLAnchorElement>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const id = useId();
  useEffect(() => () => clearTimeout(timer.current), []);
  const github = githubRefOf(href);
  useEffect(() => {
    if (!open || !github || ref) return;
    let live = true;
    void lookupGithubRef(github).then((info) => { if (live && info) setRef(info); });
    return () => { live = false; };
  }, [open, github?.owner, github?.repo, github?.number]);
  const summary = summarizeLink(href);
  if (!/^https:\/\//i.test(href) || !summary) return <span className="md-link-inert" title={href}>{children}</span>;
  if (github) {
    summary.title = githubRefTitle(github.number, github.kind, ref);
    if (ref) summary.detail = `${t(STATE_LABEL[ref.state])} \u00b7 ${ref.title}`;
  }
  const show = (delay: number) => { clearTimeout(timer.current); timer.current = setTimeout(() => setOpen(true), delay); };
  const hide = () => { clearTimeout(timer.current); setOpen(false); };
  return <span className="md-link-wrap" onMouseEnter={() => show(HOVER_DELAY_MS)} onMouseLeave={hide}>
    <a
      ref={link}
      href={href}
      className="md-link"
      data-github-kind={ref?.kind}
      aria-describedby={open ? id : undefined}
      onFocus={() => show(0)}
      onBlur={hide}
      onKeyDown={(event) => { if (event.key === "Escape") hide(); }}
      onClick={(event) => { event.preventDefault(); setError(null); void webApi.openLink(href).catch((reason) => setError(errorText(reason, t("chatui.link.openFailed")))); }}
    >{children}</a>
    {/* In a portal at fixed coordinates, flipped above the link when it does not fit: the transcript never clips it. */}
    {open && link.current && <Popover anchor={rectOf(link.current)} dismissible={false} close={hide} className="md-hovercard">
      <span id={id} role="tooltip" className="md-hovercard-body">
        <span className="md-hovercard-title">{summary.title}</span>
        <span className="md-hovercard-place">{summary.place}</span>
        {summary.detail && <span className={ref ? "md-hovercard-text" : "md-hovercard-detail"}>{summary.detail}</span>}
      </span>
    </Popover>}
    {error && <span role="status" className="md-inline-error"> {error}</span>}
  </span>;
}

/** The Settings section ids a link can open: the app's own, then Crew's (`crew-<feature>`). */
function knownSections(): { builtIn: readonly string[]; extra: string[] } {
  return { builtIn: builtInSections, extra: crewSections.entries().map((entry) => `crew-${entry.id}`) };
}

/**
 * An app-settings link (`exp-code://settings/<section>`): opens Settings at that section. A section
 * the app does not have shows as plain text.
 */
export function SettingsLink({ href, children }: { href: string; children: ReactNode }) {
  const t = useT();
  const name = settingsLinkSection(href);
  const { builtIn, extra } = knownSections();
  const section = name ? resolveSettingsSection(name, builtIn, extra) : null;
  if (!section) return <span className="md-link-inert" title={t("chatui.link.noSettings")}>{children}</span>;
  return <button type="button" className="md-link md-settings-link" title={t("chatui.link.openSettings")} onClick={(event) => openSettings(section, event.currentTarget)}>
    {children}
  </button>;
}

/** An image in a reply. data: images show at once; https images wait for "Load image" and load through the app. */
export function GatedImage({ src, alt }: { src: string; alt: string }) {
  const t = useT();
  const [state, setState] = useState<{ kind: "idle" } | { kind: "loading" } | { kind: "ready"; url: string } | { kind: "error"; message: string }>(
    /^data:image\//i.test(src) ? { kind: "ready", url: src } : { kind: "idle" },
  );
  let host = "";
  try { host = new URL(src).hostname; } catch { /* not a URL */ }
  if (state.kind === "ready") return <ReadyImage url={state.url} source={src} alt={alt} />;
  if (!/^https:\/\//i.test(src) || !host) {
    return <span className="md-image-gate" title={src}><ImageOff size={13} aria-hidden /><span>{alt ? t("chatui.image.notShownAlt", { alt }) : t("chatui.image.notShown")}</span></span>;
  }
  const load = () => {
    setState({ kind: "loading" });
    webApi.loadImage(src).then((url) => setState({ kind: "ready", url }), (error) => setState({ kind: "error", message: errorText(error, t("chatui.image.failed")) }));
  };
  return <span className="md-image-gate">
    <ImageOff size={13} aria-hidden />
    <span className="md-image-host">{alt ? `${alt} \u00b7 ` : ""}{host}</span>
    <button type="button" className="md-link-button" disabled={state.kind === "loading"} onClick={load} aria-label={t("chatui.image.loadFrom", { host })}>
      {state.kind === "loading" ? t("chatui.image.loading") : state.kind === "error" ? t("chatui.filePane.tryAgain") : t("chatui.image.load")}
    </button>
    {state.kind === "error" && <span role="status" className="md-inline-error">{state.message}</span>}
  </span>;
}

/** A shown picture of a reply: a click opens the lightbox over the message's loaded pictures. */
function ReadyImage({ url, source, alt }: { url: string; source: string; alt: string }) {
  const [open, setOpen] = useState<{ images: LightboxImage[]; start: number } | null>(null);
  return <>
    <img className="md-image" src={url} alt={alt} data-source={source} data-lightbox="" role="button" tabIndex={0}
      onClick={(event) => setOpen(lightboxOf(event.currentTarget))}
      onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); setOpen(lightboxOf(event.currentTarget)); } }} />
    {open && <ImageLightbox images={open.images} start={open.start} close={() => setOpen(null)} />}
  </>;
}
/** The loaded pictures of the message `image` is in, and where `image` sits among them. */
function lightboxOf(image: HTMLImageElement): { images: LightboxImage[]; start: number } {
  const all = [...(image.closest("[data-message]") ?? image.parentElement ?? image).querySelectorAll<HTMLImageElement>("img.md-image[data-lightbox]")];
  const list = all.length ? all : [image];
  return { images: list.map((entry) => ({ url: entry.src, source: entry.dataset.source ?? entry.src, alt: entry.alt })), start: Math.max(0, list.indexOf(image)) };
}

/** A local file path; opens through `onOpenFile` when the chat offers it. */
export function FileLink({ path, label, code, onOpenFile }: { path: string; label: string; code?: boolean; onOpenFile?(path: string): void }) {
  const t = useT();
  if (!onOpenFile) return code ? <code className="md-code-inline">{label}</code> : <>{label}</>;
  return <button type="button" className={code ? "md-file md-code-inline" : "md-file"} title={t("chatui.files.openPath", { path })} onClick={() => onOpenFile(path)}>
    {!code && <FileText size={12} aria-hidden />}{label}
  </button>;
}

/** ||hidden text|| with Reveal / Hide. */
export function Spoiler({ children }: { children: ReactNode }) {
  const t = useT();
  const [shown, setShown] = useState(false);
  return <span className="md-spoiler" data-shown={shown || undefined}>
    <span className="md-spoiler-text" aria-hidden={!shown}>{children}</span>
    <button type="button" className="md-spoiler-toggle" aria-label={shown ? t("chatui.spoiler.hideLabel") : t("chatui.spoiler.revealLabel")} onClick={() => setShown(!shown)}>{shown ? t("chatui.spoiler.hide") : t("chatui.spoiler.reveal")}</button>
  </span>;
}
