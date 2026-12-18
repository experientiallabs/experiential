import { useEffect, useRef, useState } from "react";
import { Copy, Download, FolderOpen, LoaderCircle, Maximize2, Pause, Pencil, Play } from "lucide-react";
import { clock, type VoiceNote } from "../../../../crew-media.js";
import type { RunEvent, Turn } from "../../../../shared.js";
import type { ToolView } from "../../../events.js";
import { useModelName } from "../../../components/ModelPicker.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { blobUrl, problemText, useMediaSettings, voiceApi } from "./api.js";
import { t, useT } from "../../locales/use-locale.js";
import { openMediaBeside } from "../knowledge-slots/panes.js";
import { chatMedia, mediaOf, openViewer, progressOf, useMediaUrl, type MediaItem } from "./media-store.js";

const fileName = (path: string) => path.split("/").at(-1) ?? path;

/** Play, pause, seek and time for a voice note or a spoken clip. */
export function AudioPlayer({ src, label, seconds }: { src: string | null; label: string; seconds?: number }) {
  const audio = useRef<HTMLAudioElement>(null);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [length, setLength] = useState(seconds ?? 0);
  const [failed, setFailed] = useState(false);
  const t = useT();
  return <div className="crew-audio">
    <button type="button" className="crew-audio-play" disabled={!src || failed} aria-label={playing ? t("voice.media.pause", { label }) : t("voice.media.play", { label })}
      onClick={() => { const element = audio.current; if (!element) return; if (element.paused) void element.play().catch(() => setFailed(true)); else element.pause(); }}>
      {!src ? <LoaderCircle size={14} className="animate-spin" /> : playing ? <Pause size={14} /> : <Play size={14} />}
    </button>
    <input type="range" className="crew-audio-seek" aria-label={t("voice.media.seek", { label })} min={0} max={length || 1} step={0.1} value={time} disabled={!src || !length}
      onChange={(event) => { if (audio.current) audio.current.currentTime = Number(event.target.value); setTime(Number(event.target.value)); }} />
    <span className="crew-audio-time">{failed ? t("voice.media.cannotPlay") : `${clock(time)} / ${clock(length)}`}</span>
    {src && <audio ref={audio} src={src} preload="metadata" onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => { setPlaying(false); setTime(0); }}
      onTimeUpdate={(event) => setTime(event.currentTarget.currentTime)} onError={() => setFailed(true)}
      onLoadedMetadata={(event) => { if (Number.isFinite(event.currentTarget.duration)) setLength(event.currentTarget.duration); }} />}
  </div>;
}

function Actions({ view, item, edit }: { view: CrewView; item: MediaItem; edit?: boolean }) {
  const [copied, setCopied] = useState<string | null>(null);
  const t = useT();
  const conversationId = view.conversationId;
  if (!conversationId) return null;
  const report = (error: unknown) => view.report(problemText(error));
  return <div className="crew-media-actions">
    <button type="button" className="crew-footer-button" aria-label={t("voice.common.openName", { name: fileName(item.path) })} title={t("voice.media.fullView")} onClick={() => openViewer(conversationId, chatMedia(view.turns), item.path)}><Maximize2 size={14} /></button>
    {item.kind === "image" && <button type="button" className="crew-footer-button" aria-label={t("voice.viewer.copyImage")} title={copied ?? t("voice.viewer.copyImage")}
      onClick={() => void voiceApi.copyImage(conversationId, item.path).then(() => { setCopied(t("voice.viewer.copied")); setTimeout(() => setCopied(null), 1500); }, () => view.report(t("voice.media.copyFailed")))}><Copy size={14} /></button>}
    <button type="button" className="crew-footer-button" aria-label={item.kind === "video" ? t("voice.media.downloadClip") : t("voice.common.download")} title={t("voice.common.download")}
      onClick={() => void voiceApi.saveMedia(conversationId, item.path).catch(report)}><Download size={14} /></button>
    {edit && <button type="button" className="crew-footer-button" aria-label={t("voice.media.editImage")} title={t("voice.media.editTitle")}
      onClick={() => view.insert(t("voice.media.editPrompt", { path: item.path }))}><Pencil size={14} /></button>}
    <button type="button" className="crew-footer-button" aria-label={t("voice.common.showInFolder")} title={t("voice.common.showInFolder")}
      onClick={() => void window.desktop.reveal(conversationId, item.path).catch(report)}><FolderOpen size={14} /></button>
    {copied && <span role="status" className="text-xs text-muted">{copied}</span>}
  </div>;
}

function ImageMedia({ view, item, label }: { view: CrewView; item: MediaItem; label?: string }) {
  const [retry, setRetry] = useState(0);
  const { url, problem } = useMediaUrl(view.conversationId, item.path, retry);
  const modelName = useModelName();
  const t = useT();
  const [width, height] = (item.size ?? "1024x1024").split("x").map(Number);
  const named = label ?? t("voice.media.generatedImage", { name: fileName(item.path) });
  return <figure className="crew-media" aria-label={named}>
    <button type="button" className="crew-media-frame" style={{ aspectRatio: `${width || 1} / ${height || 1}` }} disabled={!url}
      aria-label={t("voice.common.openName", { name: fileName(item.path) })} onClick={() => view.conversationId && openViewer(view.conversationId, chatMedia(view.turns), item.path)}>
      {url ? <img src={url} alt={named} />
        : problem ? <span className="crew-media-note">{t("voice.media.imageFailed")} <span className="underline" role="button" tabIndex={0} onClick={(event) => { event.stopPropagation(); setRetry(retry + 1); }}>{t("voice.common.retry")}</span></span>
          : <span className="crew-media-note">{t("voice.common.loadingName", { name: fileName(item.path) })}</span>}
    </button>
    <figcaption>{item.model ? <span title={item.model}>{modelName(item.model)}</span> : <span className="truncate">{fileName(item.path)}</span>}{item.frames ? <span>{t("voice.media.gifFrames", { count: item.frames })}</span> : item.size && <span>{item.size}</span>}<Actions view={view} item={item} edit={!item.frames} /></figcaption>
  </figure>;
}

/** "about 33 credits" for $0.33 (1 credit = 1 cent). */
const creditsOf = (usd: number, estimated?: boolean) => t(estimated ? "voice.media.aboutCredits" : "voice.common.credits", { count: Math.max(1, Math.round(usd * 100)) });

function VideoMedia({ view, item, firstClip }: { view: CrewView; item: MediaItem; firstClip?: boolean }) {
  const t = useT();
  // A clip is read only when the person asks to play it (clips are large).
  const [requested, setRequested] = useState(false);
  const { url, problem } = useMediaUrl(requested ? view.conversationId : null, item.path);
  const modelName = useModelName();
  const settings = useMediaSettings();
  return <figure className="crew-media" aria-label={t("voice.media.generatedClip", { name: fileName(item.path) })}>
    <div className="crew-media-frame" style={{ aspectRatio: "16 / 9" }}>
      {!requested ? <span className="crew-media-note crew-media-request">
          <button type="button" className="button" onClick={() => setRequested(true)}><Play size={14} aria-hidden="true" />{t("knowledge.media.loadVideo")}</button>
          <span>{t("knowledge.media.onRequest")}</span>
          {view.conversationId && <button type="button" className="crew-card-link" onClick={() => openMediaBeside(view.conversationId!, item)}>{t("knowledge.media.playBeside")}</button>}
        </span>
        : url ? <video src={url} controls autoPlay preload="metadata" aria-label={t("voice.viewer.clip", { name: fileName(item.path) })} />
        : <span className="crew-media-note">{problem ? t("knowledge.media.unplayable") : t("voice.common.loadingName", { name: fileName(item.path) })}</span>}
    </div>
    <figcaption>{item.model ? <span title={item.model}>{modelName(item.model)}</span> : <span className="truncate">{fileName(item.path)}</span>}{item.seconds !== undefined && <span>{t("voice.common.seconds", { seconds: item.seconds })}</span>}{item.size && <span>{item.size}</span>}
      {item.costUsd !== undefined && <span title={item.costEstimated ? t("voice.media.estimated") : undefined}>{creditsOf(item.costUsd, item.costEstimated)}</span>}<Actions view={view} item={item} /></figcaption>
    {firstClip && <p className="crew-media-notice">{t("voice.media.firstClip", { count: settings.videoDailyCredits })}</p>}
  </figure>;
}

function AudioMedia({ view, item }: { view: CrewView; item: MediaItem }) {
  const { url } = useMediaUrl(view.conversationId, item.path);
  const modelName = useModelName();
  const t = useT();
  return <figure className="crew-media" aria-label={t("voice.media.speechName", { name: fileName(item.path) })}>
    <AudioPlayer src={url} label={t("voice.media.speech")} seconds={item.seconds} />
    <figcaption>{item.model ? <span title={item.model}>{modelName(item.model)}</span> : <span className="truncate">{fileName(item.path)}</span>}{item.voice && <span>{item.voice}</span>}<Actions view={view} item={item} /></figcaption>
  </figure>;
}

function TranscriptMedia({ item }: { item: MediaItem }) {
  const t = useT();
  return <details className="crew-media crew-transcript" aria-label={t("voice.media.transcriptName", { name: fileName(item.path) })}>
    <summary>{t("voice.media.transcript")} <span>{fileName(item.path)}</span></summary>
    <p>{item.text || t("voice.media.noSpeech")}</p>
  </details>;
}

/** Locale keys per media tool: while it works, when it fails, and when its run ended first. */
const MAKING: Record<string, string> = { generate_image: "voice.media.making.image", edit_image: "voice.media.making.edit", generate_video: "voice.media.making.video", speak: "voice.media.making.speak", transcribe: "voice.media.making.transcribe" };
const NOT_MADE: Record<string, string> = { generate_image: "voice.media.notMade.image", edit_image: "voice.media.notMade.edit", generate_video: "voice.media.notMade.video", speak: "voice.media.notMade.speak", transcribe: "voice.media.notMade.transcribe" };
const STALLED: Record<string, string> = { generate_image: "voice.media.stalled.image", edit_image: "voice.media.stalled.image", generate_video: "voice.media.stalled.video", speak: "voice.media.stalled.speak", transcribe: "voice.media.stalled.transcribe" };
const toolText = (keys: Record<string, string>, tool: string) => keys[tool] ? t(keys[tool]) : "";

function Elapsed({ since }: { since: number }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => { const timer = setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(timer); }, []);
  return <span>{clock(Math.max(0, (now - since) / 1000))}</span>;
}

/** The card a media tool call shows in the transcript: making, done, failed or stalled. */
export function MediaToolCard({ tool, toolId, turn, running, view }: { tool: ToolView; toolId: string; turn: Turn; running: boolean; view: CrewView }) {
  const items = mediaOf(turn, toolId);
  const firstClip = useFirstClip();
  // Working files (save_as) show small in the strip under the reply, not as cards.
  if (typeof tool.args.save_as === "string" && !(tool.done && tool.error)) return null;
  // A price quote makes nothing.
  if (tool.name === "generate_video" && tool.args.quote === true && tool.done && !tool.error) return <p className="crew-media-line" role="status">{tool.output.split("\n")[0]}</p>;
  const prompt = typeof tool.args.prompt === "string" ? tool.args.prompt : typeof tool.args.text === "string" ? tool.args.text : "";
  if (!tool.done) {
    const started = turn.events.find((event) => event.type === "tool_start" && event.id === toolId)?.ts ?? Date.now();
    const progress = progressOf(turn, toolId);
    if (!running) return <p className="crew-media-line" role="status">{toolText(STALLED, tool.name)}</p>;
    return <section className="crew-media crew-media-making" aria-label={toolText(MAKING, tool.name)}>
      <div className="flex items-center gap-2 text-[13px]"><LoaderCircle size={14} className="animate-spin text-muted" /><span>{toolText(MAKING, tool.name)}</span>
        {tool.name === "generate_video" && <span className="ml-auto flex gap-3 text-xs text-muted">{progress && <span>{Math.round(progress.percent)}%</span>}<Elapsed since={started} /></span>}</div>
      {prompt && <p className="crew-media-prompt">{prompt}</p>}
      {tool.name === "generate_video" && <p className="text-xs text-muted">{t("voice.media.clipTakes")}</p>}
    </section>;
  }
  if (tool.error || items.length === 0) {
    const reason = tool.output.split("\n")[0]?.trim();
    return <p className="crew-media-line" role="alert"><span className="text-danger">{toolText(NOT_MADE, tool.name)}</span>{reason && <span className="text-muted"> {reason}</span>}</p>;
  }
  return <div className="crew-media-group">{items.map((item) =>
    item.kind === "image" ? <ImageMedia key={item.path} view={view} item={item} />
      : item.kind === "video" ? <VideoMedia key={item.path} view={view} item={item} firstClip={firstClip === `${turn.id}:${toolId}`} />
        : item.kind === "audio" ? <AudioMedia key={item.path} view={view} item={item} />
          : <TranscriptMedia key={item.path} item={item} />)}</div>;
}

/**
 * Pictures a tool without its own card returned (a connector's chart or screenshot): the host saved
 * them in the chat's folder and the tool's end event lists them. Shown like generated images.
 */
export function ToolImagesCard({ event, view }: { event: RunEvent; view: CrewView }) {
  const t = useT();
  if (event.type !== "tool_end" || event.isError) return null;
  const images = ((event.media ?? []) as MediaItem[]).filter((item) => item.kind === "image");
  if (!images.length) return null;
  return <div className="crew-media-group">{images.map((item) =>
    <ImageMedia key={item.path} view={view} item={item} label={t("voice.toolImage", { source: item.model || event.name, name: fileName(item.path) })} />)}</div>;
}

/** A voice note a bot sent: a player with its words under a Transcript toggle. */
export function VoiceNoteCard({ tool, running }: { tool: ToolView; running: boolean }) {
  const id = /Voice note ([0-9a-f-]{36}) attached/.exec(tool.output)?.[1];
  const [state, setState] = useState<{ note: VoiceNote; url: string } | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => {
    if (!id) return;
    let current = true, url: string | null = null;
    void voiceApi.voiceNote(id).then(({ note, audio, mimeType }) => { url = blobUrl(audio, mimeType); if (current) setState({ note, url }); }, (error) => { if (current) setProblem(problemText(error)); });
    return () => { current = false; if (url) URL.revokeObjectURL(url); };
  }, [id]);
  if (!tool.done) return running ? <p className="crew-media-line" role="status"><LoaderCircle size={13} className="mr-2 inline animate-spin" />{t("voice.media.recordingNote")}</p> : null;
  if (tool.error || !id) return <p className="crew-media-line" role="alert"><span className="text-danger">{t("voice.media.noteNotSent")}</span> <span className="text-muted">{tool.output.split("\n")[0]}</span></p>;
  const text = typeof tool.args.text === "string" ? tool.args.text : state?.note.text ?? "";
  return <section className="crew-media crew-voice-note" aria-label={t("voice.media.note")}>
    {problem ? <p className="text-xs text-muted">{problem}</p> : <AudioPlayer src={state?.url ?? null} label={t("voice.media.voiceNote")} />}
    <details className="crew-transcript"><summary>{t("voice.media.transcript")}</summary><p>{text}</p></details>
  </section>;
}

const KINDS: Record<string, MediaItem["kind"]> = { png: "image", jpg: "image", jpeg: "image", gif: "image", webp: "image", mp4: "video", webm: "video",
  mp3: "audio", wav: "audio", ogg: "audio", m4a: "audio", flac: "audio", aac: "audio" };

/** A file a bot showed with attach_file, at full size. */
export function AttachedFileCard({ tool, running, view }: { tool: ToolView; running: boolean; view: CrewView }) {
  const path = typeof tool.args.path === "string" ? tool.args.path.replace(/^\.\//, "") : "";
  if (!tool.done) return running ? <p className="crew-media-line" role="status"><LoaderCircle size={13} className="mr-2 inline animate-spin" />{t("voice.media.opening", { name: fileName(path) })}</p> : null;
  if (tool.error) return <p className="crew-media-line" role="alert"><span className="text-danger">{t("voice.media.fileNotShown")}</span> <span className="text-muted">{tool.output.split("\n")[0]}</span></p>;
  const kind = KINDS[path.split(".").at(-1)?.toLowerCase() ?? ""] ?? "image";
  const item: MediaItem = { kind, path, mimeType: "", bytes: 0, model: "" };
  return kind === "image" ? <ImageMedia view={view} item={item} /> : kind === "video" ? <VideoMedia view={view} item={item} /> : <AudioMedia view={view} item={item} />;
}

/** The tool call that made the first clip ever: it carries the one-time note about what clips cost. */
let firstClipId: string | null | undefined;
function useFirstClip(): string | null {
  const [id, setId] = useState<string | null>(firstClipId ?? null);
  const [version, setVersion] = useState(0);
  // The host counts a run's clips when it ends, then says so.
  useCrewFeatureEvent("voice", "clips", () => { firstClipId = undefined; setVersion((value) => value + 1); });
  useEffect(() => {
    if (firstClipId !== undefined) { setId(firstClipId); return; }
    void voiceApi.clipSpend().then((spend) => { firstClipId = spend.firstClip ? `${spend.firstClip.runId}:${spend.firstClip.toolId}` : null; setId(firstClipId); }, () => {});
  }, [version]);
  return id;
}
/** Rereads the first clip after a run that may have made it. */
export const refreshFirstClip = () => { firstClipId = undefined; };

/** Working files a reply saved (save_as), small in one row: making, made and not made. */
export function WorkingFiles({ turn, running, view }: { turn: Turn; running: boolean; view: CrewView }) {
  const calls = turn.events.flatMap((event) => event.type === "tool_start" && ["generate_image", "edit_image", "generate_video", "speak"].includes(event.name) && typeof event.args.save_as === "string" ? [event] : []);
  if (!calls.length) return null;
  const ends = new Map(turn.events.flatMap((event) => event.type === "tool_end" ? [[event.id, event] as const] : []));
  const made = calls.flatMap((call) => { const end = ends.get(call.id); return end && !end.isError ? (end.media ?? []) as MediaItem[] : []; });
  const failed = calls.filter((call) => ends.get(call.id)?.isError).length;
  const pending = calls.filter((call) => !ends.has(call.id)).length;
  const conversationId = view.conversationId;
  return <section className="crew-working" aria-label={t("voice.media.workingFiles")}>
    <p className="text-xs text-muted">{pending && running
      ? failed ? t("voice.media.makingFilesFailed", { made: made.length, total: calls.length, failed }) : t("voice.media.makingFiles", { made: made.length, total: calls.length })
      : failed ? t("voice.media.filesFailed", { count: made.length, failed }) : t("voice.media.files", { count: made.length })}</p>
    <div className="crew-working-row">{made.map((item) => <WorkingThumb key={item.path} item={item} open={() => conversationId && openViewer(conversationId, chatMedia(view.turns), item.path)} conversationId={conversationId} />)}</div>
  </section>;
}

function WorkingThumb({ item, open, conversationId }: { item: MediaItem; open: () => void; conversationId: string | null }) {
  const { url } = useMediaUrl(conversationId, item.path);
  const name = fileName(item.path);
  return <button type="button" className="crew-working-file" title={name} aria-label={t("voice.common.openName", { name })} onClick={item.kind === "audio" ? undefined : open}>
    {item.kind === "image" && url ? <img src={url} alt="" /> : item.kind === "video" && url ? <video src={url} muted preload="metadata" /> : <span className="crew-working-name">{name}</span>}
  </button>;
}

/** A bot's interactive widget, in a sandbox with no access to the app or the network. */
export function WidgetCard({ tool, running }: { tool: ToolView; running: boolean }) {
  const id = /Widget ([0-9a-f-]{36}) shown/.exec(tool.output)?.[1];
  const [meta, setMeta] = useState<{ title: string; height: number } | null>(null);
  useEffect(() => { if (id) void voiceApi.widget(id).then(({ title, height }) => setMeta({ title, height }), () => setMeta(null)); }, [id]);
  if (!tool.done) return running ? <p className="crew-media-line" role="status"><LoaderCircle size={13} className="mr-2 inline animate-spin" />{t("voice.media.buildingWidget")}</p> : null;
  if (tool.error || !id) return <p className="crew-media-line" role="alert"><span className="text-danger">{t("voice.media.widgetNotShown")}</span> <span className="text-muted">{tool.output.split("\n")[0]}</span></p>;
  const title = meta?.title ?? (typeof tool.args.title === "string" ? tool.args.title : t("voice.media.widget"));
  return <figure className="crew-media crew-widget" aria-label={t("voice.media.widgetNamed", { title })}>
    <iframe title={title} src={`exp-code://frame/voice/${id}`} sandbox="allow-scripts" referrerPolicy="no-referrer" style={{ height: meta?.height ?? 320 }} />
    <figcaption><span>{title}</span></figcaption>
  </figure>;
}
