import { useEffect, useRef, useState } from "react";
import { ChevronRight, Copy, Download, FileText, FolderOpen, LoaderCircle, Maximize2, MoreHorizontal, Pause, Pencil, Play } from "lucide-react";
import { clock, VOICE_FEATURE, type VoiceNote, WIDGET_MAX_HEIGHT, widgetHeight } from "../../../../crew-media.js";
import type { RunEvent, Turn } from "../../../../shared.js";
import type { ToolView } from "../../../events.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { Button, Card, creditsLabel, formatCredits, IconButton, Menu, ModelName, useMenu, useToast, useUiText, type MenuEntry } from "../../../ui/index.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { blobUrl, canCopyImage, problemText, useMediaSettings, voiceApi } from "./api.js";
import { t, useT } from "../../locales/use-locale.js";
import { openFileBeside, openMediaBeside } from "../knowledge-slots/panes.js";
import { chatMedia, mediaOf, openViewer, progressOf, useMediaUrl, type MediaItem } from "./media-store.js";
import { parseClipQuote, sizeLabel } from "./quote.js";
import { callActive } from "./call-store.js";
import { attachChatPicture } from "./Attachments.js";

const fileName = (path: string) => path.split("/").at(-1) ?? path;
/** Before a player knows its length: a placeholder in the shape of "0:00". */
export const UNKNOWN_TIME = "-:--";
/** Whole credits of a cost in dollars, at least one (1 credit = 1 US cent). */
const creditsOfUsd = (usd: number) => Math.max(1, Math.round(usd * 100));

/** Play, pause, seek and time for a voice note or a spoken clip. */
export function AudioPlayer({ src, label, seconds }: { src: string | null; label: string; seconds?: number }) {
  const audio = useRef<HTMLAudioElement>(null);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [length, setLength] = useState(seconds ?? 0);
  const [failed, setFailed] = useState(false);
  // One sound at a time: during a call a voice note stays paused and says why.
  const [refused, setRefused] = useState(false);
  useEffect(() => { if (!refused) return; const timer = setTimeout(() => setRefused(false), 4000); return () => clearTimeout(timer); }, [refused]);
  const t = useT();
  const fill = length ? `${Math.min(100, (time / length) * 100)}%` : "0%";
  return <div className="crew-audio">
    <IconButton className="crew-audio-play" disabled={!src || failed} label={playing ? t("voice.media.pause", { label }) : t("voice.media.play", { label })}
      icon={!src ? <LoaderCircle size={14} className="animate-spin" /> : playing ? <Pause size={14} className="fill-current" /> : <Play size={14} className="fill-current" />}
      onClick={() => {
        const element = audio.current;
        if (!element) return;
        if (!element.paused) { element.pause(); return; }
        if (callActive()) { setRefused(true); return; }
        void element.play().catch(() => setFailed(true));
      }} />
    <input type="range" className="crew-audio-seek" style={{ "--crew-seek-fill": fill } as React.CSSProperties} aria-label={t("voice.media.seek", { label })}
      min={0} max={length || 1} step={0.1} value={time} disabled={!src || !length}
      onChange={(event) => { if (audio.current) audio.current.currentTime = Number(event.target.value); setTime(Number(event.target.value)); }} />
    <span className="crew-audio-time" role={refused ? "status" : undefined}>{refused ? t("voice.media.noteDuringCall") : failed ? t("voice.media.cannotPlay") : length ? `${clock(time)} / ${clock(length)}` : UNKNOWN_TIME}</span>
    {src && <audio ref={audio} src={src} preload="metadata" onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => { setPlaying(false); setTime(0); }}
      onTimeUpdate={(event) => setTime(event.currentTarget.currentTime)} onError={() => setFailed(true)}
      onLoadedMetadata={(event) => { if (Number.isFinite(event.currentTarget.duration)) setLength(event.currentTarget.duration); }} />}
  </div>;
}

/** Open, then a "..." menu with the rest: shown on hover or keyboard focus of the card. */
function Actions({ view, item, edit }: { view: CrewView; item: MediaItem; edit?: boolean }) {
  const t = useT();
  const words = useUiText();
  const toast = useToast();
  const menu = useMenu();
  const conversationId = view.conversationId;
  if (!conversationId) return null;
  const report = (error: unknown) => view.report(problemText(error));
  const entries: MenuEntry[] = [
    ...(canCopyImage(item) ? [{ id: "copy", label: t("voice.viewer.copyImage"), icon: <Copy size={16} />,
      run: () => void voiceApi.copyImage(conversationId, item.path).then(() => toast.push(t("voice.viewer.copied")), () => view.report(t("voice.media.copyFailed"))) }] : []),
    { id: "download", label: item.kind === "video" ? t("voice.media.downloadClip") : t("voice.common.download"), icon: <Download size={16} />,
      run: () => void voiceApi.saveMedia(conversationId, item.path).then((saved) => { if (saved) toast.push(t("voice.viewer.downloaded")); }, report) },
    // Edit image puts the picture itself on the next message; the bot reads it from attachments/.
    ...(edit ? [{ id: "edit", label: t("voice.media.editImage"), icon: <Pencil size={16} />, run: () => void attachChatPicture(view, item.path).catch(report) }] : []),
    { id: "reveal", label: t("voice.common.showInFolder"), icon: <FolderOpen size={16} />, run: () => void window.desktop.reveal(conversationId, item.path).catch(report) },
  ];
  return <div className="crew-media-actions">
    {item.kind !== "audio" && <IconButton size={24} label={t("voice.media.fullView")} icon={<Maximize2 size={14} />} onClick={() => openViewer(conversationId, chatMedia(view.turns), item.path)} />}
    <IconButton size={24} label={words.more} aria-haspopup="menu" aria-expanded={menu.anchor !== null} icon={<MoreHorizontal size={14} />} onClick={(event) => menu.toggle(event.currentTarget)} />
    {menu.anchor && <Menu label={words.more} anchor={menu.anchor} close={menu.close} align="end" entries={entries} />}
  </div>;
}

/** Facts under a picture or clip, split by middle dots: model, length, size, cost. */
function Facts({ parts }: { parts: (React.ReactNode | null | false | undefined)[] }) {
  const shown = parts.filter((part) => part !== null && part !== false && part !== undefined && part !== "");
  return <span className="crew-media-facts">{shown.map((part, index) => <span key={index}>{part}</span>)}</span>;
}

/** A card frame with one muted line and an action, at the media's shape: a load or make that failed. */
function Missing({ ratio, line, action }: { ratio: string; line: string; action?: { label: string; run(): void } }) {
  return <div className="crew-media-frame crew-media-missing" style={{ aspectRatio: ratio }}>
    <span className="crew-media-note">{line}</span>
    {action && <Button size="sm" variant="ghost" onClick={action.run}>{action.label}</Button>}
  </div>;
}

function ImageMedia({ view, item, label }: { view: CrewView; item: MediaItem; label?: string }) {
  const [retry, setRetry] = useState(0);
  const { url, problem } = useMediaUrl(view.conversationId, item.path, retry);
  const t = useT();
  const [width, height] = (item.size ?? "1024x1024").split("x").map(Number);
  const ratio = `${width || 1} / ${height || 1}`;
  const named = label ?? t("voice.media.generatedImage", { name: fileName(item.path) });
  useEffect(() => { if (problem) console.warn(`[voice] ${item.path}: ${problem}`); }, [problem, item.path]);
  return <Card as="figure" padding="compact" className="crew-media" aria-label={named}>
    {problem ? <Missing ratio={ratio} line={t("voice.media.imageFailed")} action={{ label: t("voice.common.retry"), run: () => setRetry(retry + 1) }} />
      : <button type="button" className="crew-media-frame" style={{ aspectRatio: ratio }} disabled={!url}
        aria-label={t("voice.common.openName", { name: fileName(item.path) })} onClick={() => view.conversationId && openViewer(view.conversationId, chatMedia(view.turns), item.path)}>
        {url ? <img src={url} alt={named} /> : <LoaderCircle size={16} className="animate-spin text-muted" aria-label={t("voice.common.loading")} />}
      </button>}
    <figcaption><Facts parts={[item.model ? <ModelName id={item.model} /> : fileName(item.path), item.frames ? t("voice.media.gifFrames", { count: item.frames }) : item.size && sizeLabel(item.size)]} />
      <Actions view={view} item={item} edit={!item.frames} /></figcaption>
  </Card>;
}

/**
 * Whether this clip is the first one any bot made: it carries the one note on what clips cost.
 * The host records the first clip when its run is counted, then says "clips".
 */
function useFirstClip(conversationId: string | null, turnId: string | undefined, toolId: string | undefined): boolean {
  const [first, setFirst] = useState(false);
  const [counted, setCounted] = useState(0);
  useCrewFeatureEvent(VOICE_FEATURE, "clips", () => setCounted((value) => value + 1));
  useEffect(() => {
    if (!conversationId || !turnId || !toolId) return;
    let live = true;
    void voiceApi.clipSpend().then(({ firstClip }) => {
      if (live) setFirst(!!firstClip && firstClip.conversationId === conversationId && firstClip.runId === turnId && firstClip.toolId === toolId);
    }, () => {});
    return () => { live = false; };
  }, [conversationId, turnId, toolId, counted]);
  return first;
}

function VideoMedia({ view, item, turnId, toolId }: { view: CrewView; item: MediaItem; turnId?: string; toolId?: string }) {
  const t = useT();
  const words = useUiText();
  // A clip is read only when the person asks to play it (clips are large).
  const [requested, setRequested] = useState(false);
  const { url, problem } = useMediaUrl(requested ? view.conversationId : null, item.path);
  const settings = useMediaSettings();
  const cost = item.costUsd === undefined ? null : creditsLabel(creditsOfUsd(item.costUsd), undefined, words);
  const firstClip = useFirstClip(view.conversationId, turnId, toolId);
  const costTitle = [item.costEstimated ? t("voice.media.estimated") : "", t("voice.ui.clipLimit", { amount: creditsLabel(settings.videoDailyCredits, undefined, words) })].filter(Boolean).join(". ");
  return <Card as="figure" padding="compact" className="crew-media" aria-label={t("voice.media.generatedClip", { name: fileName(item.path) })}>
    {requested && problem ? <Missing ratio="16 / 9" line={t("knowledge.media.unplayable")} />
      : <div className="crew-media-frame" style={{ aspectRatio: "16 / 9" }}>
        {!requested ? <span className="crew-media-request">
            <Button size="sm" variant="ghost" icon={<Play size={14} aria-hidden="true" />} onClick={() => setRequested(true)}>{t("knowledge.media.loadVideo")}</Button>
            {view.conversationId && <button type="button" className="crew-card-link" onClick={() => openMediaBeside(view.conversationId!, item)}>{t("knowledge.media.playBeside")}</button>}
          </span>
          : url ? <video src={url} controls autoPlay preload="metadata" aria-label={t("voice.viewer.clip", { name: fileName(item.path) })} />
          : <LoaderCircle size={16} className="animate-spin text-muted" aria-label={t("voice.common.loading")} />}
      </div>}
    <figcaption><Facts parts={[item.model ? <ModelName id={item.model} /> : fileName(item.path), item.seconds !== undefined && t("voice.common.seconds", { seconds: item.seconds }),
      item.size && sizeLabel(item.size), cost && <span className="ui-credits" title={costTitle}>{item.costEstimated ? t("voice.ui.about", { amount: cost }) : cost}</span>]} />
      <Actions view={view} item={item} /></figcaption>
    {firstClip && <p className="crew-media-cost-note">{t("voice.media.firstClip", { count: formatCredits(settings.videoDailyCredits) })}</p>}
  </Card>;
}

function AudioMedia({ view, item }: { view: CrewView; item: MediaItem }) {
  const { url } = useMediaUrl(view.conversationId, item.path);
  const t = useT();
  return <Card as="figure" padding="compact" className="crew-media" aria-label={t("voice.media.speechName", { name: fileName(item.path) })}>
    <AudioPlayer src={url} label={t("voice.media.speech")} seconds={item.seconds} />
    <figcaption><Facts parts={[item.model ? <ModelName id={item.model} /> : fileName(item.path), item.voice]} /><Actions view={view} item={item} /></figcaption>
  </Card>;
}

/** A disclosure: "Transcript" with a chevron that turns when it opens. */
function Transcript({ text, label }: { text: string; label?: string }) {
  const t = useT();
  return <details className="crew-transcript" aria-label={label}>
    <summary><ChevronRight size={14} aria-hidden="true" />{t("voice.media.transcript")}</summary>
    <p>{text || t("voice.media.noSpeech")}</p>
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

/** A failed tool call: logged in full, shown as one plain line (in a frame for pictures and clips). */
function NotMade({ tool, line, view }: { tool: ToolView; line: string; view: CrewView }) {
  const t = useT();
  useEffect(() => { console.warn(`[voice] ${tool.name} failed: ${tool.output}`); }, [tool.name, tool.output]);
  const visual = tool.name === "generate_image" || tool.name === "edit_image" || tool.name === "generate_video";
  if (!visual) return <p className="crew-media-line text-muted" role="alert">{line}</p>;
  const size = typeof tool.args.size === "string" && /^\d+x\d+$/.test(tool.args.size) ? tool.args.size.replace("x", " / ") : tool.name === "generate_video" ? "16 / 9" : "1 / 1";
  return <Card as="figure" padding="compact" className="crew-media crew-media-failed" role="alert" aria-label={line}>
    <Missing ratio={size} line={line} action={{ label: t("voice.common.retry"), run: () => view.insert(t("voice.ui.tryAgain")) }} />
  </Card>;
}

/** The quote line a price check leaves: credits and the model's name, in the window's language. */
function QuoteLine({ output }: { output: string }) {
  const t = useT();
  const words = useUiText();
  const name = useModelName();
  const line = output.split("\n")[0] ?? "";
  const quote = parseClipQuote(line);
  const text = !quote ? line
    : quote.kind === "unpriced" ? t("voice.ui.quoteUnpriced", { seconds: quote.seconds, size: sizeLabel(quote.size), model: name(quote.model) })
      : `${t("voice.ui.quote", { amount: creditsLabel(quote.credits, undefined, words), seconds: quote.seconds, size: sizeLabel(quote.size), model: name(quote.model) })}${
        quote.overBudget === null ? "" : ` ${t("voice.ui.quoteOver", { amount: creditsLabel(quote.overBudget, undefined, words) })}`}`;
  return <p className="crew-media-line" role="status">{text}</p>;
}

/** The card a media tool call shows in the transcript: making, done, failed or stalled. */
export function MediaToolCard({ tool, toolId, turn, running, view }: { tool: ToolView; toolId: string; turn: Turn; running: boolean; view: CrewView }) {
  const items = mediaOf(turn, toolId);
  // Working files (save_as) show small in the strip under the reply, not as cards.
  if (typeof tool.args.save_as === "string" && !(tool.done && tool.error)) return null;
  // A price quote makes nothing.
  if (tool.name === "generate_video" && tool.args.quote === true && tool.done && !tool.error) return <QuoteLine output={tool.output} />;
  const prompt = typeof tool.args.prompt === "string" ? tool.args.prompt : typeof tool.args.text === "string" ? tool.args.text : "";
  if (!tool.done) {
    const started = turn.events.find((event) => event.type === "tool_start" && event.id === toolId)?.ts ?? Date.now();
    const progress = progressOf(turn, toolId);
    if (!running) return <p className="crew-media-line text-muted" role="status">{toolText(STALLED, tool.name)}</p>;
    return <Card className="crew-media crew-media-making" aria-label={toolText(MAKING, tool.name)}>
      <div className="flex items-center gap-2 text-[13px]"><LoaderCircle size={14} className="animate-spin text-muted" /><span>{toolText(MAKING, tool.name)}</span>
        {tool.name === "generate_video" && <span className="ms-auto flex gap-3 text-xs tabular-nums text-muted">{progress && <span>{Math.round(progress.percent)}%</span>}<Elapsed since={started} /></span>}</div>
      {prompt && <p className="crew-media-prompt">{prompt}</p>}
    </Card>;
  }
  if (tool.error || items.length === 0) return <NotMade tool={tool} line={toolText(NOT_MADE, tool.name)} view={view} />;
  return <div className="crew-media-group">{items.map((item) =>
    item.kind === "image" ? <ImageMedia key={item.path} view={view} item={item} />
      : item.kind === "video" ? <VideoMedia key={item.path} view={view} item={item} turnId={turn.id} toolId={toolId} />
        : item.kind === "audio" ? <AudioMedia key={item.path} view={view} item={item} />
          : <Card as="div" padding="compact" key={item.path} className="crew-media"><Transcript text={item.text ?? ""} label={t("voice.media.transcriptName", { name: fileName(item.path) })} /></Card>)}</div>;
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

/** A plain line for a tool that ended without its result: the reason is logged, not shown. */
function FailedLine({ tool, line }: { tool: ToolView; line: string }) {
  useEffect(() => { console.warn(`[voice] ${tool.name} failed: ${tool.output}`); }, [tool.name, tool.output]);
  return <p className="crew-media-line text-muted" role="alert">{line}</p>;
}

/** The voice note the app made of a reply (a voice note with every reply), under that reply. */
export function ReplyVoiceNote({ turn, view }: { turn: Turn; view: CrewView }) {
  const t = useT();
  const conversationId = view.conversationId;
  const [state, setState] = useState<{ note: VoiceNote; url: string } | null>(null);
  const [made, setMade] = useState(0);
  useCrewFeatureEvent(VOICE_FEATURE, "notes", (payload) => { if ((payload as { runId?: string }).runId === turn.id) setMade((value) => value + 1); });
  useEffect(() => {
    if (!conversationId) return;
    let current = true, url: string | null = null;
    void voiceApi.replyNote(conversationId, turn.id).then(async (note) => {
      if (!note || !current) return;
      const { audio, mimeType } = await voiceApi.voiceNote(note.id);
      url = blobUrl(audio, mimeType);
      if (current) setState({ note, url });
    }).catch(() => {});
    return () => { current = false; if (url) URL.revokeObjectURL(url); };
  }, [conversationId, turn.id, made]);
  if (!state) return null;
  return <Card padding="compact" className="crew-media crew-voice-note" aria-label={t("voice.media.note")}>
    <AudioPlayer src={state.url} label={t("voice.media.voiceNote")} />
    <Transcript text={state.note.text} />
  </Card>;
}

/** A voice note a bot sent: a player with its words under a Transcript toggle. */
export function VoiceNoteCard({ tool, running }: { tool: ToolView; running: boolean }) {
  const id = /Voice note ([0-9a-f-]{36}) attached/.exec(tool.output)?.[1];
  const [state, setState] = useState<{ note: VoiceNote; url: string } | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => {
    if (!id) return;
    let current = true, url: string | null = null;
    void voiceApi.voiceNote(id).then(({ note, audio, mimeType }) => { url = blobUrl(audio, mimeType); if (current) setState({ note, url }); }, (error) => { if (current) { console.warn(`[voice] note ${id}: ${problemText(error)}`); setProblem(problemText(error)); } });
    return () => { current = false; if (url) URL.revokeObjectURL(url); };
  }, [id]);
  if (!tool.done) return running ? <p className="crew-media-line text-muted" role="status"><LoaderCircle size={13} className="me-2 inline animate-spin" />{t("voice.media.recordingNote")}</p> : null;
  if (tool.error || !id) return <FailedLine tool={tool} line={t("voice.media.noteNotSent")} />;
  const text = typeof tool.args.text === "string" ? tool.args.text : state?.note.text ?? "";
  return <Card padding="compact" className="crew-media crew-voice-note" aria-label={t("voice.media.note")}>
    {problem ? <p className="crew-media-note">{t("voice.media.cannotPlay")}</p> : <AudioPlayer src={state?.url ?? null} label={t("voice.media.voiceNote")} />}
    <Transcript text={text} />
  </Card>;
}

const KINDS: Record<string, MediaItem["kind"]> = { png: "image", jpg: "image", jpeg: "image", gif: "image", webp: "image", mp4: "video", webm: "video",
  mp3: "audio", wav: "audio", ogg: "audio", m4a: "audio", flac: "audio", aac: "audio" };

/** A file a bot showed with attach_file, at full size. */
export function AttachedFileCard({ tool, running, view }: { tool: ToolView; running: boolean; view: CrewView }) {
  const path = typeof tool.args.path === "string" ? tool.args.path.replace(/^\.\//, "") : "";
  if (!tool.done) return running ? <p className="crew-media-line text-muted" role="status"><LoaderCircle size={13} className="me-2 inline animate-spin" />{t("voice.media.opening", { name: fileName(path) })}</p> : null;
  if (tool.error) return <FailedLine tool={tool} line={t("voice.media.fileNotShown")} />;
  const kind = KINDS[path.split(".").at(-1)?.toLowerCase() ?? ""];
  if (!kind) return <FileRow path={path} view={view} />;
  const item: MediaItem = { kind, path, mimeType: "", bytes: 0, model: "" };
  return kind === "image" ? <ImageMedia view={view} item={item} /> : kind === "video" ? <VideoMedia view={view} item={item} /> : <AudioMedia view={view} item={item} />;
}

/** Any other finished file a bot showed: one row that opens the file beside the chat (a PDF in its viewer). */
function FileRow({ path, view }: { path: string; view: CrewView }) {
  const name = fileName(path);
  const chat = view.selected;
  const conversationId = view.conversationId;
  return <button type="button" className="crew-file-row" aria-label={t("voice.common.openName", { name })} title={path}
    onClick={() => { if (chat && conversationId) openFileBeside(conversationId, { root: `${chat.kind}:${chat.id}`, path }); }}>
    <FileText size={16} aria-hidden="true" />
    <span className="truncate">{name}</span>
  </button>;
}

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

/**
 * A bot's interactive widget, in a sandbox with no access to the app or the network. One card: the
 * title, then the frame, as tall as the page's content. The page posts its height (see themedWidget);
 * only a message from this card's own frame with that one field counts, clamped (`widgetHeight`).
 */
export function WidgetCard({ tool, running }: { tool: ToolView; running: boolean }) {
  const id = /Widget ([0-9a-f-]{36}) shown/.exec(tool.output)?.[1];
  const [meta, setMeta] = useState<{ title: string; height: number; replacedBy?: string; path?: string } | null>(null);
  const [fitted, setFitted] = useState<number | null>(null);
  // A page of the folder (show_widget path) reloads when the folder changes: the host reads the file again.
  const [version, setVersion] = useState(0);
  const frame = useRef<HTMLIFrameElement>(null);
  const read = (reload: boolean) => { if (id) void voiceApi.widget(id).then(({ title, height, replacedBy, path }) => { setMeta({ title, height, replacedBy, path }); if (reload) setVersion((value) => value + 1); }, () => setMeta(null)); };
  useEffect(() => read(false), [id]);
  useCrewFeatureEvent("files", "changed", () => { if (meta?.path || meta === null) read(true); });
  useEffect(() => {
    const listen = (event: MessageEvent) => { const height = widgetHeight(event, frame.current?.contentWindow); if (height !== null) setFitted(height); };
    window.addEventListener("message", listen);
    return () => window.removeEventListener("message", listen);
  }, []);
  if (!tool.done) return running ? <p className="crew-media-line text-muted" role="status"><LoaderCircle size={13} className="me-2 inline animate-spin" />{t("voice.media.buildingWidget")}</p> : null;
  if (tool.error || !id) return <FailedLine tool={tool} line={t("voice.media.widgetNotShown")} />;
  const title = meta?.title ?? (typeof tool.args.title === "string" ? tool.args.title : t("voice.media.widget"));
  // A widget a newer one replaced (the same app_id): one line, the newer card shows the page.
  if (meta?.replacedBy) return <p className="crew-media-line text-muted">{t("voice.media.widgetReplaced", { title })}</p>;
  // One card: its title in the card's head, the widget under it (never a caption floating outside).
  return <Card as="figure" padding="flush" className="crew-widget" aria-label={t("voice.media.widgetNamed", { title })}>
    <figcaption>{title}</figcaption>
    <iframe key={version} ref={frame} title={title} src={`exp-code://frame/voice/${id}`} sandbox="allow-scripts" referrerPolicy="no-referrer"
      style={{ height: fitted ?? Math.min(meta?.height ?? 320, WIDGET_MAX_HEIGHT) }} />
  </Card>;
}
