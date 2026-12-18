import { useEffect, useRef, useState } from "react";
import { Copy, Download, FolderOpen, LoaderCircle, Maximize2, Pause, Pencil, Play } from "lucide-react";
import { clock, type VoiceNote } from "../../../../crew-media.js";
import type { Turn } from "../../../../shared.js";
import type { ToolView } from "../../../events.js";
import { useModelName } from "../../../components/ModelPicker.js";
import type { CrewView } from "../../slots/types.js";
import { blobUrl, problemText, voiceApi } from "./api.js";
import { chatMedia, mediaOf, openViewer, progressOf, useMediaUrl, type MediaItem } from "./media-store.js";

const fileName = (path: string) => path.split("/").at(-1) ?? path;

/** Play, pause, seek and time for a voice note or a spoken clip. */
export function AudioPlayer({ src, label, seconds }: { src: string | null; label: string; seconds?: number }) {
  const audio = useRef<HTMLAudioElement>(null);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [length, setLength] = useState(seconds ?? 0);
  const [failed, setFailed] = useState(false);
  return <div className="crew-audio">
    <button type="button" className="crew-audio-play" disabled={!src || failed} aria-label={playing ? `Pause ${label}` : `Play ${label}`}
      onClick={() => { const element = audio.current; if (!element) return; if (element.paused) void element.play().catch(() => setFailed(true)); else element.pause(); }}>
      {!src ? <LoaderCircle size={14} className="animate-spin" /> : playing ? <Pause size={14} /> : <Play size={14} />}
    </button>
    <input type="range" className="crew-audio-seek" aria-label={`Seek ${label}`} min={0} max={length || 1} step={0.1} value={time} disabled={!src || !length}
      onChange={(event) => { if (audio.current) audio.current.currentTime = Number(event.target.value); setTime(Number(event.target.value)); }} />
    <span className="crew-audio-time">{failed ? "Couldn't play" : `${clock(time)} / ${clock(length)}`}</span>
    {src && <audio ref={audio} src={src} preload="metadata" onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => { setPlaying(false); setTime(0); }}
      onTimeUpdate={(event) => setTime(event.currentTarget.currentTime)} onError={() => setFailed(true)}
      onLoadedMetadata={(event) => { if (Number.isFinite(event.currentTarget.duration)) setLength(event.currentTarget.duration); }} />}
  </div>;
}

function Actions({ view, item, edit }: { view: CrewView; item: MediaItem; edit?: boolean }) {
  const [copied, setCopied] = useState<string | null>(null);
  const conversationId = view.conversationId;
  if (!conversationId) return null;
  const report = (error: unknown) => view.report(problemText(error));
  return <div className="crew-media-actions">
    <button type="button" className="crew-footer-button" aria-label={`Open ${fileName(item.path)}`} title="Full view" onClick={() => openViewer(conversationId, chatMedia(view.turns), item.path)}><Maximize2 size={14} /></button>
    {item.kind === "image" && <button type="button" className="crew-footer-button" aria-label="Copy image" title={copied ?? "Copy image"}
      onClick={() => void voiceApi.copyImage(conversationId, item.path).then(() => { setCopied("Image copied"); setTimeout(() => setCopied(null), 1500); }, () => view.report("Couldn't copy the image."))}><Copy size={14} /></button>}
    <button type="button" className="crew-footer-button" aria-label={item.kind === "video" ? "Download clip" : "Download"} title="Download"
      onClick={() => void voiceApi.saveMedia(conversationId, item.path).catch(report)}><Download size={14} /></button>
    {edit && <button type="button" className="crew-footer-button" aria-label="Edit image" title="Edit: put it in the message box"
      onClick={() => view.insert(`Edit ${item.path}: `)}><Pencil size={14} /></button>}
    <button type="button" className="crew-footer-button" aria-label="Show in folder" title="Show in folder"
      onClick={() => void window.desktop.reveal(conversationId, item.path).catch(report)}><FolderOpen size={14} /></button>
    {copied && <span role="status" className="text-xs text-muted">{copied}</span>}
  </div>;
}

function ImageMedia({ view, item }: { view: CrewView; item: MediaItem }) {
  const [retry, setRetry] = useState(0);
  const { url, problem } = useMediaUrl(view.conversationId, item.path, retry);
  const modelName = useModelName();
  const [width, height] = (item.size ?? "1024x1024").split("x").map(Number);
  return <figure className="crew-media" aria-label={`Generated image ${fileName(item.path)}`}>
    <button type="button" className="crew-media-frame" style={{ aspectRatio: `${width || 1} / ${height || 1}` }} disabled={!url}
      aria-label={`Open ${fileName(item.path)}`} onClick={() => view.conversationId && openViewer(view.conversationId, chatMedia(view.turns), item.path)}>
      {url ? <img src={url} alt={`Generated image ${fileName(item.path)}`} />
        : problem ? <span className="crew-media-note">The image didn't load. <span className="underline" role="button" tabIndex={0} onClick={(event) => { event.stopPropagation(); setRetry(retry + 1); }}>Retry</span></span>
          : <span className="crew-media-note">Loading {fileName(item.path)}...</span>}
    </button>
    <figcaption>{item.model ? <span title={item.model}>{modelName(item.model)}</span> : <span className="truncate">{fileName(item.path)}</span>}{item.size && <span>{item.size}</span>}<Actions view={view} item={item} edit /></figcaption>
  </figure>;
}

function VideoMedia({ view, item }: { view: CrewView; item: MediaItem }) {
  const { url, problem } = useMediaUrl(view.conversationId, item.path);
  const modelName = useModelName();
  return <figure className="crew-media" aria-label={`Generated clip ${fileName(item.path)}`}>
    <div className="crew-media-frame" style={{ aspectRatio: "16 / 9" }}>
      {url ? <video src={url} controls preload="metadata" aria-label={`Clip ${fileName(item.path)}`} />
        : <span className="crew-media-note">{problem ? "This clip is unavailable here. Download it to play it." : `Loading ${fileName(item.path)}...`}</span>}
    </div>
    <figcaption>{item.model ? <span title={item.model}>{modelName(item.model)}</span> : <span className="truncate">{fileName(item.path)}</span>}{item.seconds !== undefined && <span>{item.seconds} s</span>}{item.size && <span>{item.size}</span>}<Actions view={view} item={item} /></figcaption>
  </figure>;
}

function AudioMedia({ view, item }: { view: CrewView; item: MediaItem }) {
  const { url } = useMediaUrl(view.conversationId, item.path);
  const modelName = useModelName();
  return <figure className="crew-media" aria-label={`Speech ${fileName(item.path)}`}>
    <AudioPlayer src={url} label="speech" seconds={item.seconds} />
    <figcaption>{item.model ? <span title={item.model}>{modelName(item.model)}</span> : <span className="truncate">{fileName(item.path)}</span>}{item.voice && <span>{item.voice}</span>}<Actions view={view} item={item} /></figcaption>
  </figure>;
}

function TranscriptMedia({ item }: { item: MediaItem }) {
  return <details className="crew-media crew-transcript" aria-label={`Transcript ${fileName(item.path)}`}>
    <summary>Transcript <span>{fileName(item.path)}</span></summary>
    <p>{item.text || "No speech was found."}</p>
  </details>;
}

const MAKING: Record<string, string> = { generate_image: "Making an image...", edit_image: "Changing the image...", generate_video: "Making a clip...", speak: "Recording speech...", transcribe: "Transcribing..." };
const NOT_MADE: Record<string, string> = { generate_image: "The image wasn't made.", edit_image: "The image wasn't changed.", generate_video: "The clip wasn't made.", speak: "The speech wasn't made.", transcribe: "The recording wasn't transcribed." };
const STALLED: Record<string, string> = { generate_image: "The image wasn't finished.", edit_image: "The image wasn't finished.", generate_video: "The clip wasn't finished.", speak: "The speech wasn't finished.", transcribe: "The transcript wasn't finished." };

function Elapsed({ since }: { since: number }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => { const timer = setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(timer); }, []);
  return <span>{clock(Math.max(0, (now - since) / 1000))}</span>;
}

/** The card a media tool call shows in the transcript: making, done, failed or stalled. */
export function MediaToolCard({ tool, toolId, turn, running, view }: { tool: ToolView; toolId: string; turn: Turn; running: boolean; view: CrewView }) {
  const items = mediaOf(turn, toolId);
  const prompt = typeof tool.args.prompt === "string" ? tool.args.prompt : typeof tool.args.text === "string" ? tool.args.text : "";
  if (!tool.done) {
    const started = turn.events.find((event) => event.type === "tool_start" && event.id === toolId)?.ts ?? Date.now();
    const progress = progressOf(turn, toolId);
    if (!running) return <p className="crew-media-line" role="status">{STALLED[tool.name]}</p>;
    return <section className="crew-media crew-media-making" aria-label={MAKING[tool.name]}>
      <div className="flex items-center gap-2 text-[13px]"><LoaderCircle size={14} className="animate-spin text-muted" /><span>{MAKING[tool.name]}</span>
        {tool.name === "generate_video" && <span className="ml-auto flex gap-3 text-xs text-muted">{progress && <span>{Math.round(progress.percent)}%</span>}<Elapsed since={started} /></span>}</div>
      {prompt && <p className="crew-media-prompt">{prompt}</p>}
      {tool.name === "generate_video" && <p className="text-xs text-muted">A clip can take a few minutes.</p>}
    </section>;
  }
  if (tool.error || items.length === 0) {
    const reason = tool.output.split("\n")[0]?.trim();
    return <p className="crew-media-line" role="alert"><span className="text-danger">{NOT_MADE[tool.name]}</span>{reason && <span className="text-muted"> {reason}</span>}</p>;
  }
  return <div className="crew-media-group">{items.map((item) =>
    item.kind === "image" ? <ImageMedia key={item.path} view={view} item={item} />
      : item.kind === "video" ? <VideoMedia key={item.path} view={view} item={item} />
        : item.kind === "audio" ? <AudioMedia key={item.path} view={view} item={item} />
          : <TranscriptMedia key={item.path} item={item} />)}</div>;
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
  if (!tool.done) return running ? <p className="crew-media-line" role="status"><LoaderCircle size={13} className="mr-2 inline animate-spin" />Recording a voice note...</p> : null;
  if (tool.error || !id) return <p className="crew-media-line" role="alert"><span className="text-danger">The voice note wasn't sent.</span> <span className="text-muted">{tool.output.split("\n")[0]}</span></p>;
  const text = typeof tool.args.text === "string" ? tool.args.text : state?.note.text ?? "";
  return <section className="crew-media crew-voice-note" aria-label="Voice note">
    {problem ? <p className="text-xs text-muted">{problem}</p> : <AudioPlayer src={state?.url ?? null} label="voice note" />}
    <details className="crew-transcript"><summary>Transcript</summary><p>{text}</p></details>
  </section>;
}

const KINDS: Record<string, MediaItem["kind"]> = { png: "image", jpg: "image", jpeg: "image", gif: "image", webp: "image", mp4: "video", webm: "video",
  mp3: "audio", wav: "audio", ogg: "audio", m4a: "audio", flac: "audio", aac: "audio" };

/** A file a bot showed with attach_file, at full size. */
export function AttachedFileCard({ tool, running, view }: { tool: ToolView; running: boolean; view: CrewView }) {
  const path = typeof tool.args.path === "string" ? tool.args.path.replace(/^\.\//, "") : "";
  if (!tool.done) return running ? <p className="crew-media-line" role="status"><LoaderCircle size={13} className="mr-2 inline animate-spin" />Opening {fileName(path)}...</p> : null;
  if (tool.error) return <p className="crew-media-line" role="alert"><span className="text-danger">The file wasn't shown.</span> <span className="text-muted">{tool.output.split("\n")[0]}</span></p>;
  const kind = KINDS[path.split(".").at(-1)?.toLowerCase() ?? ""] ?? "image";
  const item: MediaItem = { kind, path, mimeType: "", bytes: 0, model: "" };
  return kind === "image" ? <ImageMedia view={view} item={item} /> : kind === "video" ? <VideoMedia view={view} item={item} /> : <AudioMedia view={view} item={item} />;
}
