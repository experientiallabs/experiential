import { useCallback, useEffect, useId, useRef, useState } from "react";
import { crewReplyStyles, MAX_SOUL_BYTES, type CrewBotChange, type CrewReplyStyle, type CrewSoul } from "../../../shared.js";
import { isMac } from "../shell.js";
import { useCrewView } from "../view.js";
import { hostMessage, Row, SectionError, useDraft, useSaver } from "./controls.js";
import { byteLength, formatCount, overSoulLimit, relativeTime } from "./overview-lines.js";

const replyLabels: Record<CrewReplyStyle, string> = { default: "Default", brief: "Brief", detailed: "Detailed" };
export const replyStyleLabel = (style: CrewReplyStyle) => replyLabels[style];
const PLACEHOLDER = "Who this bot is and the rules it never breaks. Keep it short; put step-by-step procedure into a skill.";

/** "{bytes} / 24,000 bytes", and ", not saved" past the limit. */
function ByteCounter({ id, text }: { id?: string; text: string }) {
  const bytes = byteLength(text);
  const over = bytes > MAX_SOUL_BYTES;
  return <span id={id} className="crew-soul-counter" data-over={over ? "" : undefined}>
    {formatCount(bytes)} / {formatCount(MAX_SOUL_BYTES)} bytes{over ? ", not saved" : ""}
  </span>;
}

/** A large editor for the instructions. Cmd/Ctrl+Enter keeps the text, Escape cancels. */
function InstructionsDialog({ name, value, save, close }: { name: string; value: string; save(text: string): void; close(): void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const counter = useId();
  const [text, setText] = useState(value);
  useEffect(() => { dialog.current?.showModal(); }, []);
  return <dialog ref={dialog} className="crew-dialog crew-instructions-dialog" aria-label={`${name} instructions`} onClose={close}
    onKeyDown={(event) => {
      if (event.key === "Escape") event.stopPropagation();
      if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); save(text); dialog.current?.close(); }
    }}>
    <form method="dialog" onSubmit={(event) => { event.preventDefault(); save(text); dialog.current?.close(); }}>
      <header><h2>{name} instructions</h2></header>
      <div className="crew-fields">
        <textarea aria-label="Standing instructions" className="crew-soul-text" autoFocus value={text} placeholder={PLACEHOLDER}
          aria-invalid={overSoulLimit(text) || undefined} aria-describedby={counter} onChange={(event) => setText(event.target.value)} />
      </div>
      <footer>
        <ByteCounter id={counter} text={text} />
        <span className="mr-auto text-xs text-muted">{isMac ? "Cmd" : "Ctrl"}+Enter saves</span>
        <button type="button" className="button" onClick={() => dialog.current?.close()}>Cancel</button>
        <button type="submit" className="button crew-settings-primary">Done</button>
      </footer>
    </form>
  </dialog>;
}

/** SOUL.md's state for a bot: read when the section opens, after each save, and when the window regains focus. */
function useSoul(botId: string, personality: string) {
  const [soul, setSoul] = useState<CrewSoul | null>(null);
  const live = useRef(true);
  useEffect(() => { live.current = true; return () => { live.current = false; }; }, []);
  const load = useCallback(async () => {
    try { const next = await window.desktop.crew.soul(botId); if (live.current) setSoul(next); return next; } catch { return null; }
  }, [botId]);
  useEffect(() => { void load(); }, [load, personality]);
  useEffect(() => {
    const focus = () => void load();
    window.addEventListener("focus", focus);
    return () => window.removeEventListener("focus", focus);
  }, [load]);
  return { soul, setSoul, load };
}

function useInstructionChanges(botId: string, personality: string): CrewBotChange[] {
  const [changes, setChanges] = useState<CrewBotChange[]>([]);
  useEffect(() => {
    let live = true;
    window.desktop.crew.botHistory(botId).then((list) => {
      if (live) setChanges(list.filter((change) => change.field === "instructions" && change.undoable).slice(0, 5));
    }, () => { if (live) setChanges([]); });
    return () => { live = false; };
  }, [botId, personality]);
  return changes;
}

export function InstructionsSection() {
  const { bot, patch, save } = useSaver();
  const view = useCrewView();
  const id = useId();
  const crew = window.desktop.crew;
  const [large, setLarge] = useState(false);
  const opener = useRef<HTMLButtonElement>(null);
  /** The save a flushed edit started, so an undo can wait for it. */
  const saving = useRef<Promise<void> | null>(null);
  const personality = useDraft(bot.personality, (text) => {
    if (overSoulLimit(text)) return; // Over the limit: kept on screen, never saved.
    saving.current = patch("instructions", { personality: text });
  });
  const { soul, setSoul, load } = useSoul(bot.id, bot.personality);
  const changes = useInstructionChanges(bot.id, bot.personality);
  const over = overSoulLimit(personality.draft);

  function resolve(use: "file" | "saved") {
    if (!soul) return;
    void save("instructions", async () => {
      try { setSoul(await crew.resolveSoul(bot.id, use, soul.revision)); } catch (error) { void load(); throw error; }
    });
  }
  async function undo(change: CrewBotChange) {
    saving.current = null;
    personality.flush();
    const flushed = saving.current as Promise<void> | null;
    await save("instructions", async () => {
      if (flushed) await flushed;
      const current = flushed || !soul ? await load() : soul;
      if (!current) throw new Error("Couldn't read the instructions. Try again.");
      await crew.undoChange(bot.id, change.id, current.revision);
    });
  }
  const reveal = () => void crew.revealSoul(bot.id).catch((error) => view.report(hostMessage(error)));

  return <>
    {soul?.conflict != null && <div className="crew-soul-conflict" role="region" aria-label="SOUL.md edited outside the app">
      <p>SOUL.md was edited outside the app. The bot keeps using the saved version until you choose.</p>
      <pre tabIndex={0} aria-label="Text of SOUL.md">{soul.conflict}</pre>
      <div className="crew-soul-conflict-actions">
        <button type="button" className="button crew-settings-small" onClick={() => resolve("file")}>Use the file</button>
        <button type="button" className="button crew-settings-small" onClick={() => resolve("saved")}>Keep the saved version</button>
      </div>
    </div>}
    <Row label="Standing instructions" htmlFor={`${id}-soul`} stack>
      <textarea id={`${id}-soul`} className="crew-soul-text" value={personality.draft} placeholder={PLACEHOLDER} aria-invalid={over || undefined}
        aria-describedby={`${id}-help ${id}-count`} onChange={(event) => personality.change(event.target.value)} onBlur={personality.flush} />
      <div className="crew-soul-meta">
        <p id={`${id}-help`}>In this bot's context on every turn. Mirrored to SOUL.md. <button type="button" className="crew-settings-link" onClick={reveal}>Show file</button></p>
        <ByteCounter id={`${id}-count`} text={personality.draft} />
      </div>
      <button ref={opener} type="button" className="button crew-settings-small" onClick={() => { personality.flush(); setLarge(true); }}>Open large</button>
    </Row>
    {changes.length > 0 && <div className="crew-settings-row" data-stack="">
      <div className="crew-settings-row-label"><span>Recent instruction changes</span></div>
      <ul className="crew-settings-changes" aria-label="Recent instruction changes">
        {changes.map((change) => {
          const time = relativeTime(change.at);
          return <li key={change.id}>
            <span className="min-w-0 flex-1 truncate" title={change.summary}>{change.summary}</span>
            <span className="crew-settings-muted">{time}</span>
            <button type="button" className="crew-settings-link" aria-label={`Undo change from ${time}`} onClick={() => void undo(change)}>Undo</button>
          </li>;
        })}
      </ul>
    </div>}
    <Row label="Reply style" htmlFor={`${id}-reply`}>
      <select id={`${id}-reply`} value={bot.settings.replyStyle}
        onChange={(event) => void patch("instructions", { settings: { replyStyle: event.target.value as CrewReplyStyle } })}>
        {crewReplyStyles.map((style) => <option key={style} value={style}>{replyLabels[style]}</option>)}
      </select>
    </Row>
    <SectionError section="instructions" />
    {large && <InstructionsDialog name={bot.name} value={personality.draft}
      save={(text) => { personality.change(text); personality.flush(); }}
      close={() => { setLarge(false); opener.current?.focus(); }} />}
  </>;
}
