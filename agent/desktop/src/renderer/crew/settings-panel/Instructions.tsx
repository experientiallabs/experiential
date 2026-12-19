import { useCallback, useEffect, useId, useRef, useState } from "react";
import { Button, Dialog, Select } from "../../ui/index.js";
import { crewReplyStyles, MAX_SOUL_BYTES, type CrewBotChange, type CrewReplyStyle, type CrewSoul } from "../../../shared.js";
import { readAdvanced } from "../../components/SettingsDialog.js";
import { PromptPreview } from "./Overview.js";
import { isMac } from "../shell.js";
import { useCrewView } from "../view.js";
import { hostMessage, Row, SectionError, useDraft, useSaver } from "./controls.js";
import { byteLength, formatCount, overSoulLimit, relativeTime } from "./overview-lines.js";
import { t, useT } from "../locales/use-locale.js";

export const replyStyleLabel = (style: CrewReplyStyle) => t(`shellui.reply.${style}`);

/** "{bytes} / 24,000 bytes", and ", not saved" past the limit; nothing until the text is 80% of the way there. */
function ByteCounter({ id, text }: { id?: string; text: string }) {
  const t = useT();
  const bytes = byteLength(text);
  const over = bytes > MAX_SOUL_BYTES;
  if (bytes < MAX_SOUL_BYTES * 0.8) return <span id={id} hidden />;
  return <span id={id} className="crew-soul-counter" data-over={over ? "" : undefined}>
    {t(over ? "shellui.soul.bytesOver" : "shellui.soul.bytes", { used: formatCount(bytes), limit: formatCount(MAX_SOUL_BYTES) })}
  </span>;
}

/** A large editor for the instructions. Cmd/Ctrl+Enter keeps the text; Escape and Cancel drop the edit. */
function InstructionsDialog({ name, value, save, close }: { name: string; value: string; save(text: string): void; close(): void }) {
  const t = useT();
  const counter = useId();
  const field = useRef<HTMLTextAreaElement>(null);
  const [text, setText] = useState(value);
  const done = () => { save(text); close(); };
  return <Dialog title={t("shellui.soul.dialogTitle", { name })} width="wide" className="crew-instructions-dialog" onClose={close} dirty={text !== value} initialFocus={field}
    onSubmit={(event) => { event.preventDefault(); done(); }}
    footer={<>
      <ByteCounter id={counter} text={text} />
      <span className="me-auto text-xs text-muted">{t(isMac ? "shellui.soul.saveKeyMac" : "shellui.soul.saveKey")}</span>
      <Button onClick={close}>{t("common.cancel")}</Button>
      <Button type="submit" variant="primary">{t("shellui.common.done")}</Button>
    </>}>
    <textarea ref={field} aria-label={t("shellui.settings.row.standingInstructions")} className="crew-soul-text" value={text} placeholder={t("shellui.soul.placeholder")}
      aria-invalid={overSoulLimit(text) || undefined} aria-describedby={counter} onChange={(event) => setText(event.target.value)}
      onKeyDown={(event) => { if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); done(); } }} />
  </Dialog>;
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
  const t = useT();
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
  const [advanced] = useState(readAdvanced);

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
      if (!current) throw new Error(t("shellui.soul.readFailed"));
      await crew.undoChange(bot.id, change.id, current.revision);
    });
  }
  const reveal = () => void crew.revealSoul(bot.id).catch((error) => view.report(hostMessage(error)));

  return <>
    {soul?.conflict != null && <div className="crew-soul-conflict" role="region" aria-label={t("shellui.soul.conflictLabel")}>
      <p>{t("shellui.soul.conflict")}</p>
      <pre tabIndex={0} aria-label={t("shellui.soul.conflictText")}>{soul.conflict}</pre>
      <div className="crew-soul-conflict-actions">
        <Button onClick={() => resolve("file")}>{t("shellui.soul.useFile")}</Button>
        <Button onClick={() => resolve("saved")}>{t("shellui.soul.keepSaved")}</Button>
      </div>
    </div>}
    <Row label={t("shellui.settings.row.standingInstructions")} htmlFor={`${id}-soul`} stack>
      <textarea id={`${id}-soul`} className="crew-soul-text" value={personality.draft} placeholder={t("shellui.soul.placeholder")} aria-invalid={over || undefined}
        aria-describedby={advanced ? `${id}-help ${id}-count` : `${id}-count`} onChange={(event) => personality.change(event.target.value)} onBlur={personality.flush} />
      {/* The SOUL.md file behind the text is technical detail: Advanced mode shows it. */}
      <div className="crew-soul-meta">
        {advanced && <p id={`${id}-help`}>{t("shellui.soul.help")} <button type="button" className="crew-settings-link" onClick={reveal}>{t("shellui.soul.showFile")}</button></p>}
        <ByteCounter id={`${id}-count`} text={personality.draft} />
      </div>
      <Button size="sm" ref={opener} onClick={() => { personality.flush(); setLarge(true); }}>{t("shellui.soul.openLarge")}</Button>
    </Row>
    {changes.length > 0 && <div className="crew-settings-row" data-stack="">
      <div className="crew-settings-row-label"><span>{t("shellui.settings.row.recentInstructionChanges")}</span></div>
      <ul className="crew-settings-changes" aria-label={t("shellui.settings.row.recentInstructionChanges")}>
        {changes.map((change) => {
          const time = relativeTime(change.at);
          return <li key={change.id}>
            <span className="min-w-0 flex-1 truncate" title={change.summary}>{change.summary}</span>
            <span className="crew-settings-muted">{time}</span>
            <button type="button" className="crew-settings-link" aria-label={t("shellui.soul.undoFrom", { time })} onClick={() => void undo(change)}>{t("shellui.toast.undo")}</button>
          </li>;
        })}
      </ul>
    </div>}
    <Row label={t("shellui.settings.row.replyStyle")} htmlFor={`${id}-reply`}>
      <Select<CrewReplyStyle> id={`${id}-reply`} label={t("shellui.settings.row.replyStyle")} value={bot.settings.replyStyle}
        onChange={(replyStyle) => void patch("instructions", { settings: { replyStyle } })}
        options={crewReplyStyles.map((style) => ({ value: style, label: replyStyleLabel(style) }))} />
    </Row>
    <PromptPreview />
    <SectionError section="instructions" />
    {large && <InstructionsDialog name={bot.name} value={personality.draft}
      save={(text) => { personality.change(text); personality.flush(); }}
      close={() => { setLarge(false); opener.current?.focus(); }} />}
  </>;
}
