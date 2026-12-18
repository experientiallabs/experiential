import { createContext, useCallback, useContext, useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import type { CrewBot, CrewBotPatch } from "../../../shared.js";
import { useCrewView } from "../view.js";
import type { SettingsSectionId } from "./sections.js";

export type SaveStatus = { state: "saving" } | { state: "saved" } | { state: "error"; message: string };

/** Host errors arrive wrapped by Electron's IPC; people see only the message. */
export function hostMessage(error: unknown): string {
  return String((error as Error)?.message ?? error).replace(/^Error invoking remote method '[^']+': (Error: )?/, "");
}

interface Saver {
  bot: CrewBot;
  status: Partial<Record<SettingsSectionId, SaveStatus>>;
  /** Runs a save for a section, shows Saving... then Saved (or the error), then rereads the roster. */
  save(section: SettingsSectionId, action: () => Promise<unknown>): Promise<void>;
  patch(section: SettingsSectionId, patch: CrewBotPatch): Promise<void>;
}

const SaverContext = createContext<Saver | null>(null);

export function useSaver(): Saver {
  const saver = useContext(SaverContext);
  if (!saver) throw new Error("useSaver is available inside the bot settings panel.");
  return saver;
}

export function SaverProvider({ bot, children }: { bot: CrewBot; children: ReactNode }) {
  const view = useCrewView();
  const [status, setStatus] = useState<Saver["status"]>({});
  const tokens = useRef<Partial<Record<SettingsSectionId, number>>>({});
  const timers = useRef(new Set<number>());
  const mounted = useRef(true);
  useEffect(() => { mounted.current = true; const pending = timers.current; return () => { mounted.current = false; pending.forEach(clearTimeout); }; }, []);
  const set = (section: SettingsSectionId, next: SaveStatus | undefined) =>
    mounted.current && setStatus((current) => ({ ...current, [section]: next }));
  const save = useCallback(async (section: SettingsSectionId, action: () => Promise<unknown>) => {
    const token = (tokens.current[section] ?? 0) + 1;
    tokens.current[section] = token;
    set(section, { state: "saving" });
    try {
      await action();
      await view.refresh();
      if (tokens.current[section] !== token) return;
      set(section, { state: "saved" });
      const timer = window.setTimeout(() => { timers.current.delete(timer); if (tokens.current[section] === token) set(section, undefined); }, 2000);
      timers.current.add(timer);
    } catch (error) {
      if (tokens.current[section] === token) set(section, { state: "error", message: hostMessage(error) });
    }
  }, [view]);
  const botId = bot.id;
  const patch = useCallback((section: SettingsSectionId, change: CrewBotPatch) => save(section, () => window.desktop.crew.patchBot(botId, change)), [save, botId]);
  return <SaverContext.Provider value={{ bot, status, save, patch }}>{children}</SaverContext.Provider>;
}

/**
 * A text field's local draft that saves ~600ms after typing stops, or on blur. The pending save is
 * bound to the record it was typed for, and runs on unmount, so switching bots never loses or misroutes it.
 */
export function useDraft(value: string, commit: (text: string) => void, delay = 600) {
  const [draft, setDraft] = useState(value);
  const pending = useRef<(() => void) | null>(null);
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => { if (!pending.current) setDraft(value); }, [value]);
  const flush = useCallback(() => {
    window.clearTimeout(timer.current);
    const run = pending.current;
    pending.current = null;
    run?.();
  }, []);
  useEffect(() => flush, [flush]);
  function change(text: string) {
    setDraft(text);
    pending.current = () => commit(text);
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(flush, delay);
  }
  return { draft, change, flush };
}

/** A setting: label (and optional one-line hint) on the left, its control on the right, or below when `stack`. */
export function Row({ label, hint, htmlFor, stack, children }: { label: string; hint?: string; htmlFor?: string; stack?: boolean; children: ReactNode }) {
  return <div className="crew-settings-row" data-stack={stack ? "" : undefined}>
    <div className="crew-settings-row-label">
      {htmlFor ? <label htmlFor={htmlFor}>{label}</label> : <span>{label}</span>}
      {hint && <p>{hint}</p>}
    </div>
    <div className="crew-settings-row-control">{children}</div>
  </div>;
}

/** Segmented choice with radio semantics: arrow keys move and choose, one tab stop. */
export function Segmented<T extends string>({ label, options, value, onChange }: {
  label: string; options: readonly { value: T; label: string }[]; value: T; onChange(value: T): void;
}) {
  const group = useRef<HTMLDivElement>(null);
  function key(event: KeyboardEvent<HTMLDivElement>) {
    const index = options.findIndex((option) => option.value === value);
    const step = event.key === "ArrowRight" || event.key === "ArrowDown" ? 1 : event.key === "ArrowLeft" || event.key === "ArrowUp" ? -1 : 0;
    if (!step) return;
    event.preventDefault();
    const next = (index + step + options.length) % options.length;
    onChange(options[next]!.value);
    group.current?.querySelectorAll<HTMLButtonElement>("button")[next]?.focus();
  }
  return <div ref={group} role="radiogroup" aria-label={label} className="crew-settings-segmented" onKeyDown={key}>
    {options.map((option) => <button key={option.value} type="button" role="radio" aria-checked={option.value === value}
      tabIndex={option.value === value ? 0 : -1} onClick={() => onChange(option.value)}>{option.label}</button>)}
  </div>;
}

export function SectionError({ section }: { section: SettingsSectionId }) {
  const status = useSaver().status[section];
  return status?.state === "error" ? <p role="alert" className="crew-settings-error">{status.message}</p> : null;
}
