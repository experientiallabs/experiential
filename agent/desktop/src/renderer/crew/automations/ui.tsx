/** Small controls shared by the Automations page, cards and tab. App tokens only. */
import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { X } from "lucide-react";
import type { CrewChat, CrewRoster } from "../../../shared.js";
import { useT } from "../locales/use-locale.js";
import { chatChoices, chatKey, problemText, type Status } from "./logic.js";

export function Switch({ checked, label, disabled, onChange }: { checked: boolean; label: string; disabled?: boolean; onChange: (on: boolean) => void }) {
  return <input type="checkbox" role="switch" className="browser-access-switch shrink-0" aria-label={label} checked={checked} disabled={disabled}
    onClick={(event) => event.stopPropagation()} onChange={(event) => onChange(event.target.checked)} />;
}

const dotTone: Record<Status, string> = { needs: "bg-danger", paused: "bg-line-focus", running: "bg-accent animate-pulse", queued: "bg-muted", on: "bg-accent" };
/** A status mark: a small filled dot, never a pill. */
export function StatusDot({ status }: { status: Status }) {
  return <span aria-hidden="true" className={`mt-[7px] size-2 shrink-0 rounded-full ${dotTone[status]}`} />;
}

export function Segmented<T extends string>({ value, options, label, onChange }: { value: T; options: readonly { value: T; label: string }[]; label: string; onChange: (value: T) => void }) {
  return <div role="group" aria-label={label} className="flex shrink-0 gap-0.5 rounded-md border border-line bg-surface-subtle p-0.5">
    {options.map((option) => <button key={option.value} type="button" aria-pressed={value === option.value} onClick={() => onChange(option.value)}
      className={`rounded-[5px] px-3 py-1 text-xs ${value === option.value ? "bg-surface font-medium text-ink shadow-[0_0_0_1px_var(--color-line-strong)]" : "text-muted hover:text-ink"}`}>{option.label}</button>)}
  </div>;
}

/** A select of every bot and channel. */
export function ChatSelect({ roster, value, onChange, label, all }: { roster: CrewRoster; value: CrewChat | null; onChange: (chat: CrewChat | null) => void; label: string; all?: string }) {
  const t = useT();
  const choices = chatChoices(roster);
  const bots = choices.filter((choice) => choice.chat.kind === "bot");
  const channels = choices.filter((choice) => choice.chat.kind === "channel");
  return <select aria-label={label} value={value ? chatKey(value) : ""} onChange={(event) => onChange(choices.find((choice) => chatKey(choice.chat) === event.target.value)?.chat ?? null)}
    className="h-8 min-w-0 rounded-md border border-line-strong bg-surface px-2 text-xs text-ink">
    {all !== undefined && <option value="">{all}</option>}
    {bots.length > 0 && <optgroup label={t("automations.bots")}>{bots.map((choice) => <option key={chatKey(choice.chat)} value={chatKey(choice.chat)}>{choice.name}</option>)}</optgroup>}
    {channels.length > 0 && <optgroup label={t("automations.channels")}>{channels.map((choice) => <option key={chatKey(choice.chat)} value={chatKey(choice.chat)}>{choice.name}</option>)}</optgroup>}
  </select>;
}

/** A modal dialog in the app's dialog style; a thrown error from `submit` shows inline. */
export function Dialog({ title, close, submit, action, busy, wide, footer, children }: {
  title: string; close: () => void; submit: () => Promise<void>; action: string; busy?: boolean; wide?: boolean; footer?: ReactNode; children: ReactNode;
}) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => { dialog.current?.showModal(); }, []);
  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    setProblem("");
    try { await submit(); } catch (error) { setProblem(problemText(error)); }
  }
  return <dialog ref={dialog} className={`crew-dialog ${wide ? "w-[min(600px,calc(100%-48px))]!" : ""}`} aria-label={title} onClose={close}>
    <form onSubmit={(event) => void onSubmit(event)}>
      <header><h2>{title}</h2><button type="button" className="icon-button ml-auto" aria-label={t("automations.close")} onClick={() => dialog.current?.close()}><X size={16} /></button></header>
      <div className="crew-fields">{children}</div>
      <footer className="sticky bottom-0 bg-surface">
        {problem && <p role="alert" className="mr-auto min-w-0 text-xs text-danger">{problem}</p>}
        {footer}
        <button type="button" className="button" onClick={() => dialog.current?.close()}>{t("common.cancel")}</button>
        <button type="submit" className="button primary" disabled={busy}>{action}</button>
      </footer>
    </form>
  </dialog>;
}

/** A text button in a row of actions: "Pause · Edit · Undo". */
export function LinkButton({ children, onClick, tone, disabled, label }: { children: ReactNode; onClick: () => void; tone?: "accent" | "danger"; disabled?: boolean; label?: string }) {
  return <button type="button" aria-label={label} disabled={disabled} onClick={(event) => { event.stopPropagation(); onClick(); }}
    className={`rounded-md px-1 text-xs disabled:opacity-50 ${tone === "accent" ? "text-accent" : tone === "danger" ? "text-danger" : "text-muted hover:text-ink"}`}>{children}</button>;
}

/** Copies text and says so for two seconds. */
export function useCopied(): [string | null, (key: string, text: string | Promise<string>) => Promise<void>] {
  const [copied, setCopied] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  useEffect(() => () => clearTimeout(timer.current), []);
  return [copied, async (key, text) => {
    await navigator.clipboard.writeText(await text);
    setCopied(key);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setCopied(null), 2000);
  }];
}
