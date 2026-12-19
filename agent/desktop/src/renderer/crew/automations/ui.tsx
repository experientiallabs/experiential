/** Small controls shared by the Automations page, cards and tab, built on the shared ui layer. App tokens only. */
import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { MoreHorizontal } from "lucide-react";
import type { CrewChat, CrewRoster } from "../../../shared.js";
import { Button, Dialog as UiDialog, IconButton, Menu, Select, StatusDot as UiStatusDot, Switch as UiSwitch, useMenu, type MenuEntry, type Status as UiStatus } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import { chatChoices, chatKey, problemText, type Status } from "./logic.js";

export { Segmented } from "../../ui/index.js";

/** The shared switch, applied at once; a click never reaches the row under it. */
export function Switch({ checked, label, disabled, onChange }: { checked: boolean; label: string; disabled?: boolean; onChange: (on: boolean) => void }) {
  return <UiSwitch className="shrink-0" label={label} checked={checked} disabled={disabled}
    onClick={(event) => event.stopPropagation()} onChange={(event) => onChange(event.target.checked)} />;
}

const dotStatus: Record<Status, UiStatus> = { needs: "waiting", paused: "off", running: "working", queued: "off", on: "on" };
/** A status mark: the shared 8px dot, centered on an 18px title line. */
export function StatusDot({ status }: { status: Status }) {
  return <UiStatusDot status={dotStatus[status]} className="h-[18px] shrink-0" />;
}

/** One text field style for every automation form: 32px, 6px corners, tokens only. */
export const fieldClass = "h-8 w-full min-w-0 rounded-control border border-line-strong bg-surface px-2.5 text-[13px] text-ink outline-none placeholder:text-muted focus-visible:border-line-focus disabled:bg-surface-subtle disabled:text-muted-2";
/** The multi-line field: body text, or Geist Mono 12/18 for a program or arguments. */
export const areaClass = (mono = false) => `w-full min-w-0 resize-y rounded-control border border-line-strong bg-surface px-2.5 py-1.5 text-ink outline-none placeholder:text-muted focus-visible:border-line-focus ${mono ? "font-mono text-[12px] leading-[18px]" : "text-[13px] leading-5"}`;

/** A labeled form field: 12/500 label above the control, an optional muted line under it. */
export function Field({ label, children, hint, className }: { label: ReactNode; children: ReactNode; hint?: ReactNode; className?: string }) {
  return <label className={`flex min-w-0 flex-1 flex-col gap-1.5 ${className ?? ""}`}>
    <span className="text-xs font-medium text-ink-soft">{label}</span>
    {children}
    {hint && <span className="text-xs text-muted">{hint}</span>}
  </label>;
}

/** A choice of every bot and channel (bots first), on the shared Select. */
export function ChatSelect({ roster, value, onChange, label, all, variant }: { roster: CrewRoster; value: CrewChat | null; onChange: (chat: CrewChat | null) => void; label: string; all?: string; variant?: "field" | "chip" }) {
  const choices = chatChoices(roster);
  const ordered = [...choices.filter((choice) => choice.chat.kind === "bot"), ...choices.filter((choice) => choice.chat.kind === "channel")];
  const options = [...(all !== undefined ? [{ value: "", label: all }] : []), ...ordered.map((choice) => ({ value: chatKey(choice.chat), label: choice.name }))];
  return <Select label={label} variant={variant} value={value ? chatKey(value) : all !== undefined ? "" : null} options={options}
    onChange={(key) => onChange(choices.find((choice) => chatKey(choice.chat) === key)?.chat ?? null)} />;
}

/** A form dialog on the shared Dialog; a thrown error from `submit` shows inline in the footer. */
export function Dialog({ title, close, submit, action, busy, wide, footer, dirty, children }: {
  title: string; close: () => void; submit: () => Promise<void>; action: string; busy?: boolean; wide?: boolean; footer?: ReactNode; dirty?: boolean; children: ReactNode;
}) {
  const t = useT();
  const [problem, setProblem] = useState("");
  async function onSubmit(_event: FormEvent) {
    setProblem("");
    try { await submit(); } catch (error) { setProblem(problemText(error)); }
  }
  return <UiDialog title={title} onClose={close} onSubmit={(event) => void onSubmit(event)} dirty={dirty} className={wide ? "w-[min(600px,calc(100vw-48px))]!" : undefined}
    footer={<>
      {problem && <p role="alert" className="me-auto min-w-0 text-xs text-danger">{problem}</p>}
      {footer}
      <Button onClick={close}>{t("common.cancel")}</Button>
      <Button type="submit" variant="primary" disabled={busy}>{action}</Button>
    </>}>
    <div className="flex flex-col gap-4">{children}</div>
  </UiDialog>;
}

/** A text button in a row of actions: "Pause · Edit · Undo". Accent only for the one that undoes. */
export function LinkButton({ children, onClick, tone, disabled, label }: { children: ReactNode; onClick: () => void; tone?: "accent" | "danger"; disabled?: boolean; label?: string }) {
  return <button type="button" aria-label={label} disabled={disabled} onClick={(event) => { event.stopPropagation(); onClick(); }}
    className={`rounded-control px-1 text-xs hover:underline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent disabled:opacity-50 disabled:hover:no-underline ${tone === "accent" ? "text-accent" : tone === "danger" ? "text-danger" : "text-muted hover:text-ink"}`}>{children}</button>;
}

/** A "…" button that opens the shared Menu. */
export function MoreMenu({ label, entries, size = 28, align = "end" }: { label: string; entries: MenuEntry[]; size?: 24 | 28 | 32; align?: "start" | "end" }) {
  const menu = useMenu();
  return <>
    <IconButton label={label} size={size} icon={<MoreHorizontal size={16} />} aria-haspopup="menu" aria-expanded={menu.anchor !== null}
      onClick={(event) => { event.stopPropagation(); menu.toggle(event.currentTarget); }} />
    {menu.anchor && <Menu label={label} anchor={menu.anchor} close={menu.close} entries={entries} align={align} />}
  </>;
}

/** One 32px row of the sidebar's Tools group: 16px icon, 13/500 label, an optional muted note at the end. */
export function ToolRow({ icon, label, meta, current, onClick }: { icon: ReactNode; label: string; meta?: ReactNode; current: boolean; onClick: () => void }) {
  return <button type="button" aria-current={current ? "page" : undefined} aria-label={label} onClick={onClick}
    className="flex h-8 w-full min-w-0 items-center gap-2 rounded-control px-2 text-start text-[13px] font-medium text-ink-soft hover:bg-hover aria-[current=page]:bg-selected aria-[current=page]:text-ink">
    <span className="shrink-0 text-muted" aria-hidden="true">{icon}</span>
    <span className="min-w-0 flex-1 truncate">{label}</span>
    {meta && <span className="min-w-0 max-w-[55%] shrink truncate text-xs font-normal text-muted">{meta}</span>}
  </button>;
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
