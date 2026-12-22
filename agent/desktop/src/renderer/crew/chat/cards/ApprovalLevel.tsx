import { useContext, useEffect, useId, useState } from "react";
import { Button, ConfirmDialog, Dialog, IconButton, Menu, RadioGroup, useMenu, type MenuEntry } from "../../../ui/index.js";
import { ChevronDown, ShieldCheck, X } from "lucide-react";
import { ALLOWLIST_ENTRY_LIMIT, ALLOWLIST_LIMIT, APPROVAL_LEVELS, type ApprovalLevel, type ApprovalSettings } from "../../../../crew-chat-cards-types.js";
import { CrewViewContext, useCrewFeatureEvent } from "../../view.js";
import { useT } from "../../locales/use-locale.js";
import { cardsApi } from "./pending.js";
import { requestChat } from "../commands-bus.js";
import { technicalNow } from "../../discovery/gates.js";

/** Locale keys of each level's name and its one-line hint. */
const LABELS: Record<ApprovalLevel, string> = { ask: "chatui.approvalLevel.ask", edits: "chatui.approvalLevel.edits", auto: "approvals.level.auto", full: "chatui.approvalLevel.full" };
const HINTS: Record<ApprovalLevel, string> = { ask: "chatui.approvalLevel.askHint", edits: "chatui.approvalLevel.editsHint", auto: "approvals.level.autoHint", full: "chatui.approvalLevel.fullHint" };

/**
 * A chat's approval settings, kept current by the host's `approval-settings` event and by roster
 * changes (in Crew they are the bot's, which its settings panel edits too).
 */
export function useApprovalSettings(conversationId: string | null): [ApprovalSettings | null, (next: ApprovalSettings) => void] {
  const [settings, setSettings] = useState<ApprovalSettings | null>(null);
  const [revision, setRevision] = useState(0);
  useEffect(() => window.desktop.onEvent((event) => { if (event.type === "crew-roster") setRevision((value) => value + 1); }), []);
  useEffect(() => setSettings(null), [conversationId]);
  useEffect(() => {
    if (!conversationId) return;
    let current = true;
    cardsApi.approvalSettings(conversationId).then((value) => { if (current) setSettings(value); }, () => {});
    return () => { current = false; };
  }, [conversationId, revision]);
  useCrewFeatureEvent("chat", "approval-settings", (payload) => {
    const event = payload as { conversationId?: string; settings?: ApprovalSettings } | null;
    if (event?.conversationId === conversationId && event.settings) setSettings(event.settings);
  });
  return [settings, setSettings];
}

/** The commands that run without asking: the list, each with its remove button, and a field to add one. */
function AllowlistEditor({ settings, busy, act, saveAllowlist, labelled = true }: {
  settings: ApprovalSettings; busy: boolean; act(action: () => Promise<void>): void; saveAllowlist(prefixes: string[]): Promise<void>;
  /** Off in the dialog, whose title already names the list. */
  labelled?: boolean;
}) {
  const t = useT();
  const [draft, setDraft] = useState("");
  const inputId = useId();
  function add() {
    const text = draft.trim();
    if (!text || settings.allowlist.includes(text)) { setDraft(""); return; }
    act(async () => { await saveAllowlist([...settings.allowlist, text]); setDraft(""); });
  }
  return <div className="crew-approval-allow" data-labelled={labelled ? "" : undefined}>
    {labelled ? <label htmlFor={inputId} className="crew-card-meta">{t("chatui.approvalLevel.allowlist")}</label> : null}
    {settings.allowlist.length > 0 && <ul>
      {settings.allowlist.map((prefix) => <li key={prefix}>
        <code>{prefix}</code>
        <IconButton size={24} label={t("chatui.approvalLevel.stopAllowing", { prefix })} title={t("common.remove")} disabled={busy} icon={<X size={12} />}
          onClick={() => act(() => saveAllowlist(settings.allowlist.filter((entry) => entry !== prefix)))} />
      </li>)}
    </ul>}
    {settings.allowlist.length < ALLOWLIST_LIMIT && <form className="crew-card-other" onSubmit={(event) => { event.preventDefault(); add(); }}>
      <input id={inputId} className="crew-card-input" aria-label={labelled ? undefined : t("chatui.approvalLevel.allowlist")} value={draft} disabled={busy} maxLength={ALLOWLIST_ENTRY_LIMIT} placeholder={t("chatui.approvalLevel.placeholder")}
        spellCheck={false} onChange={(event) => setDraft(event.target.value)} />
      <Button type="submit" size="sm" disabled={busy || !draft.trim()}>{t("chatui.approvalLevel.add")}</Button>
    </form>}
  </div>;
}

/**
 * The bot settings panel's approval control: the three levels, the Full access confirm and the command
 * allowlist, `inline`. The composer's chip edits the same value through a menu and a dialog.
 */
export function ApprovalLevelPanel({ settings, botName, working, choose, saveAllowlist, close, inline = false }: {
  settings: ApprovalSettings; botName: string; working: boolean;
  choose(level: ApprovalLevel, confirmed: boolean): Promise<void>;
  saveAllowlist(prefixes: string[]): Promise<void>;
  close(): void;
  inline?: boolean;
}) {
  const t = useT();
  const [confirming, setConfirming] = useState(false);
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const headingId = useId();
  async function act(action: () => Promise<void>) {
    if (busy) return;
    setBusy(true); setProblem("");
    try { await action(); } catch (error) { setProblem((error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "")); } finally { setBusy(false); }
  }
  function pick(level: ApprovalLevel) {
    if (level === "full" && !settings.fullAccessConfirmed) { setConfirming(true); return; }
    void act(() => choose(level, false));
  }
  return <div className="crew-approval-panel" role="group" aria-labelledby={headingId}
    onKeyDown={(event) => {
      if (event.key !== "Escape" || (inline && !confirming)) return;
      event.preventDefault(); event.stopPropagation();
      if (confirming) setConfirming(false); else close();
    }}>
    <p id={headingId} className="crew-card-meta">{t("chatui.approvalLevel.before", { name: botName })}</p>
    {confirming ? <div className="flex flex-col gap-2">
      <p className="text-[13px] text-ink">{t("chatui.approvalLevel.confirm")}</p>
      <p className="text-[12px] text-ink-soft">{t(settings.owner ? "approvals.fullConfirmBot" : "approvals.fullConfirmChat", { name: botName })}</p>
      <div className="crew-card-actions"><span className="flex-1" />
        <Button size="sm" disabled={busy} onClick={() => setConfirming(false)}>{t("common.cancel")}</Button>
        <Button size="sm" variant="primary" disabled={busy} autoFocus onClick={() => void act(async () => { await choose("full", true); setConfirming(false); })}>{t("chatui.approvalLevel.turnOn")}</Button>
      </div>
    </div> : <>
      {/* In the bot's settings the levels are the settings' one radio style (S5). */}
      {inline ? <RadioGroup<ApprovalLevel> label={t("chatui.approvalLevel.label")} value={settings.level} onChange={pick}
        options={APPROVAL_LEVELS.map((level) => ({ value: level, label: t(LABELS[level]), description: t(HINTS[level]), disabled: busy }))} />
      : <div role="radiogroup" aria-label={t("chatui.approvalLevel.label")} className="flex flex-col">
        {APPROVAL_LEVELS.map((level) => <button key={level} type="button" role="radio" aria-checked={settings.level === level} disabled={busy}
          className="crew-approval-option" onClick={() => pick(level)}>
          <span className="text-[14px] text-ink">{t(LABELS[level])}</span>
          <span className="crew-card-meta">{t(HINTS[level])}</span>
        </button>)}
      </div>}
      {working && <p className="crew-card-meta">{t("chatui.approvalLevel.next")}</p>}
      <AllowlistEditor settings={settings} busy={busy} act={act} saveAllowlist={saveAllowlist} />
    </>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </div>;
}

/**
 * The composer's "Before {name} acts" chip: a menu of the three levels (Full access confirms once) and,
 * last, "Edit allowed commands…", which opens the command allowlist in a dialog. The menu holds choices only.
 */
export function ApprovalLevelChip({ conversationId, botName }: { conversationId: string | null; botName: string }) {
  const t = useT();
  const [settings, setSettings] = useApprovalSettings(conversationId);
  const menu = useMenu();
  const [confirming, setConfirming] = useState(false);
  const [editing, setEditing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const view = useContext(CrewViewContext);
  const working = !!view?.selected && view.conversationId === conversationId && view.activity(view.selected).working;
  // In a channel the answering bot's level applies, so the chip names that bot.
  const name = settings?.owner?.name ?? botName;
  // The level is a chip in the message box's row, always shown: "+" holds actions only.
  if (!conversationId || !settings) return null;
  const level = settings.level;
  const fail = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");
  async function act(action: () => Promise<void>) {
    if (busy) return;
    setBusy(true); setProblem("");
    try { await action(); } catch (error) { setProblem(fail(error)); } finally { setBusy(false); }
  }
  const choose = (next: ApprovalLevel, confirmed: boolean) => void cardsApi.setApprovalLevel(conversationId, next, confirmed).then((saved) => {
    setSettings(saved);
    // A running turn keeps its level until its next step.
    if (working && next !== level) requestChat({ type: "toast", text: t("chatui.approvalLevel.next") });
  }, (error) => requestChat({ type: "toast", text: fail(error) }));
  const pick = (next: ApprovalLevel) => {
    if (next === "full" && !settings.fullAccessConfirmed) setConfirming(true); else choose(next, false);
  };
  const entries: MenuEntry[] = [
    { kind: "heading", id: "before", label: t("chatui.approvalLevel.before", { name }) },
    ...APPROVAL_LEVELS.map((entry): MenuEntry => ({ id: entry, label: t(LABELS[entry]), hint: t(HINTS[entry]), checked: entry === level, run: () => pick(entry) })),
    // The command allowlist is an expert control: Advanced mode (bot settings > Rules has it too).
    ...(technicalNow() ? [{ kind: "separator" as const, id: "sep" },
      { id: "allowlist", label: t("chatui.approvalLevel.editAllowed"), run: () => { setProblem(""); setEditing(true); } }] : []),
  ];
  return <>
    <button type="button" className="crew-chip crew-approval-chip" data-level={level} aria-haspopup="menu" aria-expanded={menu.anchor !== null}
      aria-label={t("chatui.approvalLevel.chip", { name, level: t(LABELS[level]) })} title={t("chatui.approvalLevel.before", { name })}
      onClick={(event) => menu.toggle(event.currentTarget)}>
      <ShieldCheck size={13} aria-hidden />{t(LABELS[level])}<ChevronDown size={12} aria-hidden />
    </button>
    {menu.anchor && <Menu label={t("chatui.approvalLevel.before", { name })} anchor={menu.anchor} side="above" close={menu.close} width={300} entries={entries} />}
    {confirming && <ConfirmDialog request={{ title: t("chatui.approvalLevel.confirm"), body: t(settings.owner ? "approvals.fullConfirmBot" : "approvals.fullConfirmChat", { name }),
      action: t("chatui.approvalLevel.turnOn"), danger: true }} answer={(confirmed) => { setConfirming(false); if (confirmed) choose("full", true); }} />}
    {editing && <Dialog title={t("chatui.approvalLevel.allowlist")} onClose={() => setEditing(false)}
      footer={<Button variant="primary" onClick={() => setEditing(false)}>{t("chatui.approvalLevel.done")}</Button>}>
      <div className="crew-approval-panel">
        <p className="crew-card-meta">{t("chatui.approvalLevel.allowlistHint", { name })}</p>
        <AllowlistEditor labelled={false} settings={settings} busy={busy} act={(action) => void act(action)}
          saveAllowlist={async (prefixes) => { setSettings(await cardsApi.setApprovalAllowlist(conversationId, prefixes)); }} />
        {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      </div>
    </Dialog>}
  </>;
}

/** A bot's approval settings in its settings panel: the chip's panel, inline, on the bot's own value. */
export function BotApprovalSettings({ conversationId, botName }: { conversationId: string; botName: string }) {
  const [settings, setSettings] = useApprovalSettings(conversationId);
  if (!settings) return null;
  return <ApprovalLevelPanel inline settings={settings} botName={botName} working={false} close={() => {}}
    choose={async (next, confirmed) => { setSettings(await cardsApi.setApprovalLevel(conversationId, next, confirmed)); }}
    saveAllowlist={async (prefixes) => { setSettings(await cardsApi.setApprovalAllowlist(conversationId, prefixes)); }} />;
}
