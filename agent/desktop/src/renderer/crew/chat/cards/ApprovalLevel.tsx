import { useContext, useEffect, useId, useRef, useState } from "react";
import { Button, IconButton, Popover, type Anchor } from "../../../ui/index.js";
import { useComposerMenu } from "../../composer/accessory-menu.js";
import { composerAnchor } from "../../composer/pieces.js";
import { ChevronDown, ShieldCheck, X } from "lucide-react";
import { ALLOWLIST_ENTRY_LIMIT, ALLOWLIST_LIMIT, APPROVAL_LEVELS, type ApprovalLevel, type ApprovalSettings } from "../../../../crew-chat-cards-types.js";
import { CrewViewContext, useCrewFeatureEvent } from "../../view.js";
import { useT } from "../../locales/use-locale.js";
import { cardsApi } from "./pending.js";

/** Locale keys of each level's name and its one-line hint. */
const LABELS: Record<ApprovalLevel, string> = { ask: "chatui.approvalLevel.ask", edits: "chatui.approvalLevel.edits", full: "chatui.approvalLevel.full" };
const HINTS: Record<ApprovalLevel, string> = { ask: "chatui.approvalLevel.askHint", edits: "chatui.approvalLevel.editsHint", full: "chatui.approvalLevel.fullHint" };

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

/**
 * The one approval control: the three levels, the Full access confirm and the command allowlist. The
 * chip opens it as a popover; the bot settings panel shows it `inline`. Both edit the same value.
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
  const [draft, setDraft] = useState("");
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const inputId = useId();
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
  function add() {
    const text = draft.trim();
    if (!text || settings.allowlist.includes(text)) { setDraft(""); return; }
    void act(async () => { await saveAllowlist([...settings.allowlist, text]); setDraft(""); });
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
      <div role="radiogroup" aria-label={t("chatui.approvalLevel.label")} className="flex flex-col">
        {APPROVAL_LEVELS.map((level) => <button key={level} type="button" role="radio" aria-checked={settings.level === level} disabled={busy}
          className="crew-approval-option" onClick={() => pick(level)}>
          <span className="text-[14px] text-ink">{t(LABELS[level])}</span>
          <span className="crew-card-meta">{t(HINTS[level])}</span>
        </button>)}
      </div>
      {working && <p className="crew-card-meta">{t("chatui.approvalLevel.next")}</p>}
      <div className="crew-approval-allow">
        <label htmlFor={inputId} className="crew-card-meta">{t("chatui.approvalLevel.allowlist")}</label>
        {settings.allowlist.length > 0 && <ul>
          {settings.allowlist.map((prefix) => <li key={prefix}>
            <code>{prefix}</code>
            <IconButton size={24} label={t("chatui.approvalLevel.stopAllowing", { prefix })} title={t("common.remove")} disabled={busy} icon={<X size={12} />}
              onClick={() => void act(() => saveAllowlist(settings.allowlist.filter((entry) => entry !== prefix)))} />
          </li>)}
        </ul>}
        {settings.allowlist.length < ALLOWLIST_LIMIT && <form className="crew-card-other" onSubmit={(event) => { event.preventDefault(); add(); }}>
          <input id={inputId} className="crew-card-input" value={draft} disabled={busy} maxLength={ALLOWLIST_ENTRY_LIMIT} placeholder={t("chatui.approvalLevel.placeholder")}
            spellCheck={false} onChange={(event) => setDraft(event.target.value)} />
          <Button type="submit" size="sm" disabled={busy || !draft.trim()}>{t("chatui.approvalLevel.add")}</Button>
        </form>}
      </div>
    </>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </div>;
}

/** The composer's "Before {name} acts" chip: the chat's approval level, and a panel to change it. */
export function ApprovalLevelChip({ conversationId, botName }: { conversationId: string | null; botName: string }) {
  const t = useT();
  const [settings, setSettings] = useApprovalSettings(conversationId);
  const [open, setOpen] = useState<Anchor | null>(null);
  const chip = useRef<HTMLButtonElement>(null);
  // A press on the chip closes the open panel first (an outside press); the click that follows must not reopen it.
  const closedAt = useRef(0);
  const view = useContext(CrewViewContext);
  const working = !!view?.selected && view.conversationId === conversationId && view.activity(view.selected).working;
  const spot = useRef<HTMLSpanElement>(null);
  // In a channel the answering bot's level applies, so the chip names that bot.
  const name = settings?.owner?.name ?? botName;
  const openPanel = (from: Element | null) => { if (from) setOpen(composerAnchor(from)); };
  // The level is a "+" menu row; the chip shows in the box only while the level is not the default.
  const inMenu = useComposerMenu("approval-level", conversationId && settings ? [{ id: "approval-level", label: t("chatui.approvalLevel.before", { name }), hint: t(LABELS[settings.level]),
    icon: <ShieldCheck size={15} />, run: () => openPanel(spot.current) }] : null, 110);
  if (!conversationId || !settings) return null;
  const level = settings.level;
  const close = () => { closedAt.current = performance.now(); setOpen(null); chip.current?.focus(); };
  return <>
    <span ref={spot} aria-hidden="true" />
    {(!inMenu || level !== "ask") && <button ref={chip} type="button" className="crew-chip crew-approval-chip" data-level={level} aria-haspopup="dialog" aria-expanded={!!open}
      aria-label={t("chatui.approvalLevel.chip", { name, level: t(LABELS[level]) })} title={t("chatui.approvalLevel.before", { name })}
      onClick={(event) => { if (open) close(); else if (performance.now() - closedAt.current > 300) openPanel(event.currentTarget); }}>
      <ShieldCheck size={13} aria-hidden />{t(LABELS[level])}<ChevronDown size={12} aria-hidden />
    </button>}
    {open && <Popover anchor={open} side="above" width={340} label={t("chatui.approvalLevel.before", { name })} close={close} className="crew-approval-popover">
      <ApprovalLevelPanel settings={settings} botName={name} working={working} close={close}
        choose={async (next, confirmed) => { setSettings(await cardsApi.setApprovalLevel(conversationId, next, confirmed)); }}
        saveAllowlist={async (prefixes) => { setSettings(await cardsApi.setApprovalAllowlist(conversationId, prefixes)); }} />
    </Popover>}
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
