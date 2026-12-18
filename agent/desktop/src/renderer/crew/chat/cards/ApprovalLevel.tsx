import { useContext, useEffect, useId, useRef, useState } from "react";
import { ChevronDown, ShieldCheck, X } from "lucide-react";
import { ALLOWLIST_LIMIT, APPROVAL_LEVEL_LABELS, APPROVAL_LEVELS, type ApprovalLevel, type ApprovalSettings } from "../../../../crew-chat-cards-types.js";
import { CrewViewContext, useCrewFeatureEvent } from "../../view.js";
import { cardsApi } from "./pending.js";

const HINTS: Record<ApprovalLevel, string> = {
  ask: "Asks before it runs commands, changes files or uses apps.",
  edits: "Changes files without asking. Commands still ask.",
  full: "Nothing asks. Use it only for work you trust.",
};

/** A chat's approval settings, kept current by the host's `approval-settings` event. */
export function useApprovalSettings(conversationId: string | null): [ApprovalSettings | null, (next: ApprovalSettings) => void] {
  const [settings, setSettings] = useState<ApprovalSettings | null>(null);
  useEffect(() => {
    setSettings(null);
    if (!conversationId) return;
    let current = true;
    cardsApi.approvalSettings(conversationId).then((value) => { if (current) setSettings(value); }, () => {});
    return () => { current = false; };
  }, [conversationId]);
  useCrewFeatureEvent("chat", "approval-settings", (payload) => {
    const event = payload as { conversationId?: string; settings?: ApprovalSettings } | null;
    if (event?.conversationId === conversationId && event.settings) setSettings(event.settings);
  });
  return [settings, setSettings];
}

/** The panel behind the chip: the three levels, the Full access confirm and the command allowlist. */
export function ApprovalLevelPanel({ settings, botName, working, choose, saveAllowlist, close }: {
  settings: ApprovalSettings; botName: string; working: boolean;
  choose(level: ApprovalLevel, confirmed: boolean): Promise<void>;
  saveAllowlist(prefixes: string[]): Promise<void>;
  close(): void;
}) {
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
  return <div className="crew-approval-panel" role="dialog" aria-labelledby={headingId}
    onKeyDown={(event) => { if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); if (confirming) setConfirming(false); else close(); } }}>
    <p id={headingId} className="crew-card-meta">Before {botName} acts</p>
    {confirming ? <div className="flex flex-col gap-2">
      <p className="text-[13px] text-ink">Turn on Full access?</p>
      <p className="text-[12px] text-ink-soft">{botName} will run commands, change files and use your connected apps in this chat without asking you first.</p>
      <div className="crew-card-actions"><span className="flex-1" />
        <button type="button" className="button" disabled={busy} onClick={() => setConfirming(false)}>Cancel</button>
        <button type="button" className="button primary" disabled={busy} autoFocus onClick={() => void act(async () => { await choose("full", true); setConfirming(false); })}>Turn on Full access</button>
      </div>
    </div> : <>
      <div role="radiogroup" aria-label="Approval level" className="flex flex-col">
        {APPROVAL_LEVELS.map((level) => <button key={level} type="button" role="radio" aria-checked={settings.level === level} disabled={busy}
          className="crew-approval-option" onClick={() => pick(level)}>
          <span className="text-[14px] text-ink">{APPROVAL_LEVEL_LABELS[level]}</span>
          <span className="crew-card-meta">{HINTS[level]}</span>
        </button>)}
      </div>
      {working && <p className="crew-card-meta">Applies from its next step.</p>}
      <div className="crew-approval-allow">
        <label htmlFor={inputId} className="crew-card-meta">Commands that run without asking</label>
        {settings.allowlist.length > 0 && <ul>
          {settings.allowlist.map((prefix) => <li key={prefix}>
            <code>{prefix}</code>
            <button type="button" className="icon-button" aria-label={`Stop allowing ${prefix}`} title="Remove" disabled={busy}
              onClick={() => void act(() => saveAllowlist(settings.allowlist.filter((entry) => entry !== prefix)))}><X size={12} /></button>
          </li>)}
        </ul>}
        {settings.allowlist.length < ALLOWLIST_LIMIT && <form className="crew-card-other" onSubmit={(event) => { event.preventDefault(); add(); }}>
          <input id={inputId} className="crew-card-input" value={draft} disabled={busy} maxLength={200} placeholder="Starts with, such as npm test"
            spellCheck={false} onChange={(event) => setDraft(event.target.value)} />
          <button type="submit" className="button" disabled={busy || !draft.trim()}>Add</button>
        </form>}
      </div>
    </>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </div>;
}

/** The composer's "Before {name} acts" chip: the chat's approval level, and a panel to change it. */
export function ApprovalLevelChip({ conversationId, botName }: { conversationId: string | null; botName: string }) {
  const [settings, setSettings] = useApprovalSettings(conversationId);
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const chip = useRef<HTMLButtonElement>(null);
  const view = useContext(CrewViewContext);
  const working = !!view?.selected && view.conversationId === conversationId && view.activity(view.selected).working;
  useEffect(() => {
    if (!open) return;
    const outside = (event: PointerEvent) => { if (!root.current?.contains(event.target as Node)) setOpen(false); };
    window.addEventListener("pointerdown", outside, true);
    return () => window.removeEventListener("pointerdown", outside, true);
  }, [open]);
  if (!conversationId || !settings) return null;
  const level = settings.level;
  return <div ref={root} className="crew-approval">
    <button ref={chip} type="button" className="crew-approval-chip" data-level={level} aria-haspopup="dialog" aria-expanded={open}
      aria-label={`Before ${botName} acts: ${APPROVAL_LEVEL_LABELS[level]}`} title={`Before ${botName} acts`} onClick={() => setOpen(!open)}>
      <ShieldCheck size={13} aria-hidden />{APPROVAL_LEVEL_LABELS[level]}<ChevronDown size={12} aria-hidden />
    </button>
    {open && <ApprovalLevelPanel settings={settings} botName={botName} working={working} close={() => { setOpen(false); chip.current?.focus(); }}
      choose={async (next, confirmed) => { setSettings(await cardsApi.setApprovalLevel(conversationId, next, confirmed)); }}
      saveAllowlist={async (prefixes) => { setSettings(await cardsApi.setApprovalAllowlist(conversationId, prefixes)); }} />}
  </div>;
}
