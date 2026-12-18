/** The small entry points: the sidebar row, the profile tab, the header button, the overlay and its toast. */
import { useEffect, useRef, useState } from "react";
import { Zap } from "lucide-react";
import type { CrewChat } from "../../../shared.js";
import { AUTOMATIONS_FEATURE, AUTOMATION_EVENTS } from "../../../main/crew/automations/types.js";
import { formatInstant } from "../../../main/crew/automations/schedule.js";
import type { CrewView } from "../slots/types.js";
import { useCrewFeatureEvent } from "../view.js";
import { AutomationsPage } from "./AutomationsPage.js";
import { GoalList } from "./Goals.js";
import { chatName, problemText, sameChat, sidebarPreview, statusOf, triggerPhrase } from "./logic.js";
import { act, api, closePage, openPage, runCards, showToast, toast, useAutomations, usePage, useRunCards, useToast } from "./store.js";
import { LinkButton, StatusDot, Switch } from "./ui.js";

export function SidebarEntry() {
  const { snapshot } = useAutomations();
  const { open } = usePage();
  const needs = snapshot?.automations.filter((entry) => entry.needs).length ?? 0;
  const preview = snapshot ? sidebarPreview(snapshot, snapshot.now) : null;
  return <div className="crew-section">
    <button type="button" className="crew-row" aria-current={open ? "page" : undefined} aria-label="Automations" onClick={() => openPage({ filter: null, panel: null })}>
      <span className="grid size-[30px] shrink-0 place-items-center text-muted"><Zap size={16} /></span>
      <span className="crew-row-copy"><strong>Automations</strong>{preview && <span>{preview}</span>}</span>
      {needs > 0 && <span className="shrink-0 text-xs font-semibold text-danger" aria-label={`${needs} need you`}>{needs}</span>}
    </button>
  </div>;
}

/** A bot's or channel's automations and pending check-backs, in its profile. */
export function ProfileTab({ chat, view }: { chat: CrewChat; view: CrewView }) {
  const { snapshot } = useAutomations();
  if (!snapshot) return <p className="text-xs text-muted">Loading...</p>;
  const mine = snapshot.automations.filter((entry) => sameChat(entry.chat, chat));
  const waits = snapshot.waits.filter((wait) => sameChat(wait.chat, chat));
  const goals = snapshot.goals.filter((goal) => sameChat(goal.chat, chat) && (goal.status === "working" || (goal.endedAt ?? 0) > snapshot.now - 24 * 3_600_000));
  const report = (error: unknown) => view.report(problemText(error));
  return <>
    <section>
      <h3>Automations</h3>
      {mine.length ? mine.map((entry) => <div key={entry.id} className="flex items-start gap-2 py-1.5">
        <StatusDot status={statusOf(entry)} />
        <button type="button" className="min-w-0 flex-1 text-left" onClick={() => openPage({ panel: entry.id, filter: chat })}>
          <span className="block truncate text-[13px] font-medium">{entry.name}</span>
          <span className="block truncate text-[11px] text-muted">{entry.needs ? "Needs you" : !entry.enabled ? "Paused"
            : entry.nextAt ? `Next ${formatInstant(entry.nextAt, snapshot.timeZone, snapshot.now)}` : triggerPhrase(entry, snapshot.timeZone)}</span>
        </button>
        <Switch checked={entry.enabled} label={entry.name} disabled={!!snapshot.problem} onChange={(on) => void act(() => api.setEnabled(entry.id, on)).catch(report)} />
      </div>) : <p className="text-xs text-muted">No automations yet.</p>}
      <button type="button" className="button mt-2" disabled={!!snapshot.problem} onClick={() => openPage({ filter: chat, editing: { kind: "new", chat } })}>New automation</button>
    </section>
    {(waits.length > 0 || goals.length > 0) && <section>
      <h3>Pending</h3>
      {goals.length > 0 && <GoalList goals={goals} view={view} now={snapshot.now} timeZone={snapshot.timeZone} compact />}
      {waits.map((wait) => <div key={wait.id} className="flex items-baseline gap-2 py-1 text-xs">
        <span className="min-w-0 flex-1"><span className="block truncate">{wait.label}</span>
          <span className="block text-[11px] text-muted">{wait.condition.kind === "time" ? `Checks back ${formatInstant(wait.condition.at, snapshot.timeZone, snapshot.now)}`
            : `Gives up ${formatInstant(wait.endsAt, snapshot.timeZone, snapshot.now)}`}{wait.problem ? ` · ${wait.problem}` : ""}</span></span>
        <LinkButton onClick={() => void act(() => api.cancelWait(wait.id)).catch(report)}>Cancel</LinkButton>
      </div>)}
    </section>}
  </>;
}

/** In the window header: this chat's automations, and whether run strips show in its transcript. */
export function HeaderButton({ view }: { view: CrewView }) {
  const { snapshot } = useAutomations();
  const shown = useRunCards();
  const [open, setOpen] = useState(false);
  const menu = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const away = (event: MouseEvent) => { if (!menu.current?.contains(event.target as Node)) setOpen(false); };
    const key = (event: KeyboardEvent) => { if (event.key === "Escape") setOpen(false); };
    window.addEventListener("mousedown", away); window.addEventListener("keydown", key);
    return () => { window.removeEventListener("mousedown", away); window.removeEventListener("keydown", key); };
  }, [open]);
  const chat = view.selected;
  const count = chat ? snapshot?.automations.filter((entry) => sameChat(entry.chat, chat)).length ?? 0 : 0;
  if (!chat || !count) return null;
  return <div ref={menu} className="relative">
    <button type="button" className="icon-button flex! items-center gap-1" aria-haspopup="menu" aria-expanded={open} aria-label={`Automation activity, ${count}`} onClick={() => setOpen(!open)}>
      <Zap size={14} /><span className="text-[11px]">{count}</span></button>
    {open && <div role="menu" className="crew-menu absolute! right-0 top-full mt-1">
      <button role="menuitem" onClick={() => { setOpen(false); openPage({ filter: chat, panel: null, view: "list" }); }}>Automations of {chatName(view.roster, chat)}</button>
      <button role="menuitemcheckbox" aria-checked={shown} onClick={() => runCards.set(!shown)}>{shown ? "Hide routine updates" : "Show routine updates"}</button>
      <button role="menuitem" onClick={() => { setOpen(false); openPage({ filter: chat, view: "runs", runsOf: null }); }}>Open run history</button>
    </div>}
  </div>;
}

function Toast() {
  const current = useToast();
  if (!current) return null;
  return <div role="status" className="fixed bottom-6 left-1/2 z-50 flex -translate-x-1/2 items-center gap-3 rounded-[10px] bg-ink px-4 py-2.5 text-xs text-on-ink shadow-[0_8px_30px_rgb(0_0_0/.18)]">
    <span>{current.text}</span>
    {current.undo && <button type="button" className="font-semibold underline-offset-2 hover:underline" onClick={() => {
      const undo = current.undo!;
      toast.set(null);
      void undo().then(() => showToast("Undone"), (error) => showToast(problemText(error)));
    }}>Undo</button>}
  </div>;
}

/** Always mounted: listens for the host's open/open-chat/problem events and draws the page and the toast. */
export function Overlay({ view }: { view: CrewView }) {
  const { open } = usePage();
  useCrewFeatureEvent(AUTOMATIONS_FEATURE, AUTOMATION_EVENTS.open, (payload) => {
    const id = payload && typeof payload === "object" && typeof (payload as { automationId?: unknown }).automationId === "string" ? (payload as { automationId: string }).automationId : null;
    openPage({ panel: id });
  });
  useCrewFeatureEvent(AUTOMATIONS_FEATURE, "open-chat", (payload) => {
    const chat = payload as CrewChat | null;
    if (chat && (chat.kind === "bot" || chat.kind === "channel") && typeof chat.id === "string") { view.select({ kind: chat.kind, id: chat.id }); closePage(); }
  });
  useCrewFeatureEvent(AUTOMATIONS_FEATURE, "problem", (payload) => { if (typeof payload === "string") view.report(payload); });
  return <>{open && <AutomationsPage view={view} />}<Toast /></>;
}
