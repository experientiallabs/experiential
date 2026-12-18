import { useState, type KeyboardEvent } from "react";
import { MoreHorizontal } from "lucide-react";
import type { LocalAppCard } from "../../../../main/crew-features/localapps.js";
import { initials } from "../../Avatar.js";
import { ChatMenu } from "../../ChatMenu.js";
import type { CrewView } from "../../slots/types.js";
import { AppFrame } from "./AppFrame.js";
import { api, messageOf, openLocalApps, reloadApps, removeApp, undoRemoval, usePendingRemoval, useSavedApps, versionUrl } from "./store.js";

/** An app's mark: its first letter on a plate in its bot's color; plain once the bot is gone. */
export function AppMark({ app, size = 40 }: { app: Pick<LocalAppCard, "name" | "chatColor" | "chatExists" | "chat">; size?: number }) {
  const colored = app.chatExists && app.chat.kind === "bot" && app.chatColor;
  return <span aria-hidden="true" className="crew-avatar localapp-mark" data-color={colored ? app.chatColor : undefined} data-plain={colored ? undefined : ""}
    style={{ width: size, height: size, fontSize: Math.round(size * 0.42) }}>{initials(app.name)}</span>;
}

export const byLine = (app: LocalAppCard) => `By ${app.chatName}`;

/** Rename in place: Enter saves, Escape cancels. */
function RenameField({ app, done }: { app: LocalAppCard; done: (problem?: string) => void }) {
  const [name, setName] = useState(app.name);
  async function save() {
    if (name.trim() === app.name) return done();
    try { await api.rename(app.id, name); await reloadApps(); done(); } catch (error) { done(messageOf(error)); }
  }
  const key = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "Enter") { event.preventDefault(); void save(); }
    if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); done(); }
  };
  return <input className="localapp-rename" aria-label={`Rename ${app.name}`} autoFocus value={name} maxLength={80} onChange={(event) => setName(event.target.value)} onKeyDown={key} onBlur={() => void save()} />;
}

function AppCardView({ app, view, report }: { app: LocalAppCard; view: CrewView; report: (problem: string) => void }) {
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const [renaming, setRenaming] = useState(false);
  const [thumb, setThumb] = useState(false);
  const goToChat = () => { openLocalApps(null); view.select(app.chat); };
  return <div className="localapp-card" onContextMenu={(event) => { event.preventDefault(); setMenu({ x: event.clientX, y: event.clientY }); }}>
    <button type="button" className="localapp-thumb" aria-label={`Open ${app.name}`} onClick={() => openLocalApps({ kind: "app", id: app.id })}>
      <AppFrame src={versionUrl(app, app.shown)} title={`${app.name} thumbnail`} scripts={false} onLoad={() => setThumb(true)} className={thumb ? "" : "invisible"} />
      {!thumb && <AppMark app={app} />}
    </button>
    <div className="localapp-card-foot">
      <span className="min-w-0 flex-1">
        {renaming ? <RenameField app={app} done={(problem) => { setRenaming(false); if (problem) report(problem); }} />
          : <strong className="block truncate text-[13px] font-semibold">{app.name}</strong>}
        <span className="block truncate text-[11px] text-muted">{app.chatExists ? byLine(app) : `${byLine(app)} · chat removed`}</span>
      </span>
      <button type="button" className="icon-button" aria-label={`More for ${app.name}`} aria-haspopup="menu" onClick={(event) => {
        const box = event.currentTarget.getBoundingClientRect(); setMenu({ x: box.right - 180, y: box.bottom + 4 });
      }}><MoreHorizontal size={15} /></button>
    </div>
    {menu && <ChatMenu label={`${app.name} actions`} at={menu} close={() => setMenu(null)} actions={[
      { id: "open", label: "Open in its own window", run: () => void api.open(app.id).catch((error) => report(messageOf(error))) },
      ...(app.chatExists ? [{ id: "chat", label: "Go to chat", run: goToChat }] : []),
      { id: "rename", label: "Rename", separated: true, run: () => setRenaming(true) },
      { id: "remove", label: "Remove", danger: true, run: () => removeApp({ id: app.id, name: app.name }) },
    ]} />}
  </div>;
}

/** Saved apps as a grid of cards, for the Apps dialog and a chat's Pages tab. */
export function SavedAppsGrid({ view, apps, empty }: { view: CrewView; apps: LocalAppCard[]; empty?: boolean }) {
  const [problem, setProblem] = useState("");
  if (!apps.length) return empty ? <div className="localapp-empty"><strong>No saved apps yet</strong><span>Ask a bot to build a page, then Save as app.</span></div> : null;
  return <>
    <div className="localapp-grid">{apps.map((app) => <AppCardView key={app.id} app={app} view={view} report={setProblem} />)}</div>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </>;
}

/** "Removed <app>" with Undo, while the removal can still be taken back. Shown by each list that can remove. */
export function UndoToast() {
  const removal = usePendingRemoval();
  return removal ? <div role="status" className="localapp-toast">
    <span className="min-w-0 flex-1 truncate">Removed {removal.name}</span>
    <button type="button" className="button" onClick={undoRemoval}>Undo</button>
  </div> : null;
}

/** The Apps dialog's "Saved apps" section. */
export function SavedAppsSection({ view }: { view: CrewView }) {
  const { list, loaded, problem } = useSavedApps();
  return <section aria-label="Saved apps" className="flex flex-col gap-2">
    <h3>Saved apps</h3>
    {!loaded ? <p className="text-xs text-muted">Loading apps...</p> : <SavedAppsGrid view={view} apps={list} empty />}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
    <UndoToast />
  </section>;
}
