import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { MoreHorizontal } from "lucide-react";
import { EmptyState, IconButton, Menu, useMenu, useToast, type MenuEntry } from "../../../ui/index.js";
import type { LocalAppCard } from "../../../../main/crew-features/localapps.js";
import { initials, type AvatarSize } from "../../Avatar.js";
import type { CrewView } from "../../slots/types.js";
import { t } from "../../locales/use-locale.js";
import { api, messageOf, openLocalApps, reloadApps, removeApp, undoRemoval, useSavedApps } from "./store.js";

/** An app's mark: its first letter on a plate in its bot's color; plain once the bot is gone. */
export function AppMark({ app, size = 32 }: { app: Pick<LocalAppCard, "name" | "chatColor" | "chatExists" | "chat">; size?: AvatarSize }) {
  const colored = app.chatExists && app.chat.kind === "bot" && app.chatColor;
  return <span aria-hidden="true" className="crew-avatar localapp-mark" data-color={colored ? app.chatColor : undefined} data-plain={colored ? undefined : ""}
    style={{ width: size, height: size, fontSize: Math.round(size * 0.42) }}>{initials(app.name)}</span>;
}

export const byLine = (app: LocalAppCard) => t("voice.apps.by", { name: app.chatName });

/** Rename in place: Enter saves, Escape cancels. */
function RenameField({ app, done }: { app: LocalAppCard; done: (problem?: string) => void }) {
  const [name, setName] = useState(app.name);
  const field = useRef<HTMLInputElement>(null);
  // Focused after the menu that opened it has handed focus back to its button.
  useEffect(() => { const frame = requestAnimationFrame(() => { field.current?.focus(); field.current?.select(); }); return () => cancelAnimationFrame(frame); }, []);
  async function save() {
    if (name.trim() === app.name) return done();
    try { await api.rename(app.id, name); await reloadApps(); done(); } catch (error) { done(messageOf(error)); }
  }
  const key = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "Enter") { event.preventDefault(); void save(); }
    if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); done(); }
  };
  return <input ref={field} className="localapp-rename" aria-label={t("voice.apps.renameApp", { name: app.name })} value={name} maxLength={80} onChange={(event) => setName(event.target.value)} onKeyDown={key} onBlur={() => void save()} />;
}

function AppCardView({ app, view, report }: { app: LocalAppCard; view: CrewView; report: (problem: string) => void }) {
  const menu = useMenu();
  const toast = useToast();
  const [renaming, setRenaming] = useState(false);
  const goToChat = () => { openLocalApps(null); view.select(app.chat); };
  const remove = () => { removeApp({ id: app.id, name: app.name }); toast.push(t("voice.apps.removedName", { name: app.name }), { undo: undoRemoval }); };
  const entries: MenuEntry[] = [
    { id: "open", label: t("voice.apps.openWindow"), run: () => void api.open(app.id).catch((error) => report(messageOf(error))) },
    ...(app.chatExists ? [{ id: "chat", label: t("voice.common.goToChat"), run: goToChat }] : []),
    // A launcher on the desktop that opens this app (its Crew link).
    app.onDesktop
      ? { id: "desktop", label: t("shell2.apps.removeDesktop"), run: () => void api.removeFromDesktop(app.id).then(() => { void reloadApps(); toast.push(t("shell2.apps.removedDesktop", { name: app.name })); }, (error) => report(messageOf(error))) }
      : { id: "desktop", label: t("shell2.apps.addDesktop"), run: () => void api.addToDesktop(app.id).then(() => { void reloadApps(); toast.push(t("shell2.apps.addedDesktop", { name: app.name })); }, (error) => report(messageOf(error))) },
    { kind: "separator", id: "sep" },
    { id: "rename", label: t("voice.common.rename"), run: () => setRenaming(true) },
    { id: "remove", label: t("common.remove"), danger: true, run: remove },
  ];
  return <div className="localapp-card" onContextMenu={(event) => { event.preventDefault(); menu.open({ x: event.clientX, y: event.clientY }); }}>
    <button type="button" className="localapp-thumb" aria-label={t("voice.common.openName", { name: app.name })} onClick={() => openLocalApps({ kind: "app", id: app.id })}>
      <AppMark app={app} />
    </button>
    <span className="min-w-0 flex-1 cursor-pointer" onClick={() => { if (!renaming) openLocalApps({ kind: "app", id: app.id }); }}>
      {renaming ? <RenameField app={app} done={(problem) => { setRenaming(false); if (problem) report(problem); }} />
        : <strong className="block truncate text-[13px] font-medium">{app.name}</strong>}
      <span className="block truncate text-xs text-muted">{app.chatExists ? byLine(app) : t("voice.apps.byRemoved", { name: app.chatName })}</span>
    </span>
    <IconButton size={24} label={t("voice.apps.more", { name: app.name })} aria-haspopup="menu" icon={<MoreHorizontal size={15} />} onClick={(event) => menu.toggle(event.currentTarget)} />
    {menu.anchor && <Menu label={t("voice.apps.menu", { name: app.name })} anchor={menu.anchor} close={menu.close} align="end" entries={entries} />}
  </div>;
}

/** Saved apps as a list of tiles, for the Apps page and a chat's Pages tab. */
export function SavedAppsGrid({ view, apps, empty }: { view: CrewView; apps: LocalAppCard[]; empty?: boolean }) {
  const [problem, setProblem] = useState("");
  if (!apps.length) return empty ? <EmptyState>{t("voice.apps.empty")}</EmptyState> : null;
  return <>
    <div className="localapp-grid">{apps.map((app) => <AppCardView key={app.id} app={app} view={view} report={setProblem} />)}</div>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </>;
}

/** The Apps page's "Saved apps" section. */
export function SavedAppsSection({ view }: { view: CrewView }) {
  const { list, loaded, problem } = useSavedApps();
  return <section aria-label={t("voice.apps.saved")} className="flex flex-col gap-1">
    <h3>{t("voice.apps.saved")}</h3>
    {!loaded ? <p className="text-xs text-muted">{t("voice.apps.loadingApps")}</p> : <SavedAppsGrid view={view} apps={list} empty />}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </section>;
}
