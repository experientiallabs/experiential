import { useEffect, useRef, useState } from "react";
import { ChevronDown, ExternalLink, X } from "lucide-react";
import { Button, EmptyState, IconButton, Menu, useMenu, type MenuEntry } from "../../../ui/index.js";
import type { LocalAppCard } from "../../../../main/crew-features/localapps.js";
import type { CrewView } from "../../slots/types.js";
import { AppFrame } from "./AppFrame.js";
import { AppMark, byLine } from "./SavedApps.js";
import { api, messageOf, openLocalApps, reloadApps, useSavedApps, versionUrl } from "./store.js";
import { useT } from "../../locales/use-locale.js";

const when = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });

/** Newest follows each version the bot makes; choosing an older one keeps showing it. */
function Versions({ app, report }: { app: LocalAppCard; report: (problem: string) => void }) {
  const menu = useMenu();
  const t = useT();
  async function choose(n: number | null) {
    try { await api.keep(app.id, n); await reloadApps(); } catch (error) { report(messageOf(error)); }
  }
  const label = app.kept === null ? t("voice.apps.newest") : t("voice.apps.version", { version: app.kept });
  const entries: MenuEntry[] = [
    { id: "newest", label: t("voice.apps.newest"), hint: t("voice.apps.newestHint"), checked: app.kept === null, run: () => void choose(null) },
    { kind: "separator", id: "sep" },
    ...[...app.versions].reverse().map((version) => ({ id: `v${version.n}`, label: t("voice.apps.version", { version: version.n }),
      hint: app.kept === version.n ? t("voice.apps.kept") : when.format(version.createdAt), checked: app.kept === version.n, run: () => void choose(version.n) })),
  ];
  return <>
    <Button size="sm" aria-haspopup="menu" aria-expanded={menu.anchor !== null} onClick={(event) => menu.toggle(event.currentTarget)}>{label}<ChevronDown size={13} aria-hidden="true" /></Button>
    {menu.anchor && <Menu label={t("voice.apps.versions")} anchor={menu.anchor} close={menu.close} align="end" entries={entries} />}
  </>;
}

/** One saved app over the whole window: its page, who built it, its versions and where it came from. */
export function AppView({ id, view }: { id: string; view: CrewView }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const { list, loaded } = useSavedApps();
  const [problem, setProblem] = useState("");
  const t = useT();
  const app = list.find((entry) => entry.id === id);
  useEffect(() => { if (!dialog.current?.open) dialog.current?.showModal(); }, []);
  return <dialog ref={dialog} className="localapp-view" aria-label={app?.name ?? t("voice.apps.app")} onClose={() => openLocalApps(null)}>
    <header>
      {app && <>
        <AppMark app={app} size={28} />
        <span className="min-w-0"><strong className="block truncate text-[14px] font-semibold">{app.name}</strong><span className="block truncate text-xs text-muted">{byLine(app)}</span></span>
        <span className="ms-auto flex items-center gap-1">
          {app.chatExists && <Button size="sm" variant="ghost" onClick={() => { dialog.current?.close(); view.select(app.chat); }}>{t("voice.common.goToChat")}</Button>}
          <Button size="sm" variant="ghost" icon={<ExternalLink size={13} />} onClick={() => void api.open(app.id).catch((error) => setProblem(messageOf(error)))}>{t("voice.apps.ownWindow")}</Button>
          <Versions app={app} report={setProblem} />
        </span>
      </>}
      <IconButton className={app ? "" : "ms-auto"} label={t("voice.common.close")} icon={<X size={16} />} onClick={() => dialog.current?.close()} />
    </header>
    {(problem || (app && !app.chatExists)) && <p role={problem ? "alert" : "note"} className={`localapp-note${problem ? " text-danger" : ""}`}>
      {problem || t("voice.apps.chatRemoved", { name: app!.chatName })}</p>}
    {app ? <AppFrame key={`${app.id}-${app.shown}`} src={versionUrl(app, app.shown)} title={app.name} className="localapp-view-frame" bridge={{ openLink: api.openLink }} />
      : <EmptyState layout="page">{loaded ? t("voice.apps.removed") : t("voice.apps.loadingApp")}</EmptyState>}
  </dialog>;
}
