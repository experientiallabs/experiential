import { useEffect, useState } from "react";
import type { ChatApp } from "../../../../main/crew-features/localapps.js";
import { SHOWN_PAGE } from "../../../../main/crew/local-apps-marker.js";
import type { RunEvent, Turn } from "../../../../shared.js";
import { eventRenderer, messageRenderers, toolRenderer } from "../../slots/messages.js";
import { overlays } from "../../slots/overlays.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import type { CrewView } from "../../slots/types.js";
import { AppFrame } from "./AppFrame.js";
import { Button, Card } from "../../../ui/index.js";
import { AppView } from "./AppView.js";
import { PagesTab } from "./PagesTab.js";
import { PreviewPanel } from "./PreviewPanel.js";
import { api, messageOf, openLocalApps, reloadApps, useLocalAppsScreen } from "./store.js";
import { t, useT } from "../../locales/use-locale.js";

profileTabs.register({ id: "localapps", order: 40, get label() { return t("voice.apps.pages"); }, appliesTo: ["bot", "channel"], place: "work", render: ({ chat, view }) => <PagesTab chat={chat} view={view} /> });

/** A page a bot showed with `crew_show_page`, as it was when shown. */
function ShownPage({ output, view }: { output: string; view: CrewView }) {
  const marker = SHOWN_PAGE.exec(output);
  const [note, setNote] = useState("");
  const t = useT();
  if (!marker) return null;
  const hash = marker[1]!, path = marker[2]!;
  const src = `crew-app://page-${hash}/${path.split("/").map(encodeURIComponent).join("/")}`;
  async function save() {
    if (!view.selected) return;
    try { const app = await api.save(view.selected, path); await reloadApps(); setNote(t("voice.apps.savedAs", { name: app.name })); } catch (error) { setNote(messageOf(error)); }
  }
  return <Card padding="flush" className="localapp-inline" aria-label={t("voice.apps.page", { path })}>
    <header><span className="min-w-0 flex-1 truncate" dir="ltr">{path}</span>
      {note && <span role="status" className="text-muted">{note}</span>}
      {view.selected && <Button size="sm" variant="ghost" onClick={() => openLocalApps({ kind: "preview", chat: view.selected!, path })}>{t("voice.apps.preview")}</Button>}
      {view.selected && <Button size="sm" variant="ghost" onClick={() => void save()}>{t("voice.common.saveAsApp")}</Button>}
    </header>
    <AppFrame src={src} title={path} height={360} bridge={{ openLink: api.openLink, message: view.insert }} />
  </Card>;
}
messageRenderers.register(toolRenderer({ id: "localapps-shown", tool: "crew_show_page",
  render: ({ tool, view }) => tool.done && !tool.error ? <ShownPage output={tool.output} view={view} /> : null }));

/** The app a connector tool names, beside that tool's result, when the connector may show apps. */
function ConnectorApp({ event, turn, view }: { event: Extract<RunEvent, { type: "tool_end" }>; turn: Turn; view: CrewView }) {
  const [app, setApp] = useState<ChatApp | null>(null);
  const conversationId = view.conversationId;
  useEffect(() => {
    if (!conversationId || event.isError) return;
    let live = true;
    api.chatApp(conversationId, event.name).then((found) => { if (live) setApp(found); }, () => {});
    return () => { live = false; };
  }, [conversationId, event.name, event.isError]);
  if (!app) return null;
  const start = turn.events.find((entry) => entry.type === "tool_start" && entry.id === event.id);
  const args = start?.type === "tool_start" ? start.args : {};
  return <Card padding="flush" className="localapp-inline" aria-label={t("voice.apps.connector")}>
    <AppFrame src={app.url} title={t("voice.apps.connector")} height={360} bridge={{
      tool: { args, output: event.output, isError: event.isError }, openLink: api.openLink, message: view.insert,
      callTool: (name, values) => api.chatAppCall(app.host, name, values),
    }} />
  </Card>;
}
messageRenderers.register(eventRenderer({ id: "localapps-connector", event: "tool_end",
  render: ({ event, turn, view }) => event.type === "tool_end" && event.name.startsWith("mcp__") ? <ConnectorApp event={event} turn={turn} view={view} /> : null }));

/** The open preview or app. */
function LocalAppsOverlay({ view }: { view: CrewView }) {
  const screen = useLocalAppsScreen();
  return <>
    {screen?.kind === "preview" && <PreviewPanel key={`${screen.chat.id}-${screen.path}`} chat={screen.chat} path={screen.path} view={view} />}
    {screen?.kind === "app" && <AppView key={screen.id} id={screen.id} view={view} />}
  </>;
}
overlays.register({ id: "localapps", render: (view) => <LocalAppsOverlay view={view} /> });
