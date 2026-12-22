import { LayoutGrid, Plug } from "lucide-react";
import type { CrewBot, CrewChannel } from "../../../../shared.js";
import { requestChat } from "../../chat/commands-bus.js";
import { chatMenuItems } from "../../slots/chat-menu.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import { overlays } from "../../slots/overlays.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import { settingsSections } from "../../slots/settings.js";
import { newItems, workspaceEntries } from "../../slots/workspace.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import type { ShareApi } from "../../../../main/crew-features/share.js";
import { AppsDialog } from "./AppsDialog.js";
import { ExportCard, cardToken } from "./ExportCard.js";
import { ExportDialog } from "./ExportDialog.js";
import { PublishDialog } from "./PublishDialog.js";
import { ImportDialog } from "./ImportDialog.js";
import { ReviewDialog } from "./ReviewDialog.js";
import { messageOf } from "./ShareDialog.js";
import { SharingSettings } from "./SharingSettings.js";
import { SharingTab } from "./SharingTab.js";
import { openShare, useShareScreen } from "./store.js";
import { TemplateGallery } from "./TemplateGallery.js";
import "./department-exporters.js";
import { t } from "../../locales/use-locale.js";
import { Card } from "../../../ui/index.js";

const api = crewFeature<ShareApi>("share");
const isChannel = (record: CrewBot | CrewChannel): record is CrewChannel => "leadId" in record;
const targetOf = (record: CrewBot | CrewChannel) => isChannel(record) ? { kind: "channel" as const, id: record.id } : { kind: "bot" as const, id: record.id };

workspaceEntries.register({ id: "templates", order: 60, label: () => t("sharing.templates"), description: () => t("ui.wsTemplates"), icon: <LayoutGrid size={16} />, open: () => openShare({ kind: "gallery" }) });
workspaceEntries.register({ id: "apps", order: 70, label: () => t("sharing.apps.title"), description: () => t("ui.wsApps"), icon: <Plug size={16} />, open: () => openShare({ kind: "apps" }) });
// GP-43: one template surface, reached from + as well as the Workspace: the Templates page (teams and bots).
newItems.register({ id: "templates", order: 88, label: () => t("sharing.menu.templates"), run: () => openShare({ kind: "gallery" }) });
newItems.register({ id: "import", order: 90, label: () => t("shellui.empty.import"), run: () => openShare({ kind: "import" }) });

chatMenuItems.register({ id: "share-template", order: 51, group: "share", get label() { return t("sharing.saveTemplate"); }, appliesTo: ["bot", "channel"],
  run: async (record) => { await api.saveTemplate(targetOf(record)); openShare({ kind: "gallery" }); } });
chatMenuItems.register({ id: "share-transcript", order: 52, group: "share", get label() { return t("sharing.menu.conversation"); }, appliesTo: ["bot", "channel"],
  run: async (record) => { await api.exportConversation(targetOf(record)); } });
// GP-43: the conversation as Markdown on the clipboard, beside saving it as a file.
chatMenuItems.register({ id: "share-transcript-copy", order: 53, group: "share", get label() { return t("sharing.menu.copyConversation"); }, appliesTo: ["bot", "channel"],
  run: async (record, view) => {
    try { await window.desktop.copyText(await api.conversationMarkdown(targetOf(record))); requestChat({ type: "toast", text: t("sharing.menu.copiedConversation") }); }
    catch { view.report(t("chatui.heading.copyFailed")); }
  } });

profileTabs.register({ id: "share", order: 90, get label() { return t("sharing.tab.label"); }, appliesTo: ["bot", "channel"], place: "settings", render: ({ bot, channel, view }) => <SharingTab bot={bot} channel={channel} view={view} /> });

settingsSections.register({ id: "share", order: 50, get label() { return t("sharing.tab.label"); }, render: (view) => <SharingSettings view={view} /> });

/** The open sharing screen, plus the host's events: a bot opened a review, or the roster changed from the CLI. */
function ShareOverlay({ view }: { view: CrewView }) {
  const screen = useShareScreen();
  useCrewFeatureEvent("share", "review", (payload) => {
    const token = (payload as { token?: unknown })?.token;
    if (typeof token === "string") openShare({ kind: "review", token, from: "chat" });
  });
  useCrewFeatureEvent("share", "roster-changed", () => { void view.refresh().catch((error) => view.report(messageOf(error))); });
  const close = () => openShare(null);
  switch (screen?.kind) {
    case "export": return <ExportDialog key={JSON.stringify(screen.target)} target={screen.target} close={close} />;
    case "gallery": return <TemplateGallery key="gallery" close={close} />;
    // A template's review opens over the Templates page, which stays behind it.
    case "import": return <ImportDialog key={screen.found ? "import-found" : "import"} found={screen.found} close={close} />;
    case "review": return <>
      {screen.from === "gallery" && <TemplateGallery key="gallery" close={close} covered />}
      <ReviewDialog key={screen.token} token={screen.token} from={screen.from} view={view} close={close} />
    </>;
    case "apps": return <AppsDialog key="apps" view={view} focus={screen.connector} close={close} />;
    case "publish": return "token" in screen ? <PublishDialog key={screen.token} token={screen.token} close={close} /> : <PublishDialog key="publish" target={screen.target} close={close} />;
    default: return null;
  }
}
// A bot's export in chat is a card with the same actions as the Export dialog.
messageRenderers.register(toolRenderer({ id: "share-card", tool: "crew_share", render: ({ tool, running }) => {
  const token = tool.done && !tool.error ? cardToken(tool.output) : null;
  if (token) return <ExportCard token={token} />;
  return <Card className="crew-handoff" aria-label={t("sharing.crewFile")}><p className="text-xs text-muted">{running && !tool.done ? t("sharing.card.preparing") : tool.output.split("\n")[0]}</p></Card>;
} }));

overlays.register({ id: "share", render: (view) => <ShareOverlay view={view} /> });

