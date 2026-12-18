import { LayoutGrid, Plug } from "lucide-react";
import type { ReactNode } from "react";
import type { CrewBot, CrewChannel } from "../../../../shared.js";
import { Section } from "../../CrewSidebar.js";
import { chatMenuItems } from "../../slots/chat-menu.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import { overlays } from "../../slots/overlays.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import { settingsSections } from "../../slots/settings.js";
import { sidebarSections } from "../../slots/sidebar.js";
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
import { libraryRows, openShare, useShareScreen } from "./store.js";
import { useConnectors } from "../../../components/Connectors.js";
import { Fragment } from "react";
import { TemplateGallery } from "./TemplateGallery.js";
import "./department-exporters.js";
import { t, useT } from "../../locales/use-locale.js";

const api = crewFeature<ShareApi>("share");
const isChannel = (record: CrewBot | CrewChannel): record is CrewChannel => "leadId" in record;
const targetOf = (record: CrewBot | CrewChannel) => isChannel(record) ? { kind: "channel" as const, id: record.id } : { kind: "bot" as const, id: record.id };

/** A row of the sidebar's Library section: an icon plate, a label and an optional line. Other features add rows through `libraryRows`. */
export function LibraryRow({ icon, label, line, open }: { icon: ReactNode; label: string; line?: string; open: () => void }) {
  return <button className="crew-row share-library-row" aria-label={label} title={line} onClick={open}>
    <span className="share-library-icon" aria-hidden="true">{icon}</span>
    <span className="crew-row-copy"><strong>{label}</strong>{line && <span>{line}</span>}</span>
  </button>;
}

/** Apps, with a nudge to connect one while none is connected. */
function AppsRow() {
  const t = useT();
  const { rows } = useConnectors();
  const connected = rows.filter((row) => row.connectionId).length;
  return <LibraryRow icon={<Plug size={15} />} label={t("sharing.apps.title")} line={connected ? undefined : t("sharing.library.connect")} open={() => openShare({ kind: "apps" })} />;
}

/** The sidebar's Library section: Templates, Apps, then rows other features add. */
function LibrarySection() {
  const t = useT();
  return <Section title={t("sharing.library.title")} add={() => openShare({ kind: "import" })} addLabel={t("sharing.library.import")}>
    <LibraryRow icon={<LayoutGrid size={15} />} label={t("sharing.templates")} open={() => openShare({ kind: "gallery" })} />
    <AppsRow />
    {libraryRows.entries().map((row) => <Fragment key={row.id}>{row.render()}</Fragment>)}
  </Section>;
}

sidebarSections.register({ id: "share-library", order: 50, render: () => <LibrarySection /> });

chatMenuItems.register({ id: "share-export", order: 50, get label() { return t("sharing.exportAction"); }, appliesTo: ["bot", "channel"], run: (record) => openShare({ kind: "export", target: targetOf(record) }) });
chatMenuItems.register({ id: "share-template", order: 51, get label() { return t("sharing.saveTemplate"); }, appliesTo: ["bot", "channel"],
  run: async (record) => { await api.saveTemplate(targetOf(record)); openShare({ kind: "gallery" }); } });
chatMenuItems.register({ id: "share-transcript", order: 52, get label() { return t("sharing.menu.conversation"); }, appliesTo: ["bot", "channel"],
  run: async (record) => { await api.exportConversation(targetOf(record)); } });

profileTabs.register({ id: "share", order: 90, get label() { return t("sharing.tab.label"); }, appliesTo: ["bot", "channel"], render: ({ bot, channel, view }) => <SharingTab bot={bot} channel={channel} view={view} /> });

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
    case "import": return <ImportDialog key={screen.found ? "import-found" : "import"} found={screen.found} close={close} />;
    case "review": return <ReviewDialog key={screen.token} token={screen.token} from={screen.from} view={view} close={close} />;
    case "apps": return <AppsDialog key="apps" view={view} focus={screen.connector} close={close} />;
    case "publish": return "token" in screen ? <PublishDialog key={screen.token} token={screen.token} close={close} /> : <PublishDialog key="publish" target={screen.target} close={close} />;
    default: return null;
  }
}
// A bot's export in chat is a card with the same actions as the Export dialog.
messageRenderers.register(toolRenderer({ id: "share-card", tool: "crew_share", render: ({ tool, running }) => {
  const token = tool.done && !tool.error ? cardToken(tool.output) : null;
  if (token) return <ExportCard token={token} />;
  return <section className="crew-handoff" aria-label={t("sharing.crewFile")}><p className="text-xs text-muted">{running && !tool.done ? t("sharing.card.preparing") : tool.output.split("\n")[0]}</p></section>;
} }));

overlays.register({ id: "share", render: (view) => <ShareOverlay view={view} /> });

