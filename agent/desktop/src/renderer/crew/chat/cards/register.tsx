import { eventRenderer, messageRenderers, toolRenderer } from "../../slots/messages.js";
import type { CrewView } from "../../slots/types.js";
import { useDismissed } from "./pending.js";
import { ConnectorCard, NoticeCard, ProfileChangeCard, SecretCard, SignInCard } from "./ToolCards.js";
import { TurnFiles } from "./TurnFiles.js";
import { compactedLine, retryLine } from "./runtime-lines.js";
import type { ToolView } from "../../../events.js";
import { t } from "../../locales/use-locale.js";

const botName = (view: CrewView) => view.bot?.name ?? t("crew.app.theBot");
const str = (value: unknown) => typeof value === "string" ? value.trim() : "";

function Dismissable({ view, toolId, tool, kind, running }: { view: CrewView; toolId: string; tool: ToolView; kind: "connector" | "notice"; running: boolean }) {
  const [dismissed, dismiss] = useDismissed(view.conversationId);
  const hidden = dismissed.has(toolId);
  if (kind === "notice") return tool.error ? null
    : <NoticeCard title={str(tool.args.title)} body={str(tool.args.body)} dismissed={hidden} dismiss={() => dismiss(toolId)} />;
  return <ConnectorCard tool={tool} running={running} conversationId={view.conversationId} botName={botName(view)} botId={view.bot?.id} dismissed={hidden} dismiss={() => dismiss(toolId)} />;
}

messageRenderers.register(toolRenderer({ id: "card-secret", tool: "request_secret",
  render: ({ tool, running, view }) => <SecretCard tool={tool} running={running} conversationId={view.conversationId} botName={botName(view)} insert={view.insert} /> }));
messageRenderers.register(toolRenderer({ id: "card-sign-in", tool: "request_sign_in",
  render: ({ tool, running, view }) => <SignInCard tool={tool} running={running} conversationId={view.conversationId} botName={botName(view)} insert={view.insert} /> }));
messageRenderers.register(toolRenderer({ id: "card-profile-change", tool: "update_my_profile",
  render: ({ tool, view }) => <ProfileChangeCard tool={tool} botName={botName(view)} nameOf={(id) => view.roster.bots.find((bot) => bot.id === id)?.name} /> }));
messageRenderers.register(toolRenderer({ id: "card-connector", tool: "suggest_connector",
  render: ({ tool, toolId, running, view }) => <Dismissable view={view} toolId={toolId} tool={tool} kind="connector" running={running} /> }));
messageRenderers.register(toolRenderer({ id: "card-notice", tool: "show_notice",
  render: ({ tool, toolId, running, view }) => <Dismissable view={view} toolId={toolId} tool={tool} kind="notice" running={running} /> }));
// The files a turn wrote, once it finished: drawn at the turn's last file listing.
messageRenderers.register(eventRenderer({ id: "card-turn-files", event: "files",
  render: ({ event, turn, running, view }) => {
    if (running || !view.conversationId || turn.events.findLast((item) => item.type === "files") !== event) return null;
    const previous = view.turns.filter((item) => item.index < turn.index).at(-1);
    return <TurnFiles turn={turn} conversationId={view.conversationId} previous={previous} />;
  } }));
// A model request tried again (once per turn, counting), and earlier messages summarized to make room.
messageRenderers.register(eventRenderer({ id: "runtime-retrying", event: "retrying",
  render: ({ event, turn }) => { const line = retryLine(event, turn); return line ? <p className="crew-event-line" role="status">{line}</p> : null; } }));
messageRenderers.register(eventRenderer({ id: "runtime-compacted", event: "compacted",
  render: ({ event }) => { const line = compactedLine(event); return line ? <p className="crew-event-line">{line}</p> : null; } }));
