/**
 * Automations: what makes a bot or channel act on its own (schedules, webhooks, app events,
 * check-backs and waits). The page, chat cards, profile tab and entry points register here; the
 * components live in `../automations/`.
 */
import { Zap } from "lucide-react";
import { AUTOMATION_TOOLS } from "../../../main/crew/automations/types.js";
import { DeletedCard, RunHeader, TriggerCard, WaitLine } from "../automations/ChatCards.js";
import { GoalHeader, GoalStrip } from "../automations/Goals.js";
import { GoalsButton } from "../automations/GoalsPanel.js";
import { AutomationNote, RunPrompt } from "../automations/TaskBubble.js";
import { HooksAndWaits, Overlay, ProfileTab } from "../automations/Surfaces.js";
import { act, api, openAutomations, openPage, runCards, useAutomations, usePage } from "../automations/store.js";
import { t } from "../locales/use-locale.js";
import { composerGoals } from "../slots/composer.js";
import { headerActions } from "../slots/header.js";
import { eventRenderer, messageRenderers, toolRenderer } from "../slots/messages.js";
import { promptRenderers } from "../slots/prompts.js";
import { chatMenuItems } from "../slots/chat-menu.js";
import { overlays } from "../slots/overlays.js";
import { rowNotes } from "../slots/sidebar.js";
import { failedRoutineNote } from "../automations/logic.js";
import { profileTabs } from "../slots/profile-tabs.js";
import { newItems, workspaceEntries } from "../slots/workspace.js";
import { turnDecorations } from "../slots/turns.js";
import { nothingNew } from "../automations/chat-model.js";

workspaceEntries.register({ id: "automations", order: 25, label: () => t("automations.title"), description: () => t("ui.wsAutomations"),
  useDetail: () => { const on = useAutomations().snapshot?.automations.filter((entry) => entry.enabled).length ?? 0; return on ? t("ui.wsActive", { count: on }) : null; }, icon: <Zap size={16} />, open: () => openAutomations(),
  useCount: () => useAutomations().snapshot?.automations.filter((entry) => entry.needs).length ?? 0, useOpen: () => usePage().open });
newItems.register({ id: "automation", order: 40, label: () => t("automations.newAutomation"), run: () => openPage({ filter: null, panel: null, editing: { kind: "new" }, view: "list" }) });
// GP-19: a bot whose last routine run did not finish says so in its sidebar row, until a newer line comes in there.
rowNotes.register({ id: "automations-failed", useNote: (chat, lastAt) => failedRoutineNote(useAutomations().snapshot?.runs ?? [], chat, lastAt) });
overlays.register({ id: "automations", render: (view) => <Overlay key="automations" view={view} /> });
profileTabs.register({ id: "automations", order: 20, get label() { return t("voice.features.automations"); }, appliesTo: ["bot", "channel"], place: "work",
  openWork: ({ chat }) => openPage({ filter: { kind: chat.kind, id: chat.id }, panel: null, view: "list" }), render: ({ chat, view }) => <ProfileTab chat={chat} view={view} /> });
// GP-19: a bot's settings list its webhooks and what it is waiting on.
profileTabs.register({ id: "automations-hooks", order: 43, get label() { return t("automations.settings.section"); }, appliesTo: ["bot"], place: "settings",
  render: ({ chat, view }) => <HooksAndWaits chat={chat} view={view} /> });
// Whether routine run strips show in transcripts: a chat menu item, so the header carries no automation count.
chatMenuItems.register({ id: "automations-routine", get label() { return t(runCards.get() ? "automations.surfaces.hideRoutine" : "automations.surfaces.showRoutine"); },
  appliesTo: ["bot", "channel"], run: () => runCards.set(!runCards.get()) });
messageRenderers.register(toolRenderer({ id: "automations-trigger", tool: AUTOMATION_TOOLS.trigger,
  render: ({ tool, toolId, turn, view }) => <TriggerCard tool={tool} toolId={toolId} turn={turn} view={view} /> }));
messageRenderers.register(toolRenderer({ id: "automations-delete", tool: AUTOMATION_TOOLS.remove,
  render: ({ tool, toolId, turn }) => <DeletedCard tool={tool} toolId={toolId} turn={turn} /> }));
messageRenderers.register(toolRenderer({ id: "automations-check-back", tool: AUTOMATION_TOOLS.checkBack,
  render: ({ tool, toolId, turn }) => <WaitLine tool={tool} toolId={toolId} turn={turn} kind="check-back" /> }));
messageRenderers.register(toolRenderer({ id: "automations-wait", tool: AUTOMATION_TOOLS.waitUntil,
  render: ({ tool, toolId, turn }) => <WaitLine tool={tool} toolId={toolId} turn={turn} kind="wait" /> }));
promptRenderers.register({ id: "automations-request", render: ({ turn, prompt, bubble }) => <RunPrompt turn={turn} prompt={prompt} bubble={bubble} /> });
messageRenderers.register(eventRenderer({ id: "automations-run", event: "run_start", render: ({ event, turn, view, running }) => <RunHeader event={event} turn={turn} view={view} running={running} /> }));
messageRenderers.register(eventRenderer({ id: "automations-goal", event: "run_start", render: ({ turn, view }) => <GoalStrip turn={turn} view={view} /> }));
headerActions.register({ id: "automations-goal", order: 90, render: (view) => <GoalHeader key="automations-goal" view={view} /> });
headerActions.register({ id: "automations-goals", order: 91, render: (view) => <GoalsButton key="automations-goals" view={view} /> });
// One goal concept: a bot's "Work until done" and /goal start a goal here; a channel keeps its own "Finish together".
composerGoals.register({ id: "automations-goal", applies: ({ chat }) => chat.kind === "bot", start: async (text, { chat }) => { await act(() => api.startGoal(chat, text)); } });
turnDecorations.register({ id: "automations-note", above: ({ turn }) => <AutomationNote turn={turn} /> });
// GP-20: an unattended run with nothing new posts nothing; its run row says "Nothing new".
turnDecorations.register({ id: "automations-nothing-new", hidePrompt: ({ turn, running }) => nothingNew(turn, running), hideReply: ({ turn, running }) => nothingNew(turn, running) });
