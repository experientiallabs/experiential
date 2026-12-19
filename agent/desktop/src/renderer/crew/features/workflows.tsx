/**
 * Saved workflows: the save offer under a finished run, the run card of a saved workflow, the card
 * of a bot's edit, the page with its sidebar row, the bot's profile tab and the setting. The
 * components live in `../workflows/`.
 */
import { cloneElement, isValidElement } from "react";
import { Workflow } from "lucide-react";
import { EDIT_TOOL, RUN_TOOL } from "../../../main/crew/workflows/types.js";
import { t } from "../locales/use-locale.js";
import { messageRenderers, eventRenderer, toolRenderer } from "../slots/messages.js";
import { promptRenderers } from "../slots/prompts.js";
import { overlays } from "../slots/overlays.js";
import { profileTabs } from "../slots/profile-tabs.js";
import { settingsSections } from "../slots/settings.js";
import { workspaceEntries } from "../slots/workspace.js";
import { captureOffered, CaptureCard, openCapture } from "../workflows/CaptureCard.js";
import { messageMenuItems } from "../slots/message-menu.js";
import { parseResume } from "../workflows/command.js";
import { EditCard, RunCard } from "../workflows/RunCard.js";
import { Overlay, ProfileTab, SettingsSection } from "../workflows/SavedPage.js";
import { openSavedWorkflows, usePage, useWorkflows, workflowsOffered } from "../workflows/store.js";

workspaceEntries.register({ id: "workflows", order: 26, label: () => t("automations.workflows.savedWorkflows"), description: () => t("ui.wsWorkflows"),
  useDetail: () => { const count = useWorkflows().list?.length ?? 0; return count ? t("automations.workflows.count", { count }) : null; }, icon: <Workflow size={16} />, open: () => openSavedWorkflows(),
  useHidden: () => !useWorkflows().offer, useOpen: () => usePage().open });
overlays.register({ id: "workflows", render: (view) => <Overlay key="workflows" view={view} /> });
profileTabs.register({ id: "workflows", order: 22, get label() { return t("voice.features.workflows"); }, appliesTo: ["bot"], place: "work", render: ({ bot, view }) => <ProfileTab bot={bot} view={view} /> });
settingsSections.register({ id: "workflows", get label() { return t("voice.features.savedWorkflows"); }, render: () => <SettingsSection key="workflows" /> });
messageRenderers.register(eventRenderer({ id: "workflows-capture", event: "run_start",
  render: ({ event, turn, running, view }) => event.type === "run_start" ? <CaptureCard event={event} turn={turn} running={running} view={view} /> : null }));
// The save offer is one quiet entry in a finished turn's menu, never a pill under the turn.
messageMenuItems.register({ id: "workflows-save", order: 40, appliesTo: ["bot"], icon: <Workflow size={15} />, label: () => t("automations.workflows.saveAs"),
  hidden: ({ turn, running, conversationId }) => !conversationId || !captureOffered(turn, running, workflowsOffered()),
  run: ({ turn, conversationId }) => { if (conversationId) openCapture(conversationId, turn.id); } });
messageRenderers.register(toolRenderer({ id: "workflows-run", tool: RUN_TOOL,
  render: ({ tool, toolId, turn, running, view }) => <RunCard tool={tool} toolId={toolId} turn={turn} running={running} view={view} /> }));
messageRenderers.register(toolRenderer({ id: "workflows-edit", tool: EDIT_TOOL, render: ({ tool, running }) => <EditCard tool={tool} running={running} /> }));
// S14: a resume message carries the run token for the bot; the bubble shows only "Continue from <step>".
// First (order 1), so it still holds the plain message bubble before other renderers (an answered hand-off, order 5) wrap it.
promptRenderers.register({ id: "workflows-resume", order: 1, render: ({ prompt, bubble }) => {
  const step = parseResume(prompt);
  return step !== null && isValidElement<{ text: string }>(bubble) ? cloneElement(bubble, { text: t("automations.workflows.continueFrom", { step }) }) : bubble;
} });
