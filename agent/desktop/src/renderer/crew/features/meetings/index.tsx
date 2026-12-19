import { NotebookPen } from "lucide-react";
import { useSyncExternalStore } from "react";
import { headerActions } from "../../slots/header.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import { overlays } from "../../slots/overlays.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import { settingsSections } from "../../slots/settings.js";
import { workspaceEntries } from "../../slots/workspace.js";
import { t, useT } from "../../locales/use-locale.js";
import { CalendarSettings, useCalendarStartToast } from "./Calendar.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { MeetingNotesCard, MeetingReadCard } from "./MeetingCards.js";
import { MeetingsPage } from "./MeetingsPage.js";
import { PlanTab } from "./PlanTab.js";
import { recorder } from "./recorder.js";
import { clock, meetingsPage, useMeetings, useMeetingsPage } from "./state.js";

/** Shown in the window header while recording, whatever chat is open. */
function RecordingIndicator() {
  const live = useSyncExternalStore(recorder.subscribe, recorder.get);
  const t = useT();
  if (live.phase !== "recording") return null;
  return <button type="button" className="meetings-header-live" onClick={() => meetingsPage.open()} aria-label={t("voice.meetings.recordingOpen", { time: clock(live.elapsedMs) })}>
    <span className="meetings-live-dot" aria-hidden="true" />{clock(live.elapsedMs)}
  </button>;
}

/** The page, and the host's request to stop a recording (a bot's `meeting_recording_stop`). */
function MeetingsOverlay({ view }: { view: CrewView }) {
  useCrewFeatureEvent("meetings", "stop-recording", () => void recorder.stop("stopped"));
  useCalendarStartToast();
  return <MeetingsPage view={view} />;
}

workspaceEntries.register({ id: "meetings", order: 40, label: () => t("voice.meetings.title"), description: () => t("ui.wsMeetings"),
  useDetail: () => { const count = useMeetings().snapshot?.notes.length ?? 0; return count ? t("ui.wsNotes", { count }) : null; }, icon: <NotebookPen size={16} />, open: () => meetingsPage.open(),
  useOpen: () => useMeetingsPage().open });
overlays.register({ id: "meetings", render: (view) => <MeetingsOverlay key="meetings" view={view} /> });
headerActions.register({ id: "meetings-recording", order: 10, render: () => <RecordingIndicator key="meetings-recording" /> });
messageRenderers.register(toolRenderer({ id: "meetings-post", tool: "post_meeting_notes", render: ({ tool }) => <MeetingNotesCard tool={tool} /> }));
messageRenderers.register(toolRenderer({ id: "meetings-read", tool: "meeting_notes_read", render: ({ tool }) => <MeetingReadCard tool={tool} /> }));
profileTabs.register({ id: "meetings-plan", get label() { return t("voice.meetings.plan"); }, appliesTo: ["channel"], place: "settings", render: ({ channel }) => channel ? <PlanTab key={channel.id} channelId={channel.id} /> : null });
settingsSections.register({ id: "meetings-calendar", order: 70, get label() { return t("notices.calendar.section"); },
  rows: () => [t("notices.calendar.enable"), t("notices.calendar.whose"), t("notices.calendar.source")], render: (view) => <CalendarSettings view={view} /> });
