import { useSyncExternalStore } from "react";
import { Section } from "../../CrewSidebar.js";
import { headerActions } from "../../slots/header.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import { overlays } from "../../slots/overlays.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import { settingsSections } from "../../slots/settings.js";
import { sidebarSections } from "../../slots/sidebar.js";
import { t, useT } from "../../locales/use-locale.js";
import { CalendarPrompt, CalendarSettings } from "./Calendar.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { MeetingNotesCard, MeetingReadCard } from "./MeetingCards.js";
import { MeetingsPage } from "./MeetingsPage.js";
import { PlanTab } from "./PlanTab.js";
import { recorder } from "./recorder.js";
import { clock, meetingsPage, shortDate, useMeetings, useMeetingsPage } from "./state.js";

const RECENT = 3;

/** The sidebar's Meeting notes: a live recording, the latest notes, and the way into the page. */
function MeetingsSection() {
  const { snapshot } = useMeetings();
  const live = useSyncExternalStore(recorder.subscribe, recorder.get);
  const page = useMeetingsPage();
  const t = useT();
  const notes = snapshot?.notes ?? [];
  return <Section title={t("voice.meetings.title")} add={() => meetingsPage.open()} addLabel={t("voice.meetings.openPage")}>
    <CalendarPrompt />
    {live.phase === "recording" && <div className="meetings-side-live">
      <button type="button" className="meetings-side-row" onClick={() => meetingsPage.open()} aria-label={t("voice.meetings.recordingAt", { time: clock(live.elapsedMs) })}>
        <span className="meetings-live-dot" aria-hidden="true" /><strong>{t("voice.meetings.recording")}</strong><span>{clock(live.elapsedMs)}</span>
      </button>
      <button type="button" className="meetings-side-stop" onClick={() => void recorder.stop("stopped")}>{t("voice.common.stop")}</button>
    </div>}
    {live.phase === "saving" && <p className="meetings-side-note" role="status">{t("voice.common.transcribing")}</p>}
    {notes.slice(0, RECENT).map((note) => <button key={note.id} type="button" className="meetings-side-row"
      aria-current={page.open && page.noteId === note.id ? "page" : undefined} onClick={() => meetingsPage.open(note.id)}>
      <strong>{note.title}</strong><span>{shortDate(note.date)}</span>
    </button>)}
    {notes.length > RECENT && <button type="button" className="meetings-side-more" onClick={() => meetingsPage.open(null)}>{t("voice.meetings.all", { count: notes.length })}</button>}
    {!notes.length && live.phase === "idle" && <button type="button" className="meetings-side-more" onClick={() => meetingsPage.open()}>{t("voice.meetings.recordOrImport")}</button>}
  </Section>;
}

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
  return <MeetingsPage view={view} />;
}

sidebarSections.register({ id: "meetings", order: 60, render: () => <MeetingsSection key="meetings" /> });
overlays.register({ id: "meetings", render: (view) => <MeetingsOverlay key="meetings" view={view} /> });
headerActions.register({ id: "meetings-recording", order: 10, render: () => <RecordingIndicator key="meetings-recording" /> });
messageRenderers.register(toolRenderer({ id: "meetings-post", tool: "post_meeting_notes", render: ({ tool }) => <MeetingNotesCard tool={tool} /> }));
messageRenderers.register(toolRenderer({ id: "meetings-read", tool: "meeting_notes_read", render: ({ tool }) => <MeetingReadCard tool={tool} /> }));
profileTabs.register({ id: "meetings-plan", get label() { return t("voice.meetings.plan"); }, appliesTo: ["channel"], render: ({ channel }) => channel ? <PlanTab key={channel.id} channelId={channel.id} /> : null });
settingsSections.register({ id: "meetings-calendar", order: 70, get label() { return t("notices.calendar.section"); },
  rows: () => [t("notices.calendar.enable"), t("notices.calendar.whose"), t("notices.calendar.source")], render: (view) => <CalendarSettings view={view} /> });
