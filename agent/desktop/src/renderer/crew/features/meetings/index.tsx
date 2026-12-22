import { Mic, NotebookPen, Square } from "lucide-react";
import { Button } from "../../../ui/index.js";
import { useComposerMenu } from "../../composer/accessory-menu.js";
import { composerAccessories, composerBanners } from "../../slots/composer.js";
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
import { END_TEXT, recorder } from "./recorder.js";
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

/** "Record meeting notes" in a chat's "+" menu: the recording's card then stays in that chat. */
function ComposerRecord({ view }: { view: CrewView }) {
  const live = useSyncExternalStore(recorder.subscribe, recorder.get);
  const t = useT();
  const conversationId = view.conversationId;
  useComposerMenu("meetings-record", conversationId ? [{ id: "meetings-record", label: t("voice.meetings.recordHere"), icon: <Mic size={15} />, disabled: live.phase !== "idle",
    run: () => void recorder.start(conversationId) }] : null, 60);
  return null;
}

/**
 * A recording started from a chat, as a card above its message box: the timer and Stop while it records,
 * Transcribing while the notes are made, then the note (or Transcription failed, with Try again).
 */
function RecordingCard({ view }: { view: CrewView }) {
  const live = useSyncExternalStore(recorder.subscribe, recorder.get);
  const t = useT();
  if (!live.origin || live.origin !== view.conversationId) return null;
  const failed = live.canRetry;
  if (live.phase === "idle" && !live.ended && !live.problem) return null;
  return <section className="meetings-chat-card" role="region" aria-label={t("voice.meetings.card")}>
    {live.phase === "recording" ? <>
      <span className="meetings-live-dot" aria-hidden="true" style={{ opacity: 0.45 + live.level * 0.55 }} />
      <span className="min-w-0 flex-1" role="status">{t("voice.meetings.recordingAt", { time: clock(live.elapsedMs) })}</span>
      <Button size="sm" icon={<Square size={12} />} onClick={() => void recorder.stop("stopped")}>{t("voice.common.stop")}</Button>
    </> : live.phase === "starting" || live.phase === "saving" ? <span className="min-w-0 flex-1 text-muted" role="status">{live.phase === "starting" ? t("voice.meetings.starting") : t("voice.meetings.transcribing")}</span>
    : failed ? <>
      <span className="min-w-0 flex-1 text-danger" role="alert">{t("voice.meetings.transcribeFailed")}</span>
      <Button size="sm" onClick={() => void recorder.retry()}>{t("voice.meetings.tryAgain")}</Button>
      <Button size="sm" variant="ghost" onClick={() => recorder.dismiss()}>{t("voice.meetings.dismiss")}</Button>
    </> : live.ended ? <>
      <span className="min-w-0 flex-1" role="status">{t(END_TEXT[live.ended.reason])}</span>
      <Button size="sm" onClick={() => meetingsPage.open(live.ended!.noteId)}>{t("voice.meetings.openNote")}</Button>
      <Button size="sm" variant="ghost" onClick={() => recorder.dismiss()}>{t("voice.meetings.dismiss")}</Button>
    </> : <>
      <span className="min-w-0 flex-1 text-muted" role="alert">{live.problem}</span>
      <Button size="sm" variant="ghost" onClick={() => recorder.dismiss()}>{t("voice.meetings.dismiss")}</Button>
    </>}
  </section>;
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
composerAccessories.register({ id: "meetings-record", order: 60, render: ({ view }) => <ComposerRecord view={view} /> });
composerBanners.register({ id: "meetings-recording", order: 8, render: ({ view }) => <RecordingCard view={view} /> });
messageRenderers.register(toolRenderer({ id: "meetings-post", tool: "post_meeting_notes", render: ({ tool }) => <MeetingNotesCard tool={tool} /> }));
messageRenderers.register(toolRenderer({ id: "meetings-read", tool: "meeting_notes_read", render: ({ tool }) => <MeetingReadCard tool={tool} /> }));
profileTabs.register({ id: "meetings-plan", get label() { return t("voice.meetings.plan"); }, appliesTo: ["channel"], place: "settings", render: ({ channel }) => channel ? <PlanTab key={channel.id} channelId={channel.id} /> : null });
settingsSections.register({ id: "meetings-calendar", order: 70, get label() { return t("notices.calendar.section"); },
  rows: () => [t("notices.calendar.enable"), t("notices.calendar.whose"), t("notices.calendar.source")], render: (view) => <CalendarSettings view={view} /> });
