import { composerAccessories, composerBanners } from "../../slots/composer.js";
import { headerActions } from "../../slots/header.js";
import { chatHeadingItems } from "../../slots/chat-menu.js";
import { Phone } from "lucide-react";
import { call, onRecordsChanged } from "./call-store.js";
import { timelineSources } from "../../slots/turns.js";
import { eventRenderer, messageFooters, messageRenderers, toolRenderer } from "../../slots/messages.js";
import { overlays } from "../../slots/overlays.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import { settingsSections } from "../../slots/settings.js";
import { sidebarSections } from "../../slots/sidebar.js";
import { t } from "../../locales/use-locale.js";
import { caps, letter, mod, registerCrewShortcut } from "../../palette/shortcuts.js";
import { AttachButton, AttachmentStrip } from "./Attachments.js";
import { AutoRead } from "./AutoRead.js";
import { BotMediaModels, BotVoiceTab } from "./BotVoiceTab.js";
import { CallBar, CallButton, CallPresence, CallRecordRow, ComposerCall, forgetQuietCalls, quietCallRows, TalkKey } from "./Call.js";
import { DictationButton } from "./Dictation.js";
import { AttachedFileCard, MediaToolCard, ReplyVoiceNote, ToolImagesCard, VoiceNoteCard, WidgetCard, WorkingFiles } from "./MediaCards.js";
import { PictureModelNote } from "./PictureModelNote.js";
import { MediaViewer } from "./MediaViewer.js";
import { MediaGenerationSettings, VoiceSettings } from "./Settings.js";
import { SpeakButton } from "./SpeakButton.js";

// Voice and media: read aloud, dictation, take-turns calls, voice notes, media cards and the viewer,
// bot voices and avatars. The host module is `main/crew-features/voice.ts`.

for (const tool of ["generate_image", "edit_image", "generate_video", "speak", "transcribe"]) {
  messageRenderers.register(toolRenderer({ id: `voice-${tool.replace(/_/g, "-")}`, tool, render: (props) => <MediaToolCard {...props} /> }));
}
messageRenderers.register(toolRenderer({ id: "voice-attach-file", tool: "attach_file", render: ({ tool, running, view }) => <AttachedFileCard tool={tool} running={running} view={view} /> }));
messageRenderers.register(toolRenderer({ id: "voice-widget", tool: "show_widget", render: ({ tool, running }) => <WidgetCard tool={tool} running={running} /> }));
messageRenderers.register(toolRenderer({ id: "voice-note", tool: "send_voice_note", render: ({ tool, running }) => <VoiceNoteCard tool={tool} running={running} /> }));
// A connector's pictures (V-787): any tool without its own card whose end lists saved images.
messageRenderers.register(eventRenderer({ id: "voice-tool-images", event: "tool_end",
  render: ({ event, view }) => event.type === "tool_end" && !messageRenderers.entries().some((entry) => "tool" in entry && entry.tool === event.name) ? <ToolImagesCard event={event} view={view} /> : null }));

messageFooters.register({ id: "voice-read-aloud", render: ({ turn, running, speaker, view }) =>
  <>
    <WorkingFiles turn={turn} running={running} view={view} />
    {!running && <ReplyVoiceNote turn={turn} view={view} />}
    <PictureModelNote turn={turn} speaker={speaker} />
    <div className="crew-message-footer">
      {!running && <SpeakButton id={`read-${turn.id}`} />}
      <CallRecordRow turn={turn} view={view} />
    </div>
  </> });

composerAccessories.register({ id: "voice-attach", order: 40, render: ({ view }) => <AttachButton view={view} /> });
composerAccessories.register({ id: "voice-dictation", order: 50, render: ({ view }) => <DictationButton view={view} /> });
composerAccessories.register({ id: "voice-call", order: 55, render: ({ view }) => <ComposerCall view={view} /> });
timelineSources.register({ id: "voice-quiet-calls", rows: quietCallRows });
onRecordsChanged(forgetQuietCalls);
composerBanners.register({ id: "voice-call", order: 10, inside: true, render: ({ view }) => <CallBar view={view} /> });
composerBanners.register({ id: "voice-attachments", order: 20, inside: true, render: ({ view }) => <AttachmentStrip view={view} /> });
headerActions.register({ id: "voice-call", order: 20, render: (view) => <CallButton view={view} /> });
chatHeadingItems.register({ id: "voice-call", appliesTo: ["channel"], label: (view) => t("voice.call.call", { name: view.channel?.name ?? "" }), icon: <Phone size={15} />,
  disabled: () => call.get() !== null, run: (view) => { if (view.selected) void call.start(view, view.selected); } });

profileTabs.register({ id: "media", order: 23, get label() { return t("voice.bot.media"); }, keywords: () => [t("voice.bot.imageModel"), t("voice.bot.videoModel"), "image", "video", "picture"], appliesTo: ["bot"], place: "settings", render: ({ bot, view }) => bot ? <BotMediaModels bot={bot} view={view} /> : null });
profileTabs.register({ id: "voice", order: 16, get label() { return t("voice.tab"); }, appliesTo: ["bot"], place: "settings", render: ({ bot, view }) => bot ? <BotVoiceTab bot={bot} view={view} /> : null });
settingsSections.register({ id: "voice", get label() { return t("voice.tab"); }, render: (view) => <VoiceSettings view={view} /> });
settingsSections.register({ id: "media", get label() { return t("voice.mediaSection"); }, render: () => <MediaGenerationSettings /> });

overlays.register({ id: "voice-viewer", render: (view) => <MediaViewer view={view} /> });
overlays.register({ id: "voice-auto-read", render: (view) => <AutoRead view={view} /> });
overlays.register({ id: "voice-talk-key", render: (view) => <TalkKey view={view} /> });
sidebarSections.register({ id: "voice-call", order: 10, render: (view) => <CallPresence view={view} /> });

// While a call is on: mute or unmute, and hang up. Without a call the press is left alone.
registerCrewShortcut({ id: "call-mute", group: "Chats", label: "nav.shortcutMute", keys: caps(["Mod", "Shift", "M"]),
  matches: (event, mac) => mod(event, mac, true) && letter(event, "m"),
  run: () => { const state = call.get(); if (!state) return false; call.setMuted(!state.muted); return true; } });
registerCrewShortcut({ id: "call-hang-up", group: "Chats", label: "nav.shortcutHangUp", keys: caps(["Mod", "Shift", "H"]),
  matches: (event, mac) => mod(event, mac, true) && letter(event, "h"),
  run: () => { if (!call.get()) return false; void call.hangUp(); return true; } });
