import { useEffect, useId, useState, useSyncExternalStore } from "react";
import { Button, Segmented, SettingsRow, SettingsSection, Switch } from "../../ui/index.js";
import { accept, appearance, useAppearance } from "../features/appearance/api.js";
import { sizeLabel } from "../composer/keys.js";
import { chatApi, problemText } from "./useConversation.js";
import { settingsSections } from "../slots/settings.js";
import { t, useT } from "../locales/use-locale.js";

/** Chat preferences kept on this device. */
export interface ChatPreferences {
  /** "enter": Enter sends and Shift+Enter starts a line. "mod-enter": ⌘/Ctrl+Enter sends. */
  sendKey: "enter" | "mod-enter";
  /** A faded suggestion for the next message after each reply (a small extra model call). */
  suggestReplies: boolean;
  /** What the send key does while the bot works: steer the running turn, or queue for after it. Mod+Enter does the other. */
  whileWorking: "steer" | "queue";
  /** A bot's threads as tabs over its chat. */
  threadTabs: boolean;
}
const KEY = "crew-chat-preferences";
const DEFAULTS: ChatPreferences = { sendKey: "enter", suggestReplies: false, whileWorking: "steer", threadTabs: false };
const listeners = new Set<() => void>();
let current: ChatPreferences | null = null;

export function chatPreferences(): ChatPreferences {
  if (current) return current;
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? "{}") as Partial<ChatPreferences>;
    current = { sendKey: saved.sendKey === "mod-enter" ? "mod-enter" : "enter", suggestReplies: saved.suggestReplies === true,
      whileWorking: saved.whileWorking === "queue" ? "queue" : "steer", threadTabs: saved.threadTabs === true };
  } catch { current = { ...DEFAULTS }; }
  return current;
}
export function setChatPreferences(change: Partial<ChatPreferences>): void {
  current = { ...chatPreferences(), ...change };
  try { localStorage.setItem(KEY, JSON.stringify(current)); } catch { /* Kept for this session. */ }
  for (const listener of listeners) listener();
}
export function useChatPreferences(): ChatPreferences {
  return useSyncExternalStore((notify) => { listeners.add(notify); return () => { listeners.delete(notify); }; }, chatPreferences);
}

function AttachmentStorage() {
  const t = useT();
  const [use, setUse] = useState<{ bytes: number; files: number; max: number } | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => { void chatApi.attachmentStorage().then(setUse, (error) => setProblem(problemText(error))); }, []);
  return <SettingsRow title={t("chatui.settings.attachments")} description={problem ?? (use ? t("chatui.settings.attachmentsUsed", { used: sizeLabel(use.bytes), max: sizeLabel(use.max) }) : t("chatui.settings.reading"))}>
    <Button disabled={!use?.files} onClick={() => void chatApi.clearAttachments().then(setUse, (error) => setProblem(problemText(error)))}>{t("chatui.settings.clear")}</Button>
  </SettingsRow>;
}

/** The one switch for a reply's steps: the appearance setting every chat reads. */
function ShowSteps() {
  const t = useT();
  const status = useAppearance();
  const id = useId();
  const [shown, setShown] = useState(status?.prefs.showSteps ?? true);
  useEffect(() => { if (status) setShown(status.prefs.showSteps); }, [status?.prefs.showSteps]);
  return <SettingsRow title={t("appearance.chat.showSteps")} description={t("appearance.chat.showStepsHint")} controlId={id}>
    <Switch id={id} checked={shown} disabled={!status} onChange={(event) => {
      const showSteps = event.target.checked;
      setShown(showSteps);
      void appearance.change({ showSteps }).then(accept, () => setShown(!showSteps));
    }} />
  </SettingsRow>;
}

function ChatSettings() {
  const t = useT();
  const preferences = useChatPreferences();
  const suggestId = useId();
  const tabsId = useId();
  const mod = /Mac/.test(navigator.platform) ? "⌘" : "Ctrl";
  return <SettingsSection>
    <SettingsRow title={t("chatui.settings.sendWith")} description={t("chatui.settings.sendWithHint")}>
      <Segmented<ChatPreferences["sendKey"]> label={t("chatui.settings.sendWith")} value={preferences.sendKey} onChange={(sendKey) => setChatPreferences({ sendKey })}
        options={[{ value: "enter", label: t("chatui.settings.enter") }, { value: "mod-enter", label: t("chatui.settings.modEnter", { mod }) }]} />
    </SettingsRow>
    <SettingsRow title={t("nav.whileWorking")} description={t("nav.whileWorkingHint", { mod })}>
      <Segmented<ChatPreferences["whileWorking"]> label={t("nav.whileWorking")} value={preferences.whileWorking} onChange={(whileWorking) => setChatPreferences({ whileWorking })}
        options={[{ value: "steer", label: t("nav.steer") }, { value: "queue", label: t("nav.queue") }]} />
    </SettingsRow>
    <SettingsRow title={t("chatui.settings.suggest")} description={t("chatui.settings.suggestHint")} controlId={suggestId}>
      <Switch id={suggestId} checked={preferences.suggestReplies} onChange={(event) => setChatPreferences({ suggestReplies: event.target.checked })} />
    </SettingsRow>
    <SettingsRow title={t("chatActions.threadTabs")} description={t("chatActions.threadTabsHint")} controlId={tabsId}>
      <Switch id={tabsId} checked={preferences.threadTabs} onChange={(event) => setChatPreferences({ threadTabs: event.target.checked })} />
    </SettingsRow>
    <ShowSteps />
    <AttachmentStorage />
    <StopAllRow />
  </SettingsSection>;
}

/** Stop all work: every bot's turn and channel round stops now; no bot is paused and waiting messages stay. */
function StopAllRow() {
  const t = useT();
  const [said, setSaid] = useState("");
  return <SettingsRow title={t("roster.stopAll")} description={said || t("roster.stopAllHint")}>
    <Button size="sm" onClick={() => void window.desktop.crew.stopAll().then((count) => setSaid(t("roster.stopped", { count })), (error: Error) => setSaid(error.message))}>{t("roster.stopAll")}</Button>
  </SettingsRow>;
}

settingsSections.register({ id: "chat", order: 10, get label() { return t("chatui.settings.section"); }, rows: () => [t("chatui.settings.sendWith"), t("nav.whileWorking"), t("chatui.settings.suggest"), t("chatActions.threadTabs"), t("appearance.chat.showSteps"), t("chatui.settings.attachments"), t("roster.stopAll")], render: () => <ChatSettings /> });
