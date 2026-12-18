import { useEffect, useState, useSyncExternalStore } from "react";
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
  /** Each turn's steps, plan and teammates under the bot's name. */
  toolActivity: boolean;
}
const KEY = "crew-chat-preferences";
const DEFAULTS: ChatPreferences = { sendKey: "enter", suggestReplies: false, toolActivity: true };
const listeners = new Set<() => void>();
let current: ChatPreferences | null = null;

export function chatPreferences(): ChatPreferences {
  if (current) return current;
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? "{}") as Partial<ChatPreferences>;
    current = { sendKey: saved.sendKey === "mod-enter" ? "mod-enter" : "enter", suggestReplies: saved.suggestReplies === true, toolActivity: saved.toolActivity !== false };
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

function Choice<T extends string>({ name, value, options, change }: { name: string; value: T; options: { value: T; label: string }[]; change(value: T): void }) {
  return <div className="appearance-options" role="radiogroup" aria-label={name}>
    {options.map((option) => <label key={option.value} className="appearance-choice">
      <input type="radio" name={name} checked={value === option.value} onChange={() => change(option.value)} />
      <span className="px-2">{option.label}</span>
    </label>)}
  </div>;
}

function AttachmentStorage() {
  const t = useT();
  const [use, setUse] = useState<{ bytes: number; files: number; max: number } | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => { void chatApi.attachmentStorage().then(setUse, (error) => setProblem(problemText(error))); }, []);
  return <div className="settings-row">
    <div className="settings-row-copy">
      <p className="settings-row-title">{t("chatui.settings.attachments")}</p>
      <p>{problem ?? (use ? t("chatui.settings.attachmentsUsed", { used: sizeLabel(use.bytes), max: sizeLabel(use.max) }) : t("chatui.settings.reading"))}</p>
    </div>
    <button type="button" className="button" disabled={!use?.files}
      onClick={() => void chatApi.clearAttachments().then(setUse, (error) => setProblem(problemText(error)))}>{t("chatui.settings.clear")}</button>
  </div>;
}

function ChatSettings() {
  const t = useT();
  const preferences = useChatPreferences();
  const mod = /Mac/.test(navigator.platform) ? "⌘" : "Ctrl";
  return <div>
    <div className="settings-row">
      <div className="settings-row-copy"><p className="settings-row-title">{t("chatui.settings.sendWith")}</p><p>{t("chatui.settings.sendWithHint")}</p></div>
      <Choice name={t("chatui.settings.sendWith")} value={preferences.sendKey} change={(sendKey) => setChatPreferences({ sendKey })}
        options={[{ value: "enter", label: t("chatui.settings.enter") }, { value: "mod-enter", label: t("chatui.settings.modEnter", { mod }) }]} />
    </div>
    <label className="settings-row cursor-pointer">
      <div className="settings-row-copy"><p className="settings-row-title">{t("chatui.settings.suggest")}</p><p>{t("chatui.settings.suggestHint")}</p></div>
      <input type="checkbox" role="switch" className="browser-access-switch" checked={preferences.suggestReplies} onChange={(event) => setChatPreferences({ suggestReplies: event.target.checked })} />
    </label>
    <AttachmentStorage />
    <label className="settings-row cursor-pointer">
      <div className="settings-row-copy"><p className="settings-row-title">{t("chatui.settings.activity")}</p><p>{t("chatui.settings.activityHint")}</p></div>
      <input type="checkbox" role="switch" className="browser-access-switch" checked={preferences.toolActivity} onChange={(event) => setChatPreferences({ toolActivity: event.target.checked })} />
    </label>
  </div>;
}

settingsSections.register({ id: "chat", order: 10, get label() { return t("chatui.settings.section"); }, rows: () => [t("chatui.settings.sendWith"), t("chatui.settings.suggest"), t("chatui.settings.attachments"), t("chatui.settings.activity")], render: () => <ChatSettings /> });
