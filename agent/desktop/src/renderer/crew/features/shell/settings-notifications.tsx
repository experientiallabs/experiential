import { useEffect, useId, useState, type ReactNode } from "react";
import type { CrewChat } from "../../../../shared.js";
import type { FeedEntry, NotifyRule, ShellSettings } from "../../../../main/crew-features/shell/index.js";
import { Button, EmptyState, SettingsRow, SettingsSection as SettingsGroup } from "../../../ui/index.js";
import { BotAvatar, ChannelAvatar } from "../../Avatar.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { formatTime, problemOf, shell, SHELL, useShellStatus } from "./api.js";
import { Select, SwitchRow } from "./controls.js";

export function NotificationSettings({ view }: { view: CrewView }) {
  const t = useT();
  const { status } = useShellStatus();
  const [feed, setFeed] = useState<FeedEntry[]>([]);
  const [problem, setProblem] = useState("");
  const [tested, setTested] = useState<"" | "sent" | "none">("");
  const loadFeed = () => void shell.feed().then(setFeed, () => {});
  useEffect(loadFeed, []);
  useCrewFeatureEvent(SHELL, "changed", loadFeed);
  if (!status) return null;
  const notifications = status.settings.notifications;
  const change = (value: Partial<ShellSettings["notifications"]>) => void shell.change({ notifications: { ...notifications, ...value } }).catch((error) => setProblem(problemOf(error)));
  const rules: Array<{ value: NotifyRule; label: string }> = [{ value: "all", label: t("notify.all") }, { value: "needs-you", label: t("notify.needsYou") }, { value: "off", label: t("notify.off") }];
  const setRule = (chat: CrewChat, rule: NotifyRule) => void shell.setNotify(chat, rule).catch((error) => setProblem(problemOf(error)));
  return <>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <SettingsGroup>
      <SwitchRow title={t("notifications.enabled")} description={t("notifications.enabledHint")} checked={notifications.enabled} onChange={(enabled) => change({ enabled })} />
      <SwitchRow title={t("notifications.sound")} checked={notifications.sound} disabled={!notifications.enabled} onChange={(sound) => change({ sound })} />
      <SettingsRow title={t("notifications.test")} description={tested === "sent" ? t("notifications.testSent") : tested === "none" ? t("notifications.testNone") : undefined}>
        <Button disabled={!notifications.enabled} onClick={() => void shell.testNotification().then((shown) => setTested(shown ? "sent" : "none"), (error) => setProblem(problemOf(error)))}>{t("notifications.sendTest")}</Button>
        {navigator.platform.startsWith("Mac") && <Button onClick={() => void shell.openNotificationSettings().catch((error) => setProblem(problemOf(error)))}>{t("notifications.system")}</Button>}
      </SettingsRow>
    </SettingsGroup>
    <SettingsGroup title={t("notifications.when")}>
      <SwitchRow title={t("notifications.done")} description={t("notifications.doneHint")} checked={notifications.done} disabled={!notifications.enabled} onChange={(done) => change({ done })} />
      <SwitchRow title={t("notifications.needsYou")} description={t("notifications.needsYouHint")} checked={notifications.needsYou} disabled={!notifications.enabled} onChange={(needsYou) => change({ needsYou })} />
      <SwitchRow title={t("notifications.failed")} checked={notifications.failed} disabled={!notifications.enabled} onChange={(failed) => change({ failed })} />
      <SwitchRow title={t("notifications.spend")} checked={notifications.spend} disabled={!notifications.enabled} onChange={(spend) => change({ spend })} />
    </SettingsGroup>
    {(view.roster.bots.length > 0 || view.roster.channels.length > 0) && <SettingsGroup title={t("notifications.perChat")}>
      {view.roster.bots.map((bot) => <ChatRuleRow key={bot.id} avatar={<BotAvatar bot={bot} size={24} />} name={bot.name}
        label={t("notifications.ruleFor", { name: bot.name })} value={status.bots[bot.id]?.notify ?? "all"} options={rules} disabled={!notifications.enabled} onChange={(rule) => setRule({ kind: "bot", id: bot.id }, rule)} />)}
      {view.roster.channels.map((channel) => <ChatRuleRow key={channel.id} avatar={<ChannelAvatar size={24} />} name={channel.name}
        label={t("notifications.ruleFor", { name: channel.name })} value={status.channels[channel.id]?.notify ?? "all"} options={rules} disabled={!notifications.enabled} onChange={(rule) => setRule({ kind: "channel", id: channel.id }, rule)} />)}
    </SettingsGroup>}
    <section className="settings-group" aria-label={t("notifications.recent")}>
      <div className="crew-shell-heading"><h4>{t("notifications.recent")}</h4>
        {feed.length > 0 && <span className="crew-shell-actions">
          {status.feedUnread > 0 && <Button size="sm" variant="ghost" onClick={() => void shell.markAllRead()}>{t("notifications.markRead")}</Button>}
          <Button size="sm" variant="ghost" onClick={() => void shell.clearFeed()}>{t("notifications.clear")}</Button>
        </span>}
      </div>
      {feed.length === 0 ? <EmptyState>{t("notifications.none")}</EmptyState>
        : <ul className="crew-shell-list" aria-label={t("notifications.recent")}>{feed.slice(0, 50).map((entry) => <li key={entry.id}>
          <button type="button" className="crew-shell-feed" data-unread={entry.read ? undefined : ""} onClick={() => void shell.openNotice(entry.id)}>
            <span className="crew-shell-feed-copy"><strong>{entry.title}</strong>{entry.body && <span>{entry.body}</span>}</span>
            <time dateTime={new Date(entry.at).toISOString()}>{formatTime(entry.at)}</time>
          </button>
        </li>)}</ul>}
    </section>
  </>;
}

/** One bot or channel and when it notifies: its avatar and name as the row title, the rule on the end side. */
function ChatRuleRow({ avatar, name, label, value, options, disabled, onChange }: {
  avatar: ReactNode; name: string; label: string; value: NotifyRule; options: Array<{ value: NotifyRule; label: string }>; disabled: boolean; onChange: (rule: NotifyRule) => void;
}) {
  const id = useId();
  return <div className="crew-shell-chat-row">
    <SettingsRow title={<>{avatar}<span className="crew-shell-chat-name">{name}</span></>} controlId={id}>
      <Select id={id} label={label} value={value} options={options} disabled={disabled} onChange={onChange} />
    </SettingsRow>
  </div>;
}
