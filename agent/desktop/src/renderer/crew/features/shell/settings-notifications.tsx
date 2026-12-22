import { useId, useState, type ReactNode } from "react";
import { Plus, X } from "lucide-react";
import type { CrewChat } from "../../../../shared.js";
import type { NotifyRule, ShellSettings } from "../../../../main/crew-features/shell/index.js";
import { Button, IconButton, Menu, SettingsRow, SettingsSection as SettingsGroup, useMenu } from "../../../ui/index.js";
import { BotAvatar, ChannelAvatar } from "../../Avatar.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { problemOf, shell, useShellStatus } from "./api.js";
import { SettingsLoading } from "../../../components/SettingsLoading.js";
import { Select, SwitchRow } from "./controls.js";

export function NotificationSettings({ view }: { view: CrewView }) {
  const t = useT();
  const { status, failed, reload } = useShellStatus();
  const [problem, setProblem] = useState("");
  const [tested, setTested] = useState<"" | "sent" | "none">("");
  const add = useMenu();
  if (!status) return <SettingsLoading failed={failed} retry={reload} />;
  const notifications = status.settings.notifications;
  const change = (value: Partial<ShellSettings["notifications"]>) => void shell.change({ notifications: { ...notifications, ...value } }).catch((error) => setProblem(problemOf(error)));
  const rules: Array<{ value: NotifyRule; label: string }> = [{ value: "all", label: t("notify.all") }, { value: "needs-you", label: t("notify.needsYou") }, { value: "off", label: t("notify.off") }];
  const setRule = (chat: CrewChat, rule: NotifyRule) => void shell.setNotify(chat, rule).catch((error) => setProblem(problemOf(error)));
  // Every bot and channel notifies of everything; only the ones that differ are listed, as exceptions.
  const chats = [
    ...view.roster.bots.map((bot) => ({ chat: { kind: "bot" as const, id: bot.id }, name: bot.name, avatar: <BotAvatar bot={bot} size={24} />, rule: status.bots[bot.id]?.notify ?? "all" })),
    ...view.roster.channels.map((channel) => ({ chat: { kind: "channel" as const, id: channel.id }, name: channel.name, avatar: <ChannelAvatar size={24} />, rule: status.channels[channel.id]?.notify ?? "all" })),
  ];
  const exceptions = chats.filter((entry) => entry.rule !== "all");
  const rest = chats.filter((entry) => entry.rule === "all");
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
    {chats.length > 0 && <SettingsGroup title={t("notifications.perChat")}>
      <SettingsRow title={t("shellui.notify.everyone")}>
        <span className="settings-value">{t("notify.all")}</span>
        {rest.length > 0 && <Button disabled={!notifications.enabled} aria-haspopup="menu" aria-expanded={!!add.anchor} icon={<Plus size={14} aria-hidden />}
          onClick={(event) => add.toggle(event.currentTarget)}>{t("shellui.notify.addException")}</Button>}
      </SettingsRow>
      {exceptions.map((entry) => <ChatRuleRow key={`${entry.chat.kind}-${entry.chat.id}`} avatar={entry.avatar} name={entry.name}
        label={t("notifications.ruleFor", { name: entry.name })} value={entry.rule} options={rules} disabled={!notifications.enabled}
        onChange={(rule) => setRule(entry.chat, rule)} remove={t("shellui.notify.removeException", { name: entry.name })} onRemove={() => setRule(entry.chat, "all")} />)}
      {add.anchor && <Menu label={t("shellui.notify.addException")} anchor={add.anchor} align="end" close={add.close}
        entries={rest.map((entry) => ({ id: `${entry.chat.kind}-${entry.chat.id}`, label: entry.name, icon: entry.avatar, run: () => setRule(entry.chat, "needs-you") }))} />}
    </SettingsGroup>}
  </>;
}

/** One exception: its avatar and name as the row title, the rule and a remove button on the end side. */
function ChatRuleRow({ avatar, name, label, value, options, disabled, onChange, remove, onRemove }: {
  avatar: ReactNode; name: string; label: string; value: NotifyRule; options: Array<{ value: NotifyRule; label: string }>; disabled: boolean;
  onChange: (rule: NotifyRule) => void; remove: string; onRemove: () => void;
}) {
  const id = useId();
  return <div className="crew-shell-chat-row">
    <SettingsRow title={<>{avatar}<span className="crew-shell-chat-name">{name}</span></>} controlId={id}>
      <Select id={id} label={label} value={value} options={options} disabled={disabled} onChange={onChange} />
      <IconButton label={remove} icon={<X size={14} />} disabled={disabled} onClick={onRemove} />
    </SettingsRow>
  </div>;
}
