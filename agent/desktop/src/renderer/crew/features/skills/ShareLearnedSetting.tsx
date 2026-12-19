import type { ShareLearned } from "../../../../main/crew-features/skills-departments.js";
import { Segmented, SettingsRow } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";

const MODES: { id: ShareLearned; key: "depts.share.off" | "depts.share.ask" | "depts.share.auto" }[] = [
  { id: "off", key: "depts.share.off" }, { id: "ask", key: "depts.share.ask" }, { id: "auto", key: "depts.share.auto" },
];

/**
 * "Share learned skills with the department": Off keeps a bot's learned skill to that bot, Ask offers
 * to share it when it is enabled, Automatic moves it to the library for the bot's whole department.
 */
export function ShareLearnedSetting({ value, disabled, save }: { value: ShareLearned; disabled: boolean; save: (value: ShareLearned) => void }) {
  const t = useT();
  return <SettingsRow title={t("depts.share.title")} description={t("depts.share.detail")}>
    <Segmented label={t("depts.share.title")} value={value} onChange={save} options={MODES.map((mode) => ({ value: mode.id, label: t(mode.key), disabled }))} />
  </SettingsRow>;
}
