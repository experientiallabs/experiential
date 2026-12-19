import { SettingsGroup } from "../../components/SettingsSections.js";
import { ShellConfinementSetting } from "../../components/ShellConfinementSetting.js";
import { t, useT } from "../locales/use-locale.js";
import { settingsSections } from "../slots/settings.js";

/** Settings > Commands: the opt-in confinement of shell commands to the chat's folder (main/shell-confinement.ts). The section heading names it, so the group has no title of its own (round 6 P-R5). */
function CommandsSettings() {
  const t = useT();
  return <SettingsGroup>
    <ShellConfinementSetting text={{ title: t("security.confine.title"), description: t("security.confine.description"), unavailable: t("security.confine.unavailable"), failed: t("security.confine.failed") }} />
  </SettingsGroup>;
}

settingsSections.register({ id: "commands", order: 42, get label() { return t("security.confine.group"); }, rows: () => [t("security.confine.title")], render: () => <CommandsSettings /> });
