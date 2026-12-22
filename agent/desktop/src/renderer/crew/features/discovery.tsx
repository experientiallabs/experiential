// Progressive exposure in the window: Settings > General > Show all features, and "Make it an automation" under a reply.
// The host module is `main/crew-features/discovery.ts`; surfaces read `discovery/store.ts`.
import { SettingsSection as SettingsGroup } from "../../ui/index.js";
import { t, useT } from "../locales/use-locale.js";
import { settingsSections } from "../slots/settings.js";
import { messageFooters } from "../slots/messages.js";
import { AutomateAction } from "../discovery/automate.js";
import { DiscoveryLine } from "../discovery/lines.js";
import { setShowAll, useDiscovery } from "../discovery/store.js";
import { SwitchRow } from "./shell/controls.js";

function ShowAllSettings() {
  const t = useT();
  const discovery = useDiscovery();
  // An install that shows everything (managed, tests) has nothing to switch.
  if (!discovery || discovery.hintsOff) return null;
  return <SettingsGroup>
    <SwitchRow title={t("discovery.showAll")} description={t("discovery.showAllHint")} checked={discovery.showAll} onChange={(on) => void setShowAll(on).catch(() => {})} />
  </SettingsGroup>;
}

settingsSections.register({ id: "discovery", get label() { return t("discovery.showAll"); }, rows: () => [t("discovery.showAll")], render: () => <ShowAllSettings /> });
messageFooters.register({ id: "discovery-automate", order: 90, render: ({ turn, running, view }) => <AutomateAction turn={turn} running={running} view={view} /> });
messageFooters.register({ id: "discovery-line", order: 91, render: (props) => <DiscoveryLine {...props} /> });
