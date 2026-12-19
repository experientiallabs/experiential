import { useState } from "react";
import { Puzzle } from "lucide-react";
import type { PluginTarget } from "../../../../main/crew-features/plugins.js";
import { overlays } from "../../slots/overlays.js";
import { settingsSections } from "../../slots/settings.js";
import { workspaceEntries } from "../../slots/workspace.js";
import type { CrewView } from "../../slots/types.js";
import { AiAppsImport } from "./AiAppsImport.js";
import { choosePlugin, PluginsOverlay, targetName, usePlugins } from "./PluginsDialog.js";
import { openPlugins, usePluginsScreen } from "./store.js";
import { t, useT } from "../../locales/use-locale.js";
import { Button, SettingsRow, SettingsSection } from "../../../ui/index.js";

export { AiAppsImport };

workspaceEntries.register({ id: "plugins", order: 80, label: () => t("sharing.plugins.title"), description: () => t("ui.wsPlugins"), icon: <Puzzle size={16} />, open: () => openPlugins({ kind: "list" }) });

/** Settings → Plugins and imports: added plugins, adding one, and bringing things in from other AI apps. */
function PluginsSettings({ view }: { view: CrewView }) {
  const t = useT();
  const [list] = usePlugins(view);
  const [problem, setProblem] = useState("");
  const target: PluginTarget = { kind: "app" };
  return <div className="flex flex-col gap-8">
    <SettingsSection title={t("sharing.plugins.title")}>
      {list?.map((plugin) => <SettingsRow key={plugin.id} title={plugin.name}
        description={`${targetName(view, plugin.target)} · ${plugin.enabled ? t("sharing.plugins.onOf", { on: plugin.skills.filter((skill) => skill.on).length, count: plugin.skills.length }) : t("sharing.plugins.off")}`}>
        <Button onClick={() => openPlugins({ kind: "inspect", id: plugin.id })}>{t("sharing.plugins.manage")}</Button>
      </SettingsRow>)}
      <SettingsRow title={t("sharing.plugins.addTitle")} description={t("sharing.plugins.addLine")}>
        <Button onClick={() => void choosePlugin(target, setProblem)}>{t("sharing.chooseFolder")}</Button>
      </SettingsRow>
    </SettingsSection>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
    <SettingsSection title={t("sharing.plugins.bringIn")}><AiAppsImport mode="settings" /></SettingsSection>
  </div>;
}

settingsSections.register({ id: "plugins", order: 55, get label() { return t("sharing.plugins.section"); }, render: (view) => <PluginsSettings view={view} /> });

function Overlay({ view }: { view: CrewView }) {
  const screen = usePluginsScreen();
  return screen ? <PluginsOverlay view={view} screen={screen} /> : null;
}
overlays.register({ id: "plugins", render: (view) => <Overlay view={view} /> });
