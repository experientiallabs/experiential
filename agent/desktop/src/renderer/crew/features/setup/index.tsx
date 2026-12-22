import { useEffect } from "react";
import { closeSetup, exportSetup, ImportExportSettings, openSetup, useSetupRequest } from "../../../components/setup/ImportExportSettings.js";
import { SetupFlow } from "../../../components/setup/SetupFlow.js";
import { t } from "../../locales/use-locale.js";
import { chatMenuItems } from "../../slots/chat-menu.js";
import { overlays } from "../../slots/overlays.js";
import { paletteCommands } from "../../slots/palette.js";
import { settingsSections } from "../../slots/settings.js";
import type { CrewView } from "../../slots/types.js";
import { showToast } from "../../workflows/store.js";
import { kindsOf, unlockDiscovered } from "./discovery-seam.js";

/**
 * Bringing a setup into Crew and exporting it: Settings > Import and export, ⌘K Import setup and
 * Export everything, a bot's menu Export bot, and File > Import. The first run's own screen is the
 * onboarding (shell/onboarding.tsx), which shows the same SetupFlow as its first step.
 */
/** Where an export landed goes to the app's toast; a problem to the error strip. */
function tell(view: CrewView, done: { ok: boolean; line: string } | null): void {
  if (!done) return;
  if (done.ok) showToast(done.line); else view.report(done.line);
}

function SetupOverlay({ view }: { view: CrewView }) {
  const request = useSetupRequest();
  useEffect(() => window.desktop.onEvent((event) => {
    if (event.type !== "open-setup") return;
    if (event.action === "import") openSetup(false);
    else void exportSetup({ memory: true }, t).then((done) => tell(view, done));
  }), [view]);
  if (!request) return null;
  return <SetupFlow crew fresh={false} onClose={closeSetup} openBot={(id) => view.select({ kind: "bot", id })}
    onImported={async (result) => { await unlockDiscovered(kindsOf(result)); await view.refresh(); }} />;
}

overlays.register({ id: "setup", order: 30, render: (view) => <SetupOverlay view={view} /> });
settingsSections.register({ id: "setup", order: 62, get label() { return t("setup.section"); }, render: () => <ImportExportSettings memory restart={false} />,
  rows: () => [t("setup.settings.import"), t("setup.settings.export"), t("setup.settings.memory")] });
paletteCommands.register({ id: "setup-import", order: 80, label: () => t("setup.palette.import"), run: () => openSetup(false) });
paletteCommands.register({ id: "setup-export", order: 81, label: () => t("setup.palette.export"),
  run: (view) => void exportSetup({ memory: true }, t).then((done) => tell(view, done)) });
chatMenuItems.register({ id: "setup-export-bot", order: 53, group: "share", get label() { return t("setup.exportBot"); }, appliesTo: ["bot"],
  run: async (record, view) => tell(view, await exportSetup({ memory: true, botId: record.id }, t)) });
