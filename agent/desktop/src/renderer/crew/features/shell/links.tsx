import type { LocalAppsApi } from "../../../../main/crew-features/localapps.js";
import type { ImportSource, ShareApi } from "../../../../main/crew-features/share.js";
import { t } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { openShare } from "../share/store.js";
import { problemOf, SHELL } from "./api.js";

const share = crewFeature<ShareApi>("share");
const localApps = crewFeature<LocalAppsApi>("localapps");

/** Closes a settings sheet, which would hide the review or the notice the link opens. */
const closeSettings = () => document.querySelector<HTMLDialogElement>("dialog.settings-sheet[open]")?.close();

/** Where an install link's Crew file comes from; null for a payload the host did not send. */
export function installSource(payload: unknown): ImportSource | null {
  const value = payload as { url?: unknown; template?: unknown } | null;
  if (typeof value?.url === "string") return { type: "url", url: value.url };
  if (typeof value?.template === "string") return { type: "template", id: value.template };
  return null;
}

/**
 * Install and app links (`exp-crew://install?...`, `exp-crew://app/<id>`): an install link opens the
 * import review of the Crew file it names, where nothing is added until the person confirms; an
 * app link opens a saved app in its own window. Drawn as an empty overlay.
 */
export function ShellLinks({ view }: { view: CrewView }) {
  const { report } = view;
  useCrewFeatureEvent(SHELL, "install", (payload) => {
    const source = installSource(payload);
    if (!source) return;
    closeSettings();
    void share.open(source).then((found) => {
      if (found.length === 1) openShare({ kind: "review", token: found[0]!.token, from: "import" });
      else if (found.length > 1) openShare({ kind: "import", found });
    }, (error) => report(t("link.installFailed", { problem: problemOf(error) })));
  });
  useCrewFeatureEvent(SHELL, "app", (payload) => {
    if (typeof payload !== "string") return;
    void localApps.open(payload).catch(() => report(t("link.appGone")));
  });
  return null;
}
