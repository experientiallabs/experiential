import { useEffect } from "react";
import { useT } from "../../crew/locales/use-locale.js";
import { closeSetup, exportSetup, openSetup, useSetupRequest } from "./ImportExportSettings.js";
import { SetupFlow } from "./SetupFlow.js";

/**
 * The classic app's setup screen: shown once on the first run after sign-in (Start fresh goes to the
 * home screen), and again from Settings > Import and export or File > Import. File > Export everything
 * asks where to save at once.
 */
export function ClassicSetupHost({ signedIn }: { signedIn: boolean }) {
  const t = useT();
  const request = useSetupRequest();
  useEffect(() => {
    if (!signedIn) return;
    let live = true;
    void window.desktop.setup.status().then((status) => { if (live && status.firstRun) openSetup(true); }, () => {});
    return () => { live = false; };
  }, [signedIn]);
  useEffect(() => window.desktop.onEvent((event) => {
    if (event.type !== "open-setup") return;
    if (event.action === "import") openSetup(false);
    else void exportSetup({ memory: true }, t);
  }), [t]);
  if (!request) return null;
  const close = () => { if (request.fresh) void window.desktop.setup.finishFirstRun().catch(() => {}); closeSetup(); };
  return <SetupFlow fresh={request.fresh} onFresh={close} onClose={close} />;
}
