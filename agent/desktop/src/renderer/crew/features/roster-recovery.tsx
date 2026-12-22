import { useEffect, useState } from "react";
import { ConfirmDialog } from "../../ui/index.js";
import { overlays } from "../slots/overlays.js";
import type { CrewView } from "../slots/types.js";
import { useT } from "../locales/use-locale.js";

/**
 * The crew list did not read at launch: it was moved aside and the app started empty. When a dated
 * copy reads, the window offers it once: Restore the copy, or Start empty.
 */
function RosterRecovery({ view }: { view: CrewView }) {
  const t = useT();
  const [copy, setCopy] = useState<{ name: string; at: number; bots: number; channels: number } | null>(null);
  const [problem, setProblem] = useState(false);
  useEffect(() => {
    void window.desktop.crew.rosterRecovery().then((recovery) => {
      if (!recovery) return;
      if (recovery.copy) setCopy(recovery.copy);
      else { setProblem(true); void window.desktop.crew.answerRosterRecovery(null); }
    }, () => {});
  }, []);
  useEffect(() => { if (problem) view.report(t("crew.rosterRecovery.noCopy")); }, [problem]);
  if (!copy) return null;
  return <ConfirmDialog request={{
    title: t("crew.rosterRecovery.title"),
    body: t("crew.rosterRecovery.body", { when: new Date(copy.at).toLocaleString(), bots: copy.bots, channels: copy.channels }),
    action: t("crew.rosterRecovery.restore"), cancel: t("crew.rosterRecovery.startEmpty"),
  }} answer={(restore) => {
    setCopy(null);
    void window.desktop.crew.answerRosterRecovery(restore ? copy.name : null).then(() => view.refresh(), (error: Error) => view.report(error.message));
  }} />;
}

overlays.register({ id: "roster-recovery", render: (view) => <RosterRecovery key="roster-recovery" view={view} /> });
