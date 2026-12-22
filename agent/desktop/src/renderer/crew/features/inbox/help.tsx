import { useState } from "react";
import { Button, SettingsRow, SettingsSection } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import { ShortcutList } from "../../palette/ShortcutSheet.js";
import { resetTips } from "../../discovery/store.js";
import { requestChat } from "../../chat/commands-bus.js";
import { problemOf, shell } from "../shell/api.js";
import { help } from "../help/api.js";
import { HealthRow } from "../health/HealthDialog.js";

/**
 * Settings, Help: the docs and a feedback form, that Crew sends no usage data, diagnostics to copy into a
 * report, the one-line tips again, and every keyboard shortcut of the window's one registry (the same list
 * Cmd/Ctrl+/ shows).
 */
export function HelpSettings() {
  const t = useT();
  const [problem, setProblem] = useState("");
  const run = (action: () => Promise<unknown>, done?: string) => { setProblem(""); void action().then(() => { if (done) requestChat({ type: "toast", text: done }); }, (error) => setProblem(problemOf(error))); };
  return <>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <SettingsSection>
      <SettingsRow title={t("help.menu.docs")} description={t("help.page.docsHint")}>
        <Button onClick={() => run(() => help.open("docs"))}>{t("help.page.open")}</Button>
      </SettingsRow>
      <SettingsRow title={t("help.menu.feedback")} description={t("help.page.feedbackHint")}>
        <Button onClick={() => run(() => help.open("feedback"))}>{t("help.page.open")}</Button>
      </SettingsRow>
      <SettingsRow title={t("help.page.usageData")} description={t("help.page.noUsageData")} />
      <SettingsRow title={t("diagnostics.report")} description={t("diagnostics.reportHint")}>
        <Button onClick={() => run(() => shell.copyDiagnostics(), t("diagnostics.copied"))}>{t("help.page.copyDiagnostics")}</Button>
      </SettingsRow>
      <HealthRow />
    </SettingsSection>
    <SettingsSection>
      <SettingsRow title={t("discovery.tipsTitle")} description={t("discovery.tipsHint")}>
        <Button onClick={() => void resetTips().then(() => requestChat({ type: "toast", text: t("discovery.tipsBack") }), () => {})}>{t("discovery.showTips")}</Button>
      </SettingsRow>
    </SettingsSection>
    <SettingsSection title={t("tour.shortcuts")}>
      <div className="crew-shortcuts-help"><ShortcutList /></div>
    </SettingsSection>
  </>;
}
