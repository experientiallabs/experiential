// Crew's help renderer module: the About page's links (docs, release notes, license).
import { useState } from "react";
import { Button, SettingsRow, SettingsSection } from "../../../ui/index.js";
import { t, useT } from "../../locales/use-locale.js";
import { settingsSections } from "../../slots/settings.js";
import { problemOf } from "../shell/api.js";
import { help } from "./api.js";

/** Settings, About: where the docs, every release's notes and the license are. */
function AboutLinks() {
  const t = useT();
  const [problem, setProblem] = useState("");
  const open = (kind: "docs" | "releases" | "license") => { setProblem(""); void help.open(kind).catch((error) => setProblem(problemOf(error))); };
  return <>
    <SettingsSection title={t("help.about.links")}>
      <SettingsRow title={t("help.menu.docs")}><Button onClick={() => open("docs")}>{t("help.page.open")}</Button></SettingsRow>
      <SettingsRow title={t("help.about.releases")}><Button onClick={() => open("releases")}>{t("help.page.open")}</Button></SettingsRow>
      <SettingsRow title={t("help.about.license")} description={t("help.about.licenseHint")}><Button onClick={() => open("license")}>{t("help.page.open")}</Button></SettingsRow>
    </SettingsSection>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
  </>;
}

settingsSections.register({ id: "about-links", order: 86, get label() { return t("help.about.links"); },
  rows: () => [t("help.menu.docs"), t("help.about.releases"), t("help.about.license")], render: () => <AboutLinks /> });
