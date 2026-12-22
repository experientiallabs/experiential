// The app-wide helper and backup models (Settings, Bots and chat). The host module is `main/crew-features/app-models.ts`.
import { useEffect, useState } from "react";
import type { AppModels, AppModelsApi } from "../../../../main/crew-features/app-models.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { familyName, modelFamilies, setHiddenFamilies } from "../../../components/model-families.js";
import { Button, Checkbox, Select, SettingsRow, SettingsSection } from "../../../ui/index.js";
import { t, useT } from "../../locales/use-locale.js";
import { overlays } from "../../slots/overlays.js";
import { settingsSections } from "../../slots/settings.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";

const api = crewFeature<AppModelsApi>("app-models");
const BUILT_IN = "built-in", NONE = "none";
const problemOf = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** Which model families the pickers list: a checkbox per family in the catalog, ticked while shown. */
function FamiliesRow({ families, hidden, save }: { families: string[]; hidden: string[]; save(hidden: string[]): void }) {
  const t = useT();
  if (families.length < 2) return null;
  return <SettingsRow title={t("shell2.families.title")} description={t("shell2.families.hint")}>
    <fieldset className="crew-model-families" aria-label={t("shell2.families.title")}>
      {families.map((family) => <Checkbox key={family} label={familyName(family)} checked={!hidden.includes(family)}
        onChange={(event) => save(event.target.checked ? hidden.filter((entry) => entry !== family) : [...hidden, family])} />)}
    </fieldset>
  </SettingsRow>;
}

function ModelsSettings({ view }: { view: CrewView }) {
  const t = useT();
  const modelName = useModelName();
  const [models, setModels] = useState<AppModels | null>(null);
  const [problem, setProblem] = useState("");
  const [test, setTest] = useState<{ state: "testing" | "works" | "failed"; text?: string } | null>(null);
  useEffect(() => { void api.get().then(setModels, (error) => setProblem(problemOf(error))); }, []);
  const save = (change: Partial<AppModels>) => { setProblem(""); setTest(null); void api.set(change).then((next) => { setModels(next); setHiddenFamilies(next.hiddenFamilies); }, (error) => setProblem(problemOf(error))); };
  const ids = view.state.models.map((model) => model.id);
  const options = (extra: { value: string; label: string }) => [extra, ...ids.map((id) => ({ value: id, label: modelName(id) }))];
  if (!models) return problem ? <p role="alert" className="connector-problem">{problem}</p> : null;
  const helper = models.helper ?? "experiential-small";
  const runTest = () => { setTest({ state: "testing" }); void api.test(helper).then(() => setTest({ state: "works" }), (error) => setTest({ state: "failed", text: problemOf(error) })); };
  return <SettingsSection>
    <SettingsRow title={t("models.helper")} description={test?.state === "failed" ? <span role="alert">{test.text}</span> : test?.state === "works" ? <span role="status">{t("models.works")}</span> : t("models.helperHint")}>
      <Select label={t("models.helper")} value={models.helper ?? BUILT_IN} onChange={(value) => save({ helper: value === BUILT_IN ? null : value })}
        options={options({ value: BUILT_IN, label: t("models.builtIn", { model: modelName("experiential-small") }) })} />
      <Button disabled={test?.state === "testing"} onClick={runTest}>{test?.state === "testing" ? t("models.testing") : t("models.test")}</Button>
    </SettingsRow>
    <SettingsRow title={t("models.backup")} description={t("models.backupHint")}>
      <Select label={t("models.backup")} value={models.backup ?? NONE} onChange={(value) => save({ backup: value === NONE ? null : value })}
        options={options({ value: NONE, label: t("models.none") })} />
    </SettingsRow>
    <FamiliesRow families={modelFamilies(view.state.models)} hidden={models.hiddenFamilies} save={(hiddenFamilies) => save({ hiddenFamilies })} />
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
  </SettingsSection>;
}

/** Reads the hidden families once the Crew view is up, so every picker leaves them out before Settings opens. */
function FamiliesBridge() {
  useEffect(() => { void api.get().then((models) => setHiddenFamilies(models.hiddenFamilies ?? []), () => {}); }, []);
  return null;
}
overlays.register({ id: "app-models-families", order: 4, render: () => <FamiliesBridge key="app-models-families" /> });

settingsSections.register({ id: "app-models", order: 11, get label() { return t("models.section"); }, rows: () => [t("models.helper"), t("models.backup"), t("shell2.families.title")],
  render: (view) => <ModelsSettings view={view} /> });
