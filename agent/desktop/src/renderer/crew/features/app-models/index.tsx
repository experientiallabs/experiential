// The app-wide helper and backup models (Settings, Bots and chat). The host module is `main/crew-features/app-models.ts`.
import { useEffect, useState } from "react";
import type { AppModels, AppModelsApi } from "../../../../main/crew-features/app-models.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { Button, Select, SettingsRow, SettingsSection } from "../../../ui/index.js";
import { t, useT } from "../../locales/use-locale.js";
import { settingsSections } from "../../slots/settings.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";

const api = crewFeature<AppModelsApi>("app-models");
const BUILT_IN = "built-in", NONE = "none";
const problemOf = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

function ModelsSettings({ view }: { view: CrewView }) {
  const t = useT();
  const modelName = useModelName();
  const [models, setModels] = useState<AppModels | null>(null);
  const [problem, setProblem] = useState("");
  const [test, setTest] = useState<{ state: "testing" | "works" | "failed"; text?: string } | null>(null);
  useEffect(() => { void api.get().then(setModels, (error) => setProblem(problemOf(error))); }, []);
  const save = (change: Partial<AppModels>) => { setProblem(""); setTest(null); void api.set(change).then(setModels, (error) => setProblem(problemOf(error))); };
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
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
  </SettingsSection>;
}

settingsSections.register({ id: "app-models", order: 11, get label() { return t("models.section"); }, rows: () => [t("models.helper"), t("models.backup")],
  render: (view) => <ModelsSettings view={view} /> });
