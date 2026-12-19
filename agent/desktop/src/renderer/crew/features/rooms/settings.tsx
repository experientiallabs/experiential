import { useEffect, useState } from "react";
import type { RoutingSettings } from "../../../../crew-rooms.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { Select, SettingsRow, SettingsSection, Switch } from "../../../ui/index.js";
import type { CrewView } from "../../slots/types.js";
import { roomsApi } from "./store.js";
import { useT } from "../../locales/use-locale.js";

/** Settings → Channels: whether "Pick automatically" channels route with a small model, and which. */
export function RoutingSection({ view }: { view: CrewView }) {
  const t = useT();
  const modelName = useModelName();
  const [routing, setRouting] = useState<RoutingSettings | null>(null);
  useEffect(() => { void roomsApi.routing().then(setRouting, () => setRouting(null)); }, []);
  const save = (change: Partial<RoutingSettings>) => void roomsApi.setRouting(change).then(setRouting, (error: Error) => view.report(error.message));
  if (!routing) return <SettingsSection><SettingsRow title={t("teams.routing.auto")} description={t("teams.routing.unavailable")} /></SettingsSection>;
  const models = view.state.models.some((model) => model.id === routing.model) ? view.state.models : [{ id: routing.model }, ...view.state.models];
  return <SettingsSection>
    <SettingsRow title={t("teams.routing.auto")} description={t("teams.routing.autoHint")} controlId="crew-routing-auto">
      <Switch id="crew-routing-auto" checked={routing.enabled} onChange={(event) => save({ enabled: event.target.checked })} />
    </SettingsRow>
    <SettingsRow title={t("teams.routing.model")} description={t("teams.routing.modelHint")}>
      <Select label={t("teams.routing.model")} value={routing.model} disabled={!routing.enabled} onChange={(model) => save({ model })}
        options={models.map((model) => ({ value: model.id, label: modelName(model.id) }))} />
    </SettingsRow>
  </SettingsSection>;
}
