import { useEffect, useState } from "react";
import type { RoutingSettings } from "../../../../crew-rooms.js";
import { SettingsGroup, SettingsRow } from "../../../components/SettingsSections.js";
import { useModelName } from "../../../components/ModelPicker.js";
import type { CrewView } from "../../slots/types.js";
import { roomsApi } from "./store.js";

/** Settings → Channels: whether "Pick automatically" channels route with a small model, and which. */
export function RoutingSection({ view }: { view: CrewView }) {
  const modelName = useModelName();
  const [routing, setRouting] = useState<RoutingSettings | null>(null);
  useEffect(() => { void roomsApi.routing().then(setRouting, () => setRouting(null)); }, []);
  const save = (change: Partial<RoutingSettings>) => void roomsApi.setRouting(change).then(setRouting, (error: Error) => view.report(error.message));
  if (!routing) return <SettingsGroup title="Channels"><SettingsRow title="Pick who answers automatically" description="Unavailable right now." /></SettingsGroup>;
  const models = view.state.models.some((model) => model.id === routing.model) ? view.state.models : [{ id: routing.model }, ...view.state.models];
  return <SettingsGroup title="Channels">
    <SettingsRow title="Pick who answers automatically" description="In channels set to Pick automatically, a small model reads each message and picks the best-fit bot. Off: the lead answers.">
      <input type="checkbox" role="switch" className="browser-access-switch" aria-label="Pick who answers automatically" checked={routing.enabled} onChange={(event) => save({ enabled: event.target.checked })} />
    </SettingsRow>
    <SettingsRow title="Routing model" description="Called once per message, with a short time limit.">
      <select className="crew-room-select" aria-label="Routing model" value={routing.model} disabled={!routing.enabled} onChange={(event) => save({ model: event.target.value })}>
        {models.map((model) => <option key={model.id} value={model.id}>{modelName(model.id)}</option>)}
      </select>
    </SettingsRow>
  </SettingsGroup>;
}
