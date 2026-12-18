import { useState } from "react";
import type { ChatApi } from "../../../../crew-chat-types.js";
import type { CrewChat, DesktopModel, Turn } from "../../../../shared.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { crewFeature } from "../../view.js";
import { promptOf } from "../message-model.js";
import { rescueLine } from "./rescue.js";

const chatApi = crewFeature<ChatApi>("chat");

/**
 * Shown when a running turn has had no first token for a while: says so, and offers another
 * model (which stops the run and sends the same message again) or to keep waiting.
 */
export function FirstReplyRescue({ turn, chat, botName, models, keepWaiting, report }: {
  turn: Turn; chat: CrewChat; botName: string; models: DesktopModel[]; keepWaiting(): void; report?(problem: string): void;
}) {
  const modelName = useModelName();
  const [picking, setPicking] = useState(false);
  const [switching, setSwitching] = useState(false);
  const prompt = promptOf(turn);
  const others = models.filter((model) => model.id !== prompt.model);
  async function choose(model: string) {
    setSwitching(true);
    try { await chatApi.send(chat, prompt.text, { mode: "restart", model }); } catch (error) {
      report?.((error as Error).message);
      setSwitching(false);
    }
  }
  return <div className="crew-rescue" role="status">
    <p className="crew-rescue-line">{rescueLine(botName, prompt.model ? modelName(prompt.model) : "the model")}</p>
    <div className="crew-end-actions">
      <button type="button" className="crew-end-button" aria-expanded={picking} disabled={switching} onClick={() => setPicking(!picking)}>Switch model</button>
      <button type="button" className="crew-end-button" disabled={switching} onClick={keepWaiting}>Keep waiting</button>
    </div>
    {picking && (others.length === 0
      ? <p className="crew-end-note">No other models are available.</p>
      : <ul className="crew-end-models" aria-label="Models">
        {others.map((model) => <li key={model.id}><button type="button" disabled={switching} onClick={() => void choose(model.id)}>{modelName(model.id)}</button></li>)}
      </ul>)}
  </div>;
}
