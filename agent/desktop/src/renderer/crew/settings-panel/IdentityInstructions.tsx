import { useId, useState } from "react";
import { crewColors } from "../../../shared.js";
import { BotAvatar } from "../Avatar.js";
import { AvatarPicker } from "./AvatarPicker.js";
import { Row, SectionError, useDraft, useSaver } from "./controls.js";

export function IdentitySection() {
  const { bot, patch } = useSaver();
  const id = useId();
  const [nameProblem, setNameProblem] = useState("");
  const name = useDraft(bot.name, (text) => {
    if (!text.trim()) { setNameProblem("Give the bot a name."); return; }
    setNameProblem("");
    void patch("identity", { name: text.trim() });
  });
  const role = useDraft(bot.role, (text) => void patch("identity", { role: text.trim() }));
  return <>
    <Row label="Avatar">
      <AvatarPicker bot={bot} value={bot.avatar} size={40}
        onChange={(avatar, color) => void patch("identity", color ? { avatar, color } : { avatar })} />
    </Row>
    <Row label="Name" htmlFor={`${id}-name`}>
      <input id={`${id}-name`} value={name.draft} maxLength={40} onChange={(event) => name.change(event.target.value)} onBlur={name.flush}
        aria-invalid={!!nameProblem || undefined} />
      {nameProblem && <p role="alert" className="crew-settings-error">{nameProblem}</p>}
    </Row>
    <Row label="Role" htmlFor={`${id}-role`}>
      <input id={`${id}-role`} value={role.draft} maxLength={80} placeholder="Researcher, writer..." onChange={(event) => role.change(event.target.value)} onBlur={role.flush} />
    </Row>
    <Row label="Color">
      <div role="radiogroup" aria-label="Color" className="crew-colors">
        {crewColors.map((color) => <label key={color} aria-label={color}>
          <input type="radio" name={`${id}-color`} value={color} checked={bot.color === color} onChange={() => void patch("identity", { color })} />
          <BotAvatar bot={{ name: bot.name, color }} size={22} />
        </label>)}
      </div>
    </Row>
    <SectionError section="identity" />
  </>;
}
