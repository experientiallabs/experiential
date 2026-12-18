import { useId, useState } from "react";
import { crewColors } from "../../../shared.js";
import { BotAvatar } from "../Avatar.js";
import { AvatarPicker } from "./AvatarPicker.js";
import { Row, SectionError, useDraft, useSaver } from "./controls.js";
import { useT } from "../locales/use-locale.js";

export function IdentitySection() {
  const t = useT();
  const { bot, patch } = useSaver();
  const id = useId();
  const [nameProblem, setNameProblem] = useState("");
  const name = useDraft(bot.name, (text) => {
    if (!text.trim()) { setNameProblem(t("shellui.identity.nameRequired")); return; }
    setNameProblem("");
    void patch("identity", { name: text.trim() });
  });
  const role = useDraft(bot.role, (text) => void patch("identity", { role: text.trim() }));
  return <>
    <Row label={t("shellui.settings.row.avatar")}>
      <AvatarPicker bot={bot} value={bot.avatar} size={40}
        onChange={(avatar, color) => void patch("identity", color ? { avatar, color } : { avatar })} />
    </Row>
    <Row label={t("shellui.settings.row.name")} htmlFor={`${id}-name`}>
      <input id={`${id}-name`} value={name.draft} maxLength={40} onChange={(event) => name.change(event.target.value)} onBlur={name.flush}
        aria-invalid={!!nameProblem || undefined} />
      {nameProblem && <p role="alert" className="crew-settings-error">{nameProblem}</p>}
    </Row>
    <Row label={t("shellui.settings.row.role")} htmlFor={`${id}-role`}>
      <input id={`${id}-role`} value={role.draft} maxLength={80} placeholder={t("shellui.identity.rolePlaceholder")} onChange={(event) => role.change(event.target.value)} onBlur={role.flush} />
    </Row>
    <Row label={t("shellui.settings.row.color")}>
      <div role="radiogroup" aria-label={t("shellui.settings.row.color")} className="crew-colors">
        {crewColors.map((color) => <label key={color} aria-label={t(`shellui.look.color.${color}`)}>
          <input type="radio" name={`${id}-color`} value={color} checked={bot.color === color} onChange={() => void patch("identity", { color })} />
          <BotAvatar bot={{ name: bot.name, color }} size={22} />
        </label>)}
      </div>
    </Row>
    <SectionError section="identity" />
  </>;
}
