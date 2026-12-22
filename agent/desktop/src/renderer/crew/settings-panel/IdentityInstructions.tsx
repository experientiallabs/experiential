import { useId, useState } from "react";
import { AvatarPicker, ColorSwatches } from "./AvatarPicker.js";
import { Row, SectionError, useDraft, useSaver } from "./controls.js";
import { useT } from "../locales/use-locale.js";
import { MAX_BLURB } from "../../../shared.js";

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
  const blurb = useDraft(bot.settings.blurb ?? "", (text) => void patch("identity", { settings: { blurb: text } }));
  return <>
    {/* The one place the picture is edited: upload, generate, shapes and the initial all open from it (N6). */}
    <Row label={t("shellui.settings.row.avatar")}>
      <AvatarPicker bot={bot} value={bot.avatar} size={36} withColor={false}
        onChange={(avatar, color) => void patch("identity", color ? { avatar, color } : { avatar })} />
    </Row>
    <Row label={t("shellui.settings.row.name")} htmlFor={`${id}-name`}>
      <input id={`${id}-name`} value={name.draft} maxLength={40} onChange={(event) => name.change(event.target.value)} onBlur={name.flush}
        aria-invalid={!!nameProblem || undefined} />
      {nameProblem && <p role="alert" className="crew-settings-error">{nameProblem}</p>}
    </Row>
    <Row label={t("shellui.settings.row.role")} htmlFor={`${id}-role`}>
      <input id={`${id}-role`} data-field="role" value={role.draft} maxLength={80} placeholder={t("shellui.identity.rolePlaceholder")} onChange={(event) => role.change(event.target.value)} onBlur={role.flush} />
    </Row>
    {/* One line other bots read with its name (list_bots) and rosters show. */}
    <Row label={t("roster.overview.blurb")} hint={t("roster.overview.blurbHint")} htmlFor={`${id}-blurb`}>
      <input id={`${id}-blurb`} value={blurb.draft} maxLength={MAX_BLURB} onChange={(event) => blurb.change(event.target.value)} onBlur={blurb.flush} />
    </Row>
    <Row label={t("shellui.settings.row.color")}>
      <ColorSwatches value={bot.color} onChange={(color) => void patch("identity", { color })} />
    </Row>
    <SectionError section="identity" />
  </>;
}
