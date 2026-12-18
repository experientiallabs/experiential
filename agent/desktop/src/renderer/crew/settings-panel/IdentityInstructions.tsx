import { useEffect, useId, useRef, useState } from "react";
import { crewColors, crewReplyStyles, type CrewReplyStyle } from "../../../shared.js";
import { BotAvatar } from "../Avatar.js";
import { isMac } from "../shell.js";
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

const replyLabels: Record<CrewReplyStyle, string> = { default: "Default", brief: "Brief", detailed: "Detailed" };

/** A large editor for the instructions. Cmd/Ctrl+Enter saves, Escape cancels. */
function InstructionsDialog({ name, value, save, close }: { name: string; value: string; save(text: string): void; close(): void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [text, setText] = useState(value);
  useEffect(() => { dialog.current?.showModal(); }, []);
  return <dialog ref={dialog} className="crew-dialog crew-instructions-dialog" aria-label={`${name} instructions`} onClose={close}
    onKeyDown={(event) => {
      if (event.key === "Escape") event.stopPropagation();
      if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); save(text); dialog.current?.close(); }
    }}>
    <form method="dialog" onSubmit={(event) => { event.preventDefault(); save(text); dialog.current?.close(); }}>
      <header><h2>{name} instructions</h2></header>
      <div className="crew-fields">
        <textarea aria-label="Instructions" autoFocus value={text} maxLength={4000} onChange={(event) => setText(event.target.value)} />
      </div>
      <footer>
        <span className="mr-auto text-xs text-muted">{isMac ? "Cmd" : "Ctrl"}+Enter saves</span>
        <button type="button" className="button" onClick={() => dialog.current?.close()}>Cancel</button>
        <button type="submit" className="button crew-settings-primary">Save</button>
      </footer>
    </form>
  </dialog>;
}

export function InstructionsSection() {
  const { bot, patch } = useSaver();
  const id = useId();
  const [large, setLarge] = useState(false);
  const opener = useRef<HTMLButtonElement>(null);
  const personality = useDraft(bot.personality, (text) => void patch("instructions", { personality: text }));
  return <>
    <Row label="Personality" hint="Who the bot is and how it works. It reads this before every message." htmlFor={`${id}-personality`} stack>
      <textarea id={`${id}-personality`} value={personality.draft} maxLength={4000} rows={6}
        onChange={(event) => personality.change(event.target.value)} onBlur={personality.flush} />
      <button ref={opener} type="button" className="button crew-settings-small" onClick={() => { personality.flush(); setLarge(true); }}>Open large</button>
    </Row>
    <Row label="Reply style" htmlFor={`${id}-reply`}>
      <select id={`${id}-reply`} value={bot.settings.replyStyle}
        onChange={(event) => void patch("instructions", { settings: { replyStyle: event.target.value as CrewReplyStyle } })}>
        {crewReplyStyles.map((style) => <option key={style} value={style}>{replyLabels[style]}</option>)}
      </select>
    </Row>
    <SectionError section="instructions" />
    {large && <InstructionsDialog name={bot.name} value={personality.draft}
      save={(text) => { personality.change(text); personality.flush(); }}
      close={() => { setLarge(false); opener.current?.focus(); }} />}
  </>;
}

export const replyStyleLabel = (style: CrewReplyStyle) => replyLabels[style];
