import type { ShareLearned } from "../../../../main/crew-features/skills-departments.js";
import { useT } from "../../locales/use-locale.js";

const MODES: { id: ShareLearned; key: "depts.share.off" | "depts.share.ask" | "depts.share.auto" }[] = [
  { id: "off", key: "depts.share.off" }, { id: "ask", key: "depts.share.ask" }, { id: "auto", key: "depts.share.auto" },
];

/**
 * "Share learned skills with the department": Off keeps a bot's learned skill to that bot, Ask offers
 * to share it when it is enabled, Automatic moves it to the library for the bot's whole department.
 */
export function ShareLearnedSetting({ value, disabled, save }: { value: ShareLearned; disabled: boolean; save: (value: ShareLearned) => void }) {
  const t = useT();
  return <div className="skills-setting">
    <span><strong>{t("depts.share.title")}</strong><span>{t("depts.share.detail")}</span></span>
    <span className="skill-finder-segment" role="radiogroup" aria-label={t("depts.share.title")}>
      {MODES.map((mode) => <button key={mode.id} type="button" role="radio" aria-checked={value === mode.id} aria-pressed={value === mode.id} disabled={disabled}
        onClick={() => save(mode.id)}>{t(mode.key)}</button>)}
    </span>
  </div>;
}
