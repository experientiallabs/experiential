import { skillTitle } from "../../../components/SkillsPanel.js";
import { readAdvanced } from "../../../components/SettingsDialog.js";
import type { SkillItem } from "./api.js";

/** One name per skill (N7): the display name everywhere; its command id only in Advanced mode, as a muted suffix. */
export const titleOf = (item: Pick<SkillItem, "name" | "origin">) => skillTitle(item.name, item.origin === "builtin");

/** `withId: false` in narrow lists (a bot's Skills section), where the id would crowd out the name. */
export function SkillName({ item, withId = true }: { item: Pick<SkillItem, "name" | "origin">; withId?: boolean }) {
  const title = titleOf(item);
  return <><strong>{title}</strong>{withId && readAdvanced() && title !== item.name && <span className="skill-id">{item.name}</span>}</>;
}
