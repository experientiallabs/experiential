import { skillTitle } from "../../../components/SkillsPanel.js";
import { readAdvanced } from "../../../components/SettingsDialog.js";
import type { SkillItem } from "./api.js";

/** One name per skill (N7): the display name everywhere; its command id only in Advanced mode, as a muted suffix. */
export const titleOf = (item: Pick<SkillItem, "name" | "origin">) => skillTitle(item.name, item.origin === "builtin");

export function SkillName({ item }: { item: Pick<SkillItem, "name" | "origin"> }) {
  const title = titleOf(item);
  return <><strong>{title}</strong>{readAdvanced() && title !== item.name && <span className="skill-id">{item.name}</span>}</>;
}
