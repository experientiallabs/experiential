import type { Row } from "./finder-model.js";
import { useT } from "../../locales/use-locale.js";

/** The tags of a set of skills (from their SKILL.md frontmatter), most used first. */
export function tagsOf(rows: readonly Pick<Row, "tags">[]): string[] {
  const counts = new Map<string, number>();
  for (const row of rows) for (const tag of row.tags ?? []) counts.set(tag, (counts.get(tag) ?? 0) + 1);
  return [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).map(([tag]) => tag).slice(0, 16);
}

/** One row of tag chips over the Finder's list: a chip narrows the list to that tag, a second click shows every skill again. */
export function FinderTags({ tags, tag, choose }: { tags: readonly string[]; tag: string | null; choose: (tag: string | null) => void }) {
  const t = useT();
  if (!tags.length) return null;
  return <div className="skill-finder-tags" role="group" aria-label={t("skills2.tags")}>
    {tags.map((entry) => <button key={entry} type="button" className="skill-finder-tag" aria-pressed={tag === entry} onClick={() => choose(tag === entry ? null : entry)}>{entry}</button>)}
  </div>;
}
