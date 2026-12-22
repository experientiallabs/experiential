import type { SkillItem } from "./api.js";
import { useT } from "../../locales/use-locale.js";

/** A skill's facts in the inspector: when it was imported and what its SKILL.md says of itself (version, license, compatibility, tags). */
export function SkillFacts({ item }: { item: Pick<SkillItem, "importedAt" | "version" | "license" | "compatibility" | "tags" | "personRules"> }) {
  const t = useT();
  const facts: [string, string][] = [
    ...(item.personRules ? [[t("skills2.facts.kind"), t("skills2.rulesTag")] as [string, string]] : []),
    ...(item.importedAt ? [[t("skills2.facts.imported"), new Date(item.importedAt).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" })] as [string, string]] : []),
    ...(item.version ? [[t("skills2.facts.version"), item.version] as [string, string]] : []),
    ...(item.license ? [[t("skills2.facts.license"), item.license] as [string, string]] : []),
    ...(item.compatibility ? [[t("skills2.facts.compatibility"), item.compatibility] as [string, string]] : []),
    ...(item.tags?.length ? [[t("skills2.facts.tags"), item.tags.join(", ")] as [string, string]] : []),
  ];
  if (!facts.length) return null;
  return <dl className="skill-finder-facts" aria-label={t("skills2.facts")}>
    {facts.map(([label, value]) => <div key={label} className="contents"><dt>{label}</dt><dd>{value}</dd></div>)}
  </dl>;
}
