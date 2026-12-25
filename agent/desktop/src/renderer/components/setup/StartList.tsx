import { useEffect, useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { CREW_ONLY_GROUPS, type DetectedSource, type ItemGroup, type ToolId } from "../../../main/setup/types.js";
import { useT } from "../../crew/locales/use-locale.js";
import { useCloudCanCreate } from "../../crew/cloud/store.js";

/** The coding tools by their own names (product names, not translated), in the order the list offers them. */
export const TOOL_NAMES: Record<ToolId, string> = {
  claudeCode: "Claude Code", codex: "Codex", cursor: "Cursor", opencode: "OpenCode", gemini: "Gemini CLI", claudeDesktop: "Claude Desktop",
};
const TOOL_ORDER: readonly ToolId[] = ["claudeCode", "codex", "cursor", "opencode", "gemini", "claudeDesktop"];
const COUNT_GROUPS: readonly (keyof DetectedSource["counts"] & ItemGroup)[] = ["bots", "skills", "connectors", "instructions", "memory", "automations"];

/** "Bots 3, Skills 6": the counts a source holds, in the window's language. */
export function countsLine(counts: DetectedSource["counts"], t: (key: string) => string, crew: boolean): string {
  return COUNT_GROUPS.filter((group) => counts[group] > 0 && (crew || !CREW_ONLY_GROUPS.has(group))).map((group) => `${t(`setup.group.${group}`)} ${counts[group]}`).join(", ");
}

export type StartChoice =
  | { kind: "fresh" } | { kind: "detected"; id: string } | { kind: "askBot"; name: string }
  | { kind: "ai" } | { kind: "file" } | { kind: "folder" } | { kind: "cloud" };

/** "How do you want to start?": one line per way in; tools and bots show only when found on this computer. */
export function StartList({ detected, fresh, crew, choose, only }: {
  detected: DetectedSource[] | null; fresh: boolean; crew: boolean; choose(choice: StartChoice): void;
  /** "found": only the tools and bot apps found on this computer (after an import, the ones still to bring). */
  only?: "found";
}) {
  const t = useT();
  const [more, setMore] = useState(false);
  // "Make a cloud agent" shows only with early access to cloud sessions.
  const cloud = useCloudCanCreate();
  const [openApp, setOpenApp] = useState<string | null>(null);
  const tools = (detected ?? []).filter((entry) => entry.source.kind === "tool");
  const botApps = (detected ?? []).filter((entry) => entry.source.kind === "botApp");
  const found = new Set(tools.map((entry) => entry.source.kind === "tool" ? entry.source.tool : null));
  const missing = TOOL_ORDER.filter((tool) => !found.has(tool));
  useEffect(() => { if (botApps.length === 1 && botApps[0]!.askEachBot) setOpenApp(botApps[0]!.id); }, [botApps.length]);
  const row = (key: string, label: string, meta: string, run: () => void, extra: { expanded?: boolean; disabled?: boolean } = {}) =>
    <button key={key} type="button" className="setup-row" data-choice={key} disabled={extra.disabled} aria-expanded={extra.expanded} onClick={run}>
      <span className="setup-row-label">{label}</span>
      {meta && <span className="setup-row-meta">{meta}</span>}
      {extra.expanded !== undefined ? <ChevronDown size={14} className="setup-row-chevron" aria-hidden="true" />
        : !extra.disabled && <ChevronRight size={14} className="setup-row-chevron" aria-hidden="true" />}
    </button>;
  if (only === "found" && !tools.length && !botApps.length) return null;
  return <div className="setup-list" role="list" data-list={only}>
    {fresh && row("fresh", t("setup.start.fresh"), "", () => choose({ kind: "fresh" }))}
    {detected === null && <p className="setup-line px-2 py-2" role="status">{t("setup.start.looking")}</p>}
    {tools.map((entry) => entry.source.kind === "tool" && row(entry.id, t("setup.start.fromTool", { tool: TOOL_NAMES[entry.source.tool] }),
      countsLine(entry.counts, t, crew), () => choose({ kind: "detected", id: entry.id })))}
    {botApps.map((entry) => entry.askEachBot
      ? <div key={entry.id}>
        {row(entry.id, t("setup.start.bots"), entry.botNames.join(", "), () => setOpenApp(openApp === entry.id ? null : entry.id), { expanded: openApp === entry.id })}
        {openApp === entry.id && <div className="setup-sub">{entry.botNames.map((name) => row(`${entry.id}:${name}`, name, "", () => choose({ kind: "askBot", name })))}</div>}
      </div>
      : row(entry.id, t("setup.start.bots"), entry.botNames.join(", "), () => choose({ kind: "detected", id: entry.id })))}
    {only !== "found" && <>
      {row("ai", t("setup.start.askAi"), "ChatGPT, Claude", () => choose({ kind: "ai" }))}
      {row("file", t("setup.start.file"), "", () => choose({ kind: "file" }))}
      {/* The meta says why to pick it over Start fresh: it keeps working while this computer sleeps. */}
      {cloud && row("cloud", t("cloud.start.row"), t("onboard.start.cloudMeta"), () => choose({ kind: "cloud" }))}
      {row("more", t("setup.start.more"), "", () => setMore(!more), { expanded: more })}
    </>}
    {more && <div className="setup-sub">
      {row("folder", t("setup.start.folder"), "", () => choose({ kind: "folder" }))}
      {missing.map((tool) => row(`missing-${tool}`, TOOL_NAMES[tool], t("setup.start.notFound"), () => {}, { disabled: true }))}
    </div>}
  </div>;
}
