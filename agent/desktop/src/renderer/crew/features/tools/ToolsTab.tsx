import { useCallback, useEffect, useState } from "react";
import type { ToolsApi, ToolsOverview } from "../../../../main/crew-features/tools.js";
import {
  DEFAULT_MAX_TOOL_CALLS, MAX_MAX_TOOL_CALLS, MIN_MAX_TOOL_CALLS, PROVIDER_TOOL_LIMIT, TOOL_GROUPS, TOOLS_FEATURE_ID, tokensOf,
  type ToolGroup, type ToolGroupId, type ToolSettings,
} from "../../../../crew-tools.js";
import type { CrewBot } from "../../../../shared.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { AppsAccess } from "./AppsAccess.js";
import { ToolSelection } from "./ToolSelection.js";

const api = crewFeature<ToolsApi>(TOOLS_FEATURE_ID);
const messageOf = (error: unknown) => (error instanceof Error ? error.message : String(error)).replace(/^Error invoking remote method '[^']+': (Error: )?/, "");
const number = new Intl.NumberFormat();

/** Characters of definitions a group's tools cost, from the last sizes the bots were offered. */
function groupChars(group: ToolGroup, sizes: Record<string, number>): number {
  return Object.entries(sizes).reduce((sum, [name, chars]) => sum + (group.tools.some((entry) => entry.endsWith("*") ? name.startsWith(entry.slice(0, -1)) : entry === name) ? chars : 0), 0);
}

function Budget({ overview }: { overview: ToolsOverview }) {
  const budget = overview.budget;
  if (!budget) return <p className="tools-status">After its next message, this shows how many tools it was offered.</p>;
  const chars = budget.tools.reduce((sum, tool) => sum + tool.chars, 0);
  return <p className="tools-status" data-testid="tool-budget">
    Its last message listed {budget.tools.length} of the {PROVIDER_TOOL_LIMIT} tools its model takes at once, about {number.format(tokensOf(chars))} tokens.
  </p>;
}

function Limit({ settings, disabled, save }: { settings: ToolSettings; disabled: boolean; save: (next: ToolSettings) => Promise<boolean> }) {
  const current = settings.maxToolCalls ?? DEFAULT_MAX_TOOL_CALLS;
  const [value, setValue] = useState(String(current));
  const [problem, setProblem] = useState("");
  useEffect(() => setValue(String(current)), [current]);
  function commit() {
    const next = Number(value);
    if (!Number.isInteger(next) || next < MIN_MAX_TOOL_CALLS || next > MAX_MAX_TOOL_CALLS) {
      setProblem(`Choose a whole number from ${MIN_MAX_TOOL_CALLS} to ${MAX_MAX_TOOL_CALLS}.`);
      return;
    }
    setProblem("");
    if (next !== current) void save({ ...settings, maxToolCalls: next === DEFAULT_MAX_TOOL_CALLS ? undefined : next });
  }
  return <div>
    <label className="tools-row">
      <span className="tools-row-copy"><strong>Tool calls per message</strong><span>The message stops when it needs more.</span></span>
      <input className="tools-field tools-number" type="number" inputMode="numeric" min={MIN_MAX_TOOL_CALLS} max={MAX_MAX_TOOL_CALLS} aria-label="Tool calls per message" disabled={disabled}
        value={value} onChange={(event) => setValue(event.target.value)} onBlur={commit} onKeyDown={(event) => { if (event.key === "Enter") commit(); }} />
    </label>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </div>;
}

/** The Tools tab of a bot's profile. Every change saves at once and applies from the bot's next message. */
export function ToolsTab({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const [overview, setOverview] = useState<ToolsOverview | null>(null);
  const [browserAccess, setBrowserAccess] = useState<boolean | null>(null);
  const [saving, setSaving] = useState(false);
  const report = view.report;
  const load = useCallback(() => void api.overview(bot.id).then(setOverview, (error) => report(messageOf(error))), [bot.id, report]);
  const stamp = JSON.stringify(bot.extensions[TOOLS_FEATURE_ID] ?? null);
  useEffect(load, [load, stamp]);
  useEffect(() => { void window.desktop.browserAccess().then(setBrowserAccess, () => setBrowserAccess(null)); }, []);
  useCrewFeatureEvent(TOOLS_FEATURE_ID, "budget", (payload) => { if ((payload as { botId?: string })?.botId === bot.id) load(); });

  const save = async (next: ToolSettings | null): Promise<boolean> => {
    setSaving(true);
    // Shown at once; a failed save reloads what is really saved, so it never looks granted.
    if (next) setOverview((current) => current && { ...current, settings: next, corrupt: false });
    try {
      await api.save(bot.id, next);
      await view.refresh();
      return true;
    } catch (error) {
      report(messageOf(error));
      return false;
    } finally { setSaving(false); load(); }
  };

  if (!overview) return <p className="tools-status">Loading tools…</p>;
  const working = view.activity({ kind: "bot", id: bot.id }).working;
  if (overview.corrupt || !overview.settings) {
    return <div className="tools-tab">
      <p role="alert" className="tools-note" data-tone="danger">This bot's saved tool selection is damaged, so the bot can't start. Choose its tools again to fix it.</p>
      <div><button className="button" disabled={saving} onClick={() => void save(null)}>Turn every tool back on</button></div>
    </div>;
  }
  const settings = overview.settings;
  const off = new Set(settings.off ?? []);
  const setGroup = (id: ToolGroupId, on: boolean) => {
    const next = TOOL_GROUPS.map((group) => group.id).filter((entry) => entry === id ? !on : off.has(entry));
    void save({ ...settings, off: next.length ? next : undefined });
  };
  const hint = (group: ToolGroup) => {
    if (group.id === "browser" && browserAccess === false) return "Turn on Browser access in Settings first";
    const tokens = tokensOf(groupChars(group, overview.sizes));
    return tokens > 0 ? `${group.hint}, about ${number.format(tokens)} tokens a message` : group.hint;
  };

  return <div className="tools-tab">
    {working && <p role="status" className="tools-note">{bot.name} is working. Changes apply from its next message; removed tools may stop sooner.</p>}
    <section aria-label="Tool groups" className="flex flex-col">
      <h3>Tools</h3>
      <p className="tools-lede">Turn off what {bot.name} does not need, so every message to its model is smaller.</p>
      <div className="tools-list mt-1">
        {TOOL_GROUPS.map((group) => <label className="tools-row" key={group.id}>
          <span className="tools-row-copy"><strong>{group.label}</strong><span>{hint(group)}</span></span>
          <input type="checkbox" role="switch" className="browser-access-switch flex-none" aria-label={group.label} checked={!off.has(group.id)} disabled={saving}
            onChange={(event) => setGroup(group.id, event.target.checked)} />
        </label>)}
        <Limit settings={settings} disabled={saving} save={save} />
      </div>
      <div className="mt-2"><Budget overview={overview} /></div>
    </section>
    {!off.has("apps") && <AppsAccess name={bot.name} settings={settings} connectors={overview.connectors} sizes={overview.sizes} disabled={saving} save={save} />}
    <ToolSelection name={bot.id} settings={settings} disabled={saving} save={save} />
  </div>;
}
