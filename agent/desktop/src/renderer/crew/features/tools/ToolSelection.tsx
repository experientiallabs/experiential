import { ChevronRight } from "lucide-react";
import { useEffect, useState } from "react";
import type { ToolsConnector } from "../../../../main/crew-features/tools.js";
import { parseSelectors, type ToolSelection as Selection, type ToolSettings } from "../../../../crew-tools.js";
import { Button, Checkbox, RadioGroup } from "../../../ui/index.js";
import { t, useT } from "../../locales/use-locale.js";

/** Selector examples: protocol values, the same in every language. */
const ALLOW_EXAMPLE = "native:read\nmcp:github:*";
const EXCLUDE_EXAMPLE = "native:bash";

function statusOf(selection: Selection | undefined): string {
  if (!selection) return t("shellui.tools.allCurrent");
  if (selection.onlyAllowed && !selection.allow.length) return t("shellui.tools.noneSelected");
  return t("shellui.tools.customSaved");
}

const words = (name: string) => name.replace(/_/g, " ");

/** A selector as people read it: the app's name, never its internal id ("Tracker: create issue"). */
export function selectorLabel(selector: string, connectors: readonly ToolsConnector[]): string {
  const native = /^native:(.+)$/.exec(selector);
  if (native) return native[1] === "*" ? t("sharing.tools.allBuiltIn") : t("sharing.tools.builtIn", { name: words(native[1]!) });
  const mcp = /^mcp:([^:]+):(.+)$/.exec(selector);
  if (!mcp) return selector;
  const app = connectors.find((entry) => entry.id === mcp[1])?.name ?? t("sharing.tools.otherApp");
  return mcp[2] === "*" ? t("sharing.tools.appAll", { app }) : t("sharing.tools.appTool", { app, name: words(mcp[2]!) });
}

/**
 * Tool selection (advanced): every current tool, or a custom Allow and Exclude list. The lists read
 * by app and tool name; the selector text behind them is under "Edit as text". Saved on the button,
 * so a half-typed list never applies; a failed save changes nothing.
 */
export function ToolSelection({ settings, connectors, disabled, save }: { settings: ToolSettings; connectors: readonly ToolsConnector[]; disabled: boolean; save: (next: ToolSettings) => Promise<boolean> }) {
  const t = useT();
  const saved = settings.selection;
  const [mode, setMode] = useState<"all" | "custom">(saved ? "custom" : "all");
  const [onlyAllowed, setOnlyAllowed] = useState(saved?.onlyAllowed ?? false);
  const [allow, setAllow] = useState(saved?.allow.join("\n") ?? "");
  const [exclude, setExclude] = useState(saved?.exclude.join("\n") ?? "");
  const [problem, setProblem] = useState("");
  const [saving, setSaving] = useState(false);
  const key = JSON.stringify(saved ?? null);
  useEffect(() => {
    setMode(saved ? "custom" : "all");
    setOnlyAllowed(saved?.onlyAllowed ?? false);
    setAllow(saved?.allow.join("\n") ?? "");
    setExclude(saved?.exclude.join("\n") ?? "");
  }, [key]);

  async function submit() {
    setProblem("");
    let selection: Selection | undefined;
    if (mode === "custom") {
      const allowed = parseSelectors(allow, t("shellui.tools.allow"));
      const excluded = parseSelectors(exclude, t("shellui.tools.exclude"));
      if ("problem" in allowed) return setProblem(allowed.problem);
      if ("problem" in excluded) return setProblem(excluded.problem);
      selection = { onlyAllowed, allow: allowed.selectors, exclude: excluded.selectors };
    }
    setSaving(true);
    const next: ToolSettings = { ...settings };
    if (selection) next.selection = selection; else delete next.selection;
    try { await save(next); } finally { setSaving(false); }
  }

  const custom = mode === "custom";
  const listed = (text: string) => text.split("\n").map((line) => line.trim()).filter(Boolean).map((line) => selectorLabel(line, connectors)).join(", ");
  const allowed = listed(allow), excluded = listed(exclude);
  return <details className="tools-disclosure" open={Boolean(saved)}>
    <summary><ChevronRight size={13} />{t("shellui.tools.selection")}<span className="tools-status ms-auto font-normal">{statusOf(saved)}</span></summary>
    <div className="flex flex-col gap-3 pt-1">
      <RadioGroup<"all" | "custom"> label={t("shellui.tools.available")} value={mode} onChange={setMode} options={[
        { value: "all", label: t("shellui.tools.allCurrent"), disabled },
        { value: "custom", label: t("shellui.tools.custom"), disabled },
      ]} />
      {custom && <>
        <Checkbox checked={onlyAllowed} disabled={disabled} onChange={(event) => setOnlyAllowed(event.target.checked)} label={t("shellui.tools.onlyAllowed")}
          description={onlyAllowed ? (allow.trim() ? t("shellui.tools.onlyAllowedOn") : t("shellui.tools.emptyAllow")) : t("shellui.tools.onlyAllowedOff")} />
        <dl className="tools-summary">
          {onlyAllowed && <div><dt>{t("shellui.tools.allow")}</dt><dd>{allowed || t("sharing.tools.nothing")}</dd></div>}
          <div><dt>{t("shellui.tools.exclude")}</dt><dd>{excluded || t("sharing.tools.nothing")}</dd></div>
        </dl>
        <details className="tools-disclosure">
          <summary><ChevronRight size={13} />{t("sharing.tools.editText")}</summary>
          <div className="flex flex-col gap-3 pb-2">
            <label className="flex flex-col gap-1 text-xs font-medium">{t("shellui.tools.allow")}
              <textarea className="tools-field" dir="ltr" aria-label={t("shellui.tools.allow")} spellCheck={false} disabled={disabled || !onlyAllowed} value={allow} placeholder={ALLOW_EXAMPLE} onChange={(event) => { setAllow(event.target.value); setProblem(""); }} /></label>
            <label className="flex flex-col gap-1 text-xs font-medium">{t("shellui.tools.exclude")}
              <textarea className="tools-field" dir="ltr" aria-label={t("shellui.tools.exclude")} spellCheck={false} disabled={disabled} value={exclude} placeholder={EXCLUDE_EXAMPLE} onChange={(event) => { setExclude(event.target.value); setProblem(""); }} /></label>
            <div className="tools-examples">
              <p>{t("shellui.tools.examplesLine")}</p>
              <p><code>{"native:web_search"}</code> {t("shellui.tools.exampleNativeOne")} <code>{"native:*"}</code> {t("shellui.tools.exampleNativeAll")}</p>
              <p><code>{"mcp:github:get_commit"}</code> {t("shellui.tools.exampleAppOne")} <code>{"mcp:github:*"}</code> {t("shellui.tools.exampleAppAll")}</p>
              <p>{t("shellui.tools.examplesNote")}</p>
            </div>
          </div>
        </details>
      </>}
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      <div><Button size="sm" disabled={disabled || saving} onClick={() => void submit()}>{saving ? t("shellui.tools.saving") : t("shellui.tools.saveSelection")}</Button></div>
    </div>
  </details>;
}
