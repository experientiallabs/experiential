import { ChevronRight } from "lucide-react";
import { useEffect, useState } from "react";
import { parseSelectors, type ToolSelection as Selection, type ToolSettings } from "../../../../crew-tools.js";
import { t, useT } from "../../locales/use-locale.js";

/** Selector examples: protocol values, the same in every language. */
const ALLOW_EXAMPLE = "native:read\nmcp:github:*";
const EXCLUDE_EXAMPLE = "native:bash";

function statusOf(selection: Selection | undefined): string {
  if (!selection) return t("shellui.tools.allCurrent");
  if (selection.onlyAllowed && !selection.allow.length) return t("shellui.tools.noneSelected");
  return t("shellui.tools.customSaved");
}

/**
 * Tool selection (advanced): every current tool, or a custom Allow and Exclude list of selectors.
 * Saved on the button, so a half-typed list never applies; a failed save changes nothing.
 */
export function ToolSelection({ name, settings, disabled, save }: { name: string; settings: ToolSettings; disabled: boolean; save: (next: ToolSettings) => Promise<boolean> }) {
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
  return <details className="tools-disclosure" open={Boolean(saved)}>
    <summary><ChevronRight size={13} />{t("shellui.tools.selection")}<span className="tools-status ml-auto font-normal">{statusOf(saved)}</span></summary>
    <div className="flex flex-col gap-3 pt-1">
      <div className="tools-radio" role="radiogroup" aria-label={t("shellui.tools.available")}>
        <label><input type="radio" name={`tools-mode-${name}`} checked={!custom} disabled={disabled} onChange={() => setMode("all")} />{t("shellui.tools.allCurrent")}</label>
        <label><input type="radio" name={`tools-mode-${name}`} checked={custom} disabled={disabled} onChange={() => setMode("custom")} />{t("shellui.tools.custom")}</label>
      </div>
      {custom && <>
        <label className="tools-check"><input type="checkbox" checked={onlyAllowed} disabled={disabled} onChange={(event) => setOnlyAllowed(event.target.checked)} />
          <span>{t("shellui.tools.onlyAllowed")}<span className="block text-[11px] text-muted">{onlyAllowed ? (allow.trim() ? t("shellui.tools.onlyAllowedOn") : t("shellui.tools.emptyAllow")) : t("shellui.tools.onlyAllowedOff")}</span></span></label>
        <label className="flex flex-col gap-1 text-xs font-medium">{t("shellui.tools.allow")}
          <textarea className="tools-field" aria-label={t("shellui.tools.allow")} spellCheck={false} disabled={disabled || !onlyAllowed} value={allow} placeholder={ALLOW_EXAMPLE} onChange={(event) => { setAllow(event.target.value); setProblem(""); }} /></label>
        <label className="flex flex-col gap-1 text-xs font-medium">{t("shellui.tools.exclude")}
          <textarea className="tools-field" aria-label={t("shellui.tools.exclude")} spellCheck={false} disabled={disabled} value={exclude} placeholder={EXCLUDE_EXAMPLE} onChange={(event) => { setExclude(event.target.value); setProblem(""); }} /></label>
      </>}
      <details className="tools-disclosure">
        <summary><ChevronRight size={13} />{t("shellui.tools.examples")}</summary>
        <div className="tools-examples">
          <p>{t("shellui.tools.examplesLine")}</p>
          <p><code>{"native:web_search"}</code> {t("shellui.tools.exampleNativeOne")} <code>{"native:*"}</code> {t("shellui.tools.exampleNativeAll")}</p>
          <p><code>{"mcp:github:get_commit"}</code> {t("shellui.tools.exampleAppOne")} <code>{"mcp:github:*"}</code> {t("shellui.tools.exampleAppAll")}</p>
          <p>{t("shellui.tools.examplesNote")}</p>
        </div>
      </details>
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      <div><button className="button" disabled={disabled || saving} onClick={() => void submit()}>{saving ? t("shellui.tools.saving") : t("shellui.tools.saveSelection")}</button></div>
    </div>
  </details>;
}
