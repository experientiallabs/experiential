import { ChevronRight } from "lucide-react";
import { useEffect, useState } from "react";
import { parseSelectors, type ToolSelection as Selection, type ToolSettings } from "../../../../crew-tools.js";

function statusOf(selection: Selection | undefined): string {
  if (!selection) return "All current tools";
  if (selection.onlyAllowed && !selection.allow.length) return "No tools selected";
  return "Custom selection saved";
}

/**
 * Tool selection (advanced): every current tool, or a custom Allow and Exclude list of selectors.
 * Saved on the button, so a half-typed list never applies; a failed save changes nothing.
 */
export function ToolSelection({ name, settings, disabled, save }: { name: string; settings: ToolSettings; disabled: boolean; save: (next: ToolSettings) => Promise<boolean> }) {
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
      const allowed = parseSelectors(allow, "Allow");
      const excluded = parseSelectors(exclude, "Exclude");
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
    <summary><ChevronRight size={13} />Tool selection<span className="tools-status ml-auto font-normal">{statusOf(saved)}</span></summary>
    <div className="flex flex-col gap-3 pt-1">
      <div className="tools-radio" role="radiogroup" aria-label="Available tools">
        <label><input type="radio" name={`tools-mode-${name}`} checked={!custom} disabled={disabled} onChange={() => setMode("all")} />All current tools</label>
        <label><input type="radio" name={`tools-mode-${name}`} checked={custom} disabled={disabled} onChange={() => setMode("custom")} />Custom selection</label>
      </div>
      {custom && <>
        <label className="tools-check"><input type="checkbox" checked={onlyAllowed} disabled={disabled} onChange={(event) => setOnlyAllowed(event.target.checked)} />
          <span>Only allow listed tools<span className="block text-[11px] text-muted">{onlyAllowed ? (allow.trim() ? "Only the Allow list, minus Exclude." : "An empty Allow list selects no tools.") : "Every tool except the Exclude list."}</span></span></label>
        <label className="flex flex-col gap-1 text-xs font-medium">Allow
          <textarea className="tools-field" aria-label="Allow" spellCheck={false} disabled={disabled || !onlyAllowed} value={allow} placeholder={"native:read\nmcp:github:*"} onChange={(event) => { setAllow(event.target.value); setProblem(""); }} /></label>
        <label className="flex flex-col gap-1 text-xs font-medium">Exclude
          <textarea className="tools-field" aria-label="Exclude" spellCheck={false} disabled={disabled} value={exclude} placeholder="native:bash" onChange={(event) => { setExclude(event.target.value); setProblem(""); }} /></label>
      </>}
      <details className="tools-disclosure">
        <summary><ChevronRight size={13} />Examples</summary>
        <div className="tools-examples">
          <p>One selector per line. Exclude always wins.</p>
          <p><code>native:web_search</code> one of exp-code's tools; <code>native:*</code> all of them.</p>
          <p><code>mcp:github:get_commit</code> one tool of a connected app; <code>mcp:github:*</code> all of its tools.</p>
          <p>A name the bot does not have selects nothing. Selection never skips an approval.</p>
        </div>
      </details>
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      <div><button className="button" disabled={disabled || saving} onClick={() => void submit()}>{saving ? "Saving…" : "Save tool selection"}</button></div>
    </div>
  </details>;
}
