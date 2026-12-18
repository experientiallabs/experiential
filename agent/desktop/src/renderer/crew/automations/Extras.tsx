/** Script routines (A-1088..1090) and attachments (A-1084): the editor's fields and the panel's sections. */
import { useState } from "react";
import { Paperclip, X } from "lucide-react";
import type { AttachmentRef, ScriptSettings } from "../../../main/crew/automations/types.js";
import { argsText, bytesText, problemText, type Entry } from "./logic.js";
import { act, api } from "./store.js";
import { LinkButton } from "./ui.js";

export interface ScriptForm { on: boolean; source: string; tools: ScriptSettings["tools"]; args: string }
export const scriptForm = (script: ScriptSettings | undefined): ScriptForm =>
  ({ on: !!script, source: script?.source ?? "", tools: script?.tools ?? [], args: argsText(script?.args ?? {}) });
const TOOLS: { value: ScriptSettings["tools"][number]; label: string }[] = [{ value: "shell", label: "Shell" }, { value: "fetch", label: "Fetch" }];

/** "Advanced: run a program first": the source, the tools it may use, and its arguments. */
export function ScriptFields({ value, onChange }: { value: ScriptForm; onChange: (form: ScriptForm) => void }) {
  return <details className="text-xs" open={value.on}>
    <summary className="cursor-pointer py-1 font-semibold">Advanced: run a program first</summary>
    <div className="mt-3 flex flex-col gap-3">
      <label className="flex items-center gap-2"><input type="checkbox" checked={value.on} onChange={(event) => onChange({ ...value, on: event.target.checked })} />Run a program before the bot</label>
      {value.on && <>
        <label className="crew-field">Program (JavaScript)
          <textarea className="min-h-[140px]! font-mono! text-[12px]!" spellCheck={false} value={value.source} onChange={(event) => onChange({ ...value, source: event.target.value })}
            placeholder={"const page = await fetch(args.url);\nreturn { run: page.includes(args.word), note: \"The word appeared.\" };"} />
          <span className="crew-field-hint">It decides whether the bot runs, and with what note.</span>
        </label>
        <fieldset className="crew-field"><legend className="mb-1.5">It may use</legend>
          <div className="flex gap-4">{TOOLS.map((tool) => <label key={tool.value} className="flex items-center gap-2 font-normal">
            <input type="checkbox" checked={value.tools.includes(tool.value)}
              onChange={(event) => onChange({ ...value, tools: event.target.checked ? [...value.tools, tool.value] : value.tools.filter((entry) => entry !== tool.value) })} />{tool.label}</label>)}</div>
        </fieldset>
        <label className="crew-field">Arguments (key=value, one per line)
          <textarea className="min-h-[56px]! font-mono! text-[12px]!" spellCheck={false} value={value.args} onChange={(event) => onChange({ ...value, args: event.target.value })} placeholder="url=https://example.com" />
        </label>
      </>}
    </div>
  </details>;
}

/** The files a routine copies into the bot's folder before each run, with Add and remove. */
export function Attachments({ entry, disabled }: { entry: Pick<Entry, "id" | "attachments">; disabled?: boolean }) {
  const [problem, setProblem] = useState("");
  const files: AttachmentRef[] = entry.attachments ?? [];
  const run = (work: () => Promise<unknown>) => { setProblem(""); void act(work).catch((error) => setProblem(problemText(error))); };
  return <section aria-label="Attachments" className="flex flex-col gap-1 text-xs">
    <div className="flex items-baseline gap-2"><h3 className="text-xs font-semibold text-muted">Attachments</h3>
      <LinkButton disabled={disabled || files.length >= 10} onClick={() => run(() => api.addAttachments(entry.id))}>Add files</LinkButton></div>
    {files.length ? files.map((file) => <div key={file.name} className="flex items-center gap-2 rounded-md px-1.5 py-1 hover:bg-hover">
      <Paperclip size={12} className="shrink-0 text-muted" aria-hidden="true" /><span className="min-w-0 flex-1 truncate" title={file.name}>{file.name}</span>
      <span className="text-muted">{bytesText(file.bytes)}</span>
      <button type="button" className="icon-button p-1!" disabled={disabled} aria-label={`Remove ${file.name}`} onClick={() => run(() => api.removeAttachment(entry.id, file.name))}><X size={12} /></button>
    </div>) : <p className="text-muted">Files you add are copied into the bot's folder before each run.</p>}
    {problem && <p role="alert" className="text-danger">{problem}</p>}
  </section>;
}

/** The panel's script section: what it runs, Approve when the bot wrote it, and Test. */
export function ScriptSection({ entry, readOnly }: { entry: Entry; readOnly: boolean }) {
  const script = entry.script!;
  const [result, setResult] = useState<{ output: string; run: boolean; note?: string } | null>(null);
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const needsApproval = entry.needs?.reason === "approval";
  async function test() {
    setBusy(true); setProblem(""); setResult(null);
    try { setResult(await act(() => api.testScript(entry.id))); } catch (error) { setProblem(problemText(error)); } finally { setBusy(false); }
  }
  return <section aria-label="Program" className="flex flex-col gap-2 text-xs">
    <div className="flex items-baseline gap-2"><h3 className="font-semibold text-muted">Program</h3>
      <span className="text-muted">{script.tools.length ? `uses ${script.tools.join(" and ")}` : "no tools"}</span></div>
    <pre className="max-h-48 overflow-auto whitespace-pre-wrap break-all rounded-md bg-surface-subtle p-2 font-mono text-[11px]">{script.source}</pre>
    {Object.keys(script.args).length > 0 && <p className="font-mono text-[11px] text-muted">{argsText(script.args).replace(/\n/g, " · ")}</p>}
    {needsApproval && <p className="text-danger">The bot wrote this program. It runs only after you approve it.</p>}
    <div className="flex gap-2">
      {needsApproval && <button type="button" className="button" disabled={readOnly} onClick={() => void act(() => api.approveScript(entry.id)).catch((error) => setProblem(problemText(error)))}>Approve</button>}
      <button type="button" className="button" disabled={readOnly || busy} onClick={() => void test()}>{busy ? "Testing..." : "Test program"}</button>
    </div>
    {result && <div role="status"><p className={result.run ? "text-ink-soft" : "text-muted"}>{result.run ? "The bot would run" : "The bot would not run"}{result.note ? `: ${result.note}` : "."}</p>
      {result.output && <pre className="mt-1 max-h-32 overflow-auto whitespace-pre-wrap break-all font-mono text-[11px] text-muted">{result.output}</pre>}</div>}
    {problem && <p role="alert" className="text-danger">{problem}</p>}
  </section>;
}
