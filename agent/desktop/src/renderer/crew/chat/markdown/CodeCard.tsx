import { Check, Copy, Download, PenLine, WrapText } from "lucide-react";
import { memo, useState } from "react";
import { copyText, saveText, useFlash } from "./api.js";
import { highlightCode, HIGHLIGHT_LIMIT } from "./highlight.js";

const EXTENSIONS: Record<string, string> = {
  javascript: "js", js: "js", jsx: "jsx", typescript: "ts", ts: "ts", tsx: "tsx", python: "py", py: "py", bash: "sh", sh: "sh", shell: "sh", zsh: "sh",
  json: "json", css: "css", html: "html", xml: "xml", sql: "sql", go: "go", rust: "rs", java: "java", yaml: "yaml", yml: "yml", markdown: "md", md: "md",
  diff: "diff", csv: "csv", mermaid: "mmd", text: "txt",
};

/** A file name for saving a code block: `snippet.<ext>` from its language. */
export function codeFileName(language: string): string {
  return `snippet.${EXTENSIONS[language.toLowerCase()] ?? "txt"}`;
}

/** The caption under a code block: "{language} · {lines} lines". */
export function codeCaption(language: string, code: string): string {
  const lines = code.replace(/\n$/, "").split("\n").length;
  return `${language || "text"} \u00b7 ${lines} ${lines === 1 ? "line" : "lines"}`;
}

function ActionButton({ label, flash, icon, onClick, pressed }: { label: string; flash?: string | null; icon: React.ReactNode; onClick(): void; pressed?: boolean }) {
  return <button type="button" className="md-action" aria-label={label} aria-pressed={pressed} title={label} onClick={onClick}>
    {flash === "Copied" || flash === "Saved" ? <Check size={13} aria-hidden /> : icon}
    <span>{flash ?? label}</span>
  </button>;
}

/** A fenced code block: language, highlighting, Copy, Wrap / Unwrap, Save as file and a line caption. */
export const CodeCard = memo(function CodeCard({ code, language, title }: { code: string; language: string; title?: string }) {
  const [wrap, setWrap] = useState(false);
  const [copied, flashCopy] = useFlash();
  const [saved, flashSave] = useFlash();
  const html = highlightCode(code, language);
  return <figure className="md-card md-code" data-language={language || "text"}>
    <div className="md-card-head">
      <span className="md-card-label">{title ?? (language || "text")}</span>
      <div className="md-card-actions">
        <ActionButton label="Copy" flash={copied} icon={<Copy size={13} aria-hidden />} onClick={() => { void copyText(code).then(flashCopy); }} />
        <ActionButton label={wrap ? "Unwrap" : "Wrap"} pressed={wrap} icon={<WrapText size={13} aria-hidden />} onClick={() => setWrap(!wrap)} />
        <ActionButton label="Save as file" flash={saved} icon={<Download size={13} aria-hidden />} onClick={() => { void saveText(codeFileName(language), code).then((label) => label && flashSave(label)); }} />
      </div>
    </div>
    <pre className="md-pre" data-wrap={wrap || undefined}>
      {html !== null
        ? <code className="hljs" dangerouslySetInnerHTML={{ __html: html }} />
        : <code>{code}</code>}
    </pre>
    <figcaption className="md-caption">
      {codeCaption(language, code)}{code.length > HIGHLIGHT_LIMIT ? " \u00b7 shown as plain text" : ""}
    </figcaption>
  </figure>;
});

/** A mermaid fence: shown as its source with Copy (diagrams are not drawn in the app). */
export function DiagramCard({ code }: { code: string }) {
  return <CodeCard code={code} language="mermaid" title="Diagram" />;
}

/** A code fence still streaming: plain text, no parsing. */
export function OpenFence({ code, language }: { code: string; language: string }) {
  return <figure className="md-card md-code" data-language={language || "text"} data-streaming="">
    <div className="md-card-head"><span className="md-card-label">{language || "text"}</span></div>
    <pre className="md-pre"><code>{code}</code></pre>
  </figure>;
}

/** A ```draft fence: text the bot proposes, editable in place, with Copy and "Use in message". */
export function DraftCard({ text, onInsert }: { text: string; onInsert?(text: string): void }) {
  const initial = text.replace(/\n$/, "");
  const [value, setValue] = useState(initial);
  const [copied, flashCopy] = useFlash();
  const edited = value !== initial;
  return <figure className="md-card md-draft">
    <div className="md-card-head">
      <span className="md-card-label"><PenLine size={13} aria-hidden /> Draft{edited && <span className="md-edited">{" \u00b7 Edited"}</span>}</span>
      <div className="md-card-actions">
        <ActionButton label="Copy" flash={copied} icon={<Copy size={13} aria-hidden />} onClick={() => { void copyText(value).then(flashCopy); }} />
        {onInsert && <button type="button" className="md-action md-action-strong" onClick={() => onInsert(value)}>Use in message</button>}
      </div>
    </div>
    <textarea className="md-draft-text" aria-label="Draft text" dir="auto" value={value} rows={Math.min(14, Math.max(3, value.split("\n").length + 1))} onChange={(event) => setValue(event.target.value)} />
  </figure>;
}
