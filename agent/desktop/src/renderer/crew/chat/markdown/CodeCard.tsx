import { Check, Copy, Download, PenLine, WrapText } from "lucide-react";
import { memo, useState } from "react";
import { copyText, flashedDone, saveText, useFlash } from "./api.js";
import { t, useT } from "../../locales/use-locale.js";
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
  return t("chatui.code.caption", { language: language || t("chatui.code.text"), count: lines });
}

function ActionButton({ label, flash, icon, onClick, pressed }: { label: string; flash?: string | null; icon: React.ReactNode; onClick(): void; pressed?: boolean }) {
  return <button type="button" className="md-action" aria-label={label} aria-pressed={pressed} title={label} onClick={onClick}>
    {flashedDone(flash ?? null) ? <Check size={13} aria-hidden /> : icon}
    <span>{flash ?? label}</span>
  </button>;
}

/** A fenced code block: language, highlighting, Copy, Wrap / Unwrap, Save as file and a line caption. */
export const CodeCard = memo(function CodeCard({ code, language, title }: { code: string; language: string; title?: string }) {
  const t = useT();
  const [wrap, setWrap] = useState(false);
  const [copied, flashCopy] = useFlash();
  const [saved, flashSave] = useFlash();
  const html = highlightCode(code, language);
  return <figure className="md-card md-code" data-language={language || "text"}>
    <div className="md-card-head">
      <span className="md-card-label">{title ?? (language || t("chatui.code.text"))}</span>
      <div className="md-card-actions">
        <ActionButton label={t("chatui.code.copy")} flash={copied} icon={<Copy size={13} aria-hidden />} onClick={() => { void copyText(code).then(flashCopy); }} />
        <ActionButton label={wrap ? t("chatui.code.unwrap") : t("chatui.code.wrap")} pressed={wrap} icon={<WrapText size={13} aria-hidden />} onClick={() => setWrap(!wrap)} />
        <ActionButton label={t("chatui.code.save")} flash={saved} icon={<Download size={13} aria-hidden />} onClick={() => { void saveText(codeFileName(language), code).then((label) => label && flashSave(label)); }} />
      </div>
    </div>
    <pre className="md-pre" data-wrap={wrap || undefined}>
      {html !== null
        ? <code className="hljs" dangerouslySetInnerHTML={{ __html: html }} />
        : <code>{code}</code>}
    </pre>
    <figcaption className="md-caption">
      {codeCaption(language, code)}{code.length > HIGHLIGHT_LIMIT ? t("chatui.code.plain") : ""}
    </figcaption>
  </figure>;
});

/** A code fence still streaming: plain text, no parsing. */
export function OpenFence({ code, language }: { code: string; language: string }) {
  const t = useT();
  return <figure className="md-card md-code" data-language={language || "text"} data-streaming="">
    <div className="md-card-head"><span className="md-card-label">{language || t("chatui.code.text")}</span></div>
    <pre className="md-pre"><code>{code}</code></pre>
  </figure>;
}

/** A ```draft fence: text the bot proposes, editable in place, with Copy and "Use in message". */
export function DraftCard({ text, onInsert }: { text: string; onInsert?(text: string): void }) {
  const t = useT();
  const initial = text.replace(/\n$/, "");
  const [value, setValue] = useState(initial);
  const [copied, flashCopy] = useFlash();
  const edited = value !== initial;
  return <figure className="md-card md-draft">
    <div className="md-card-head">
      <span className="md-card-label"><PenLine size={13} aria-hidden /> {t("chatui.draft.label")}{edited && <span className="md-edited">{t("chatui.draft.edited")}</span>}</span>
      <div className="md-card-actions">
        <ActionButton label={t("chatui.code.copy")} flash={copied} icon={<Copy size={13} aria-hidden />} onClick={() => { void copyText(value).then(flashCopy); }} />
        {onInsert && <button type="button" className="md-action md-action-strong" onClick={() => onInsert(value)}>{t("chatui.draft.use")}</button>}
      </div>
    </div>
    <textarea className="md-draft-text" aria-label={t("chatui.draft.text")} dir="auto" value={value} rows={Math.min(14, Math.max(3, value.split("\n").length + 1))} onChange={(event) => setValue(event.target.value)} />
  </figure>;
}
