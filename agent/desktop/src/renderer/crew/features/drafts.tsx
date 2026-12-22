import { useState } from "react";
import { Button, Card } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import { messageRenderers, toolRenderer } from "../slots/messages.js";
import type { CrewView } from "../slots/types.js";

const MARKER = "crew-draft ";
function parse(output: string): { title: string; text: string } | null {
  if (!output.startsWith(MARKER)) return null;
  const end = output.indexOf("\n");
  try { return JSON.parse(output.slice(MARKER.length, end >= 0 ? end : undefined)) as { title: string; text: string }; } catch { return null; }
}

/** A bot's show_draft: the draft in an editable box, copied or moved to the message box as the person left it. Nothing is sent. */
function DraftCard({ draft, view }: { draft: { title: string; text: string }; view: CrewView }) {
  const t = useT();
  const [text, setText] = useState(draft.text);
  const [copied, setCopied] = useState(false);
  const label = draft.title || t("roster.draft.title");
  return <Card className="crew-handoff crew-draft" aria-label={label}>
    <strong className="text-[13px] font-semibold">{label}</strong>
    <textarea className="crew-draft-text" aria-label={t("roster.draft.edit", { title: label })} value={text} rows={Math.min(14, Math.max(3, text.split("\n").length + 1))} onChange={(event) => { setText(event.target.value); setCopied(false); }} />
    <div className="flex flex-wrap items-center gap-2">
      <Button size="sm" variant="primary" onClick={() => view.insert(text)}>{t("roster.draft.toMessage")}</Button>
      <Button size="sm" variant="ghost" onClick={() => void Promise.resolve(window.desktop.copyText(text)).then(() => setCopied(true), () => {})}>{t(copied ? "roster.draft.copied" : "roster.draft.copy")}</Button>
      {text !== draft.text && <Button size="sm" variant="ghost" onClick={() => setText(draft.text)}>{t("roster.draft.reset")}</Button>}
    </div>
  </Card>;
}

messageRenderers.register(toolRenderer({ id: "draft-card", tool: "show_draft", render: ({ tool, view }) => {
  const draft = tool.done && !tool.error ? parse(tool.output) : null;
  return draft ? <DraftCard draft={draft} view={view} /> : null;
} }));
