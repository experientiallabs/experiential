import { useEffect, useState, type DragEvent } from "react";
import { Check, Copy } from "lucide-react";
import { Button } from "../../ui/index.js";
import { useT } from "../../crew/locales/use-locale.js";

/** A dropped file's name and bytes, read in the window and checked in the host. */
export async function droppedFile(event: DragEvent): Promise<{ name: string; bytes: Uint8Array } | null> {
  const file = event.dataTransfer.files[0];
  return file ? { name: file.name, bytes: new Uint8Array(await file.arrayBuffer()) } : null;
}

/**
 * "Ask your AI": the prompt to copy into any assistant (or into one bot of another app) and a box for
 * its answer. A dropped file goes straight to the review; pasted text is reviewed with Review.
 */
export function AskAi({ bot, answer, setAnswer, dropped }: {
  bot?: string; answer: string; setAnswer(text: string): void; dropped(file: { name: string; bytes: Uint8Array }): void;
}) {
  const t = useT();
  const [prompt, setPrompt] = useState("");
  const [copied, setCopied] = useState(false);
  const [dragging, setDragging] = useState(false);
  useEffect(() => { void window.desktop.setup.prompt(bot).then(setPrompt, () => {}); }, [bot]);
  async function copy() {
    await window.desktop.copyText(prompt);
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  }
  async function drop(event: DragEvent) {
    event.preventDefault();
    setDragging(false);
    const file = await droppedFile(event);
    if (file) dropped(file);
  }
  return <div>
    <div className="flex items-center gap-3">
      <p className="setup-line flex-1">{bot ? t("setup.ai.botCopyLine", { name: bot }) : t("setup.ai.copyLine")}</p>
      <Button size="sm" icon={copied ? <Check size={14} /> : <Copy size={14} />} disabled={!prompt} onClick={() => void copy()} data-action="copy-prompt">
        {copied ? t("setup.ai.copied") : t("setup.ai.copy")}
      </Button>
    </div>
    <pre className="setup-prompt" aria-label={t("setup.ai.copy")}>{prompt}</pre>
    <label className="crew-field block text-body font-medium">{t("setup.ai.answer")}
      <textarea className="setup-answer" value={answer} placeholder={t("setup.ai.placeholder")} spellCheck={false} data-dragging={dragging || undefined}
        onChange={(event) => setAnswer(event.target.value)} onDragOver={(event) => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)}
        onDrop={(event) => void drop(event)} />
    </label>
  </div>;
}
