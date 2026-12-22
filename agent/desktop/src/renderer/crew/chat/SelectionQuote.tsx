import { useEffect, useState, type RefObject } from "react";
import { MessageSquareQuote, Quote } from "lucide-react";
import { Button, MOD } from "../../ui/index.js";
import { CITATION_COMMENT_LIMIT } from "./message-model.js";
import { useT } from "../locales/use-locale.js";

const LIMIT = 12_000;

/**
 * Selecting text in a message offers "Quote" (what the next message replies to) and "Cite" (a passage
 * the next message cites, with an optional comment; several stack as chips). Longer selections ask to
 * be shortened. In the cite form, Cmd/Ctrl+Enter adds the citation and sends.
 */
export function SelectionQuote({ root, quote, cite }: { root: RefObject<HTMLElement | null>; quote(text: string): void; cite?(text: string, comment: string, send: boolean): void }) {
  const t = useT();
  const [at, setAt] = useState<{ x: number; y: number; text: string } | null>(null);
  const [citing, setCiting] = useState<{ x: number; y: number; text: string } | null>(null);
  const [comment, setComment] = useState("");
  useEffect(() => {
    const element = root.current;
    if (!element) return;
    const update = () => {
      const selection = window.getSelection();
      const text = selection?.toString().trim() ?? "";
      const range = selection && selection.rangeCount ? selection.getRangeAt(0) : null;
      const inside = range && element.contains(range.commonAncestorContainer) && (range.commonAncestorContainer instanceof Element ? range.commonAncestorContainer : range.commonAncestorContainer.parentElement)?.closest("[data-message]");
      if (!text || !range || !inside) { setAt(null); return; }
      const rect = range.getBoundingClientRect();
      setAt({ x: rect.left + rect.width / 2, y: rect.top, text });
    };
    const clear = () => { setAt(null); setCiting(null); };
    element.addEventListener("mouseup", update);
    element.addEventListener("keyup", update);
    element.addEventListener("scroll", clear, true);
    return () => { element.removeEventListener("mouseup", update); element.removeEventListener("keyup", update); element.removeEventListener("scroll", clear, true); };
  }, [root]);
  const add = (send: boolean) => {
    if (!citing || !cite) return;
    cite(citing.text, comment, send);
    setCiting(null); setComment("");
  };
  if (citing) return <form className="crew-cite-form" style={{ left: citing.x, top: citing.y }} aria-label={t("chatActions.citeForm")}
    onSubmit={(event) => { event.preventDefault(); add(false); }}>
    <textarea rows={2} maxLength={CITATION_COMMENT_LIMIT} autoFocus value={comment} placeholder={t("chatActions.citeComment")} aria-label={t("chatActions.citeComment")}
      onChange={(event) => setComment(event.target.value)}
      onKeyDown={(event) => {
        if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); setCiting(null); setComment(""); }
        else if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); add(true); }
      }} />
    <div className="crew-cite-actions"><span className="crew-card-meta">{t("chatActions.citeSendHint", { mod: MOD })}</span><Button type="submit" size="sm" variant="primary">{t("chatActions.citeAdd")}</Button></div>
  </form>;
  if (!at) return null;
  const long = at.text.length > LIMIT;
  return <span className="crew-quote-buttons" style={{ left: at.x, top: at.y }}>
    <button type="button" className="crew-quote-button" disabled={long}
      onMouseDown={(event) => event.preventDefault()}
      onClick={() => { quote(at.text); window.getSelection()?.removeAllRanges(); setAt(null); }}>
      <Quote size={13} aria-hidden="true" />{long ? t("chatui.quote.shorten") : t("chatui.quote.quote")}
    </button>
    {cite && !long && <button type="button" className="crew-quote-button" onMouseDown={(event) => event.preventDefault()}
      onClick={() => { setCiting(at); window.getSelection()?.removeAllRanges(); setAt(null); }}>
      <MessageSquareQuote size={13} aria-hidden="true" />{t("chatActions.cite")}
    </button>}
  </span>;
}
