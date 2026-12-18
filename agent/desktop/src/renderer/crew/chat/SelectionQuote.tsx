import { useEffect, useState, type RefObject } from "react";
import { Quote } from "lucide-react";
import { useT } from "../locales/use-locale.js";

const LIMIT = 12_000;

/**
 * Selecting text in a message offers "Quote": the selection goes above the message box as what the
 * next message replies to. Longer selections ask to be shortened.
 */
export function SelectionQuote({ root, quote }: { root: RefObject<HTMLElement | null>; quote(text: string): void }) {
  const t = useT();
  const [at, setAt] = useState<{ x: number; y: number; text: string } | null>(null);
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
    const clear = () => setAt(null);
    element.addEventListener("mouseup", update);
    element.addEventListener("keyup", update);
    element.addEventListener("scroll", clear, true);
    return () => { element.removeEventListener("mouseup", update); element.removeEventListener("keyup", update); element.removeEventListener("scroll", clear, true); };
  }, [root]);
  if (!at) return null;
  const long = at.text.length > LIMIT;
  return <button type="button" className="crew-quote-button" style={{ left: at.x, top: at.y }} disabled={long}
    onMouseDown={(event) => event.preventDefault()}
    onClick={() => { quote(at.text); window.getSelection()?.removeAllRanges(); setAt(null); }}>
    <Quote size={13} aria-hidden="true" />{long ? t("chatui.quote.shorten") : t("chatui.quote.quote")}
  </button>;
}
