import { useLayoutEffect, useRef, useState } from "react";
import { useT } from "../../locales/use-locale.js";

/** A memory note's text: three lines at most until the person asks for the rest. */
export function NoteText({ text }: { text: string }) {
  const t = useT();
  const box = useRef<HTMLParagraphElement>(null);
  const [open, setOpen] = useState(false);
  const [long, setLong] = useState(false);
  useLayoutEffect(() => {
    const element = box.current;
    if (element && !open) setLong(element.scrollHeight > element.clientHeight + 1);
  }, [text, open]);
  return <>
    <p ref={box} className="memory-note-text" data-clamped={open ? undefined : ""}>{text}</p>
    {(long || open) && <button type="button" className="memory-link" aria-expanded={open} onClick={() => setOpen(!open)}>{t(open ? "knowledge.memory.showLess" : "knowledge.memory.showMore")}</button>}
  </>;
}
