import { useCallback, useLayoutEffect, useRef, useState } from "react";
import { ChevronDown } from "lucide-react";
import { ChatMenu } from "./ChatMenu.js";
import { useT } from "./locales/use-locale.js";

/** One tab of a profile panel's row. */
export interface TabRowItem { id: string; label: string }

/**
 * Drops repeated labels: the first tab with a label keeps it, later ones are left out. A panel
 * never shows two tabs of one name ("Library" from the panel and from a feature).
 */
export function uniqueTabs<T extends TabRowItem>(tabs: readonly T[]): T[] {
  const seen = new Set<string>();
  return tabs.filter((tab) => { const key = tab.label.trim().toLowerCase(); if (seen.has(key)) return false; seen.add(key); return true; });
}

/** How many tabs fit `width` (measured sizes, the More button's last); at least one. */
export function tabsThatFit(width: number, sizes: readonly number[], moreWidth: number): number {
  const total = sizes.reduce((sum, size) => sum + size, 0);
  if (!width || total <= width) return sizes.length;
  let used = moreWidth, count = 0;
  while (count < sizes.length && used + sizes[count]! <= width) used += sizes[count++]!;
  return Math.max(1, count);
}

/**
 * A profile panel's tab row. Tabs that do not fit its width go behind a "More" menu (the open
 * tab always shows); arrows, Home and End move between every tab, hidden ones included.
 */
export function TabRow({ tabs, selected, choose, label, idPrefix, panelId, className }: {
  tabs: readonly TabRowItem[]; selected: string; choose(id: string): void; label: string;
  /** Tab element ids are `<idPrefix><tab id>`. */
  idPrefix: string; panelId: string; className: string;
}) {
  const t = useT();
  const row = useRef<HTMLDivElement>(null);
  const measure = useRef<HTMLDivElement>(null);
  const [fit, setFit] = useState(tabs.length);
  const [more, setMore] = useState<{ x: number; y: number } | null>(null);
  const closeMore = useCallback(() => setMore(null), []);
  const labels = tabs.map((tab) => tab.label).join("\u0000");
  useLayoutEffect(() => {
    const compute = () => {
      const sizes = [...measure.current?.children ?? []].map((node) => (node as HTMLElement).offsetWidth + 4);
      const moreWidth = sizes.pop() ?? 56;
      setFit(tabsThatFit(row.current?.clientWidth ?? 0, sizes, moreWidth));
    };
    compute();
    const observer = new ResizeObserver(compute);
    if (row.current) observer.observe(row.current);
    return () => observer.disconnect();
  }, [labels]);
  const shownIds = new Set(tabs.slice(0, fit).map((tab) => tab.id));
  if (!shownIds.has(selected) && tabs.some((tab) => tab.id === selected)) { shownIds.delete(tabs[fit - 1]?.id ?? ""); shownIds.add(selected); }
  const hidden = tabs.filter((tab) => !shownIds.has(tab.id));
  const focusTab = (id: string) => requestAnimationFrame(() => document.getElementById(`${idPrefix}${id}`)?.focus());
  const pick = (id: string) => { choose(id); focusTab(id); };
  return <>
    <div ref={row} className={className} role="tablist" aria-label={label} onKeyDown={(event) => {
      const at = tabs.findIndex((tab) => tab.id === selected);
      const next = event.key === "ArrowRight" ? at + 1 : event.key === "ArrowLeft" ? at - 1 : event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 : null;
      if (next === null || !(event.target as HTMLElement).matches('[role="tab"]')) return;
      event.preventDefault();
      pick(tabs[(next + tabs.length) % tabs.length]!.id);
    }}>
      {tabs.filter((tab) => shownIds.has(tab.id)).map((tab) => {
        const on = selected === tab.id;
        return <button key={tab.id} type="button" role="tab" id={`${idPrefix}${tab.id}`} aria-selected={on} tabIndex={on ? 0 : -1}
          aria-controls={panelId} onClick={() => choose(tab.id)}>{tab.label}</button>;
      })}
      {hidden.length > 0 && <button type="button" className="crew-tabs-more" aria-haspopup="menu" aria-expanded={more !== null}
        aria-label={t("tabs.moreNamed", { names: hidden.map((tab) => tab.label).join(", ") })}
        onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); setMore(more ? null : { x: box.right - 180, y: box.bottom + 4 }); }}>
        {t("tabs.more")}<ChevronDown size={13} aria-hidden="true" /></button>}
      <div ref={measure} className="crew-tabs-measure" aria-hidden="true">
        {tabs.map((tab) => <span key={tab.id}>{tab.label}</span>)}<span>{t("tabs.more")}<ChevronDown size={13} /></span>
      </div>
    </div>
    {more && <ChatMenu label={t("tabs.moreSections")} at={more} close={closeMore} actions={hidden.map((tab) => ({ id: tab.id, label: tab.label, run: () => pick(tab.id) }))} />}
  </>;
}
