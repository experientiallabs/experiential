import { useId, useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { ChevronDown } from "lucide-react";
import { Menu, useMenu } from "./Menu.js";
import { useUiText } from "./text.js";
import { arrowStep } from "./position.js";

export interface Tab { id: string; label: string; count?: number; icon?: ReactNode }

/**
 * Which tabs fit in `available` pixels, in order; the rest go behind a More button of `moreWidth`.
 * The selected tab is always visible: when it would overflow, it takes the place of the last tab that fits.
 */
export function splitTabs(widths: readonly number[], available: number, moreWidth: number, selected: number, gap = 0): { visible: number[]; overflow: number[] } {
  const total = widths.reduce((sum, width) => sum + width, 0) + gap * Math.max(0, widths.length - 1);
  const all = widths.map((_, index) => index);
  if (total <= available) return { visible: all, overflow: [] };
  const room = available - moreWidth - gap;
  const visible: number[] = [];
  let used = 0;
  for (const index of all) {
    const width = (widths[index] ?? 0) + (visible.length ? gap : 0);
    if (used + width > room) break;
    visible.push(index);
    used += width;
  }
  if (selected >= 0 && selected < widths.length && !visible.includes(selected)) {
    const need = () => used + (widths[selected] ?? 0) + (visible.length ? gap : 0);
    while (visible.length && need() > room) used -= (widths[visible.pop()!] ?? 0) + (visible.length ? gap : 0);
    visible.push(selected);
    visible.sort((a, b) => a - b);
  }
  return { visible, overflow: all.filter((index) => !visible.includes(index)) };
}

const GAP = 4;

/**
 * The one tab strip: 32px underline tabs (13/500, a 2px ink underline drawn inside, no scrollbar).
 * Tabs that do not fit move to a More menu; the selected tab never hides there. Arrow keys, Home and
 * End move between the visible tabs and select them. Panels use `tabPanelId(idBase, tab.id)`.
 */
export function Tabs({ tabs, selected, onSelect, label, idBase: givenBase }: {
  tabs: readonly Tab[]; selected: string; onSelect(id: string): void; label: string; idBase?: string;
}) {
  const words = useUiText();
  const generated = useId();
  const idBase = givenBase ?? generated;
  const strip = useRef<HTMLDivElement>(null);
  const measure = useRef<HTMLDivElement>(null);
  const menu = useMenu();
  const selectedIndex = tabs.findIndex((tab) => tab.id === selected);
  const [split, setSplit] = useState<{ visible: number[]; overflow: number[] }>({ visible: tabs.map((_, index) => index), overflow: [] });

  useLayoutEffect(() => {
    const recompute = () => {
      const widths = [...measure.current?.children ?? []].map((child) => child.getBoundingClientRect().width);
      const moreWidth = measure.current?.lastElementChild?.getBoundingClientRect().width ?? 0;
      const available = strip.current?.getBoundingClientRect().width ?? 0;
      // A strip with no layout yet (hidden, or a server render) shows every tab.
      if (!available) return;
      setSplit(splitTabs(widths.slice(0, tabs.length), available, moreWidth, selectedIndex, GAP));
    };
    recompute();
    // Tab widths change once the web font loads.
    void document.fonts?.ready.then(recompute);
    if (typeof ResizeObserver === "undefined" || !strip.current) return;
    const observer = new ResizeObserver(recompute);
    observer.observe(strip.current);
    return () => observer.disconnect();
  }, [tabs, selectedIndex]);

  function keyDown(event: KeyboardEvent<HTMLDivElement>) {
    const order = split.visible;
    const at = order.indexOf(selectedIndex);
    const go = (position: number) => {
      const index = order[(position + order.length) % order.length];
      const tab = index === undefined ? undefined : tabs[index];
      if (!tab) return;
      event.preventDefault();
      onSelect(tab.id);
      requestAnimationFrame(() => document.getElementById(tabId(idBase, tab.id))?.focus());
    };
    const step = arrowStep(event, { vertical: false });
    if (step) go(at + step);
    else if (event.key === "Home") go(0);
    else if (event.key === "End") go(order.length - 1);
  }

  const button = (tab: Tab, measuring: boolean) => <button key={tab.id} type="button" role={measuring ? undefined : "tab"} tabIndex={measuring ? -1 : tab.id === selected ? 0 : -1}
    id={measuring ? undefined : tabId(idBase, tab.id)} aria-selected={measuring ? undefined : tab.id === selected} aria-controls={measuring ? undefined : tabPanelId(idBase, tab.id)}
    className="ui-tab" onClick={measuring ? undefined : () => onSelect(tab.id)}>
    {tab.icon && <span className="ui-tab-icon" aria-hidden="true">{tab.icon}</span>}
    {tab.label}
    {tab.count !== undefined && tab.count > 0 && <span className="ui-tab-count">{tab.count}</span>}
  </button>;

  return <div className="ui-tabs" ref={strip}>
    <div role="tablist" aria-label={label} className="ui-tablist" onKeyDown={keyDown}>
      {split.visible.map((index) => tabs[index] && button(tabs[index], false))}
    </div>
    {split.overflow.length > 0 && <button type="button" className="ui-tab ui-tab-more" aria-haspopup="menu" aria-expanded={menu.anchor !== null}
      onClick={(event) => menu.toggle(event.currentTarget)}>{words.more} <ChevronDown size={14} aria-hidden="true" /></button>}
    {menu.anchor && <Menu label={`${words.more}: ${label}`} anchor={menu.anchor} close={menu.close} align="end"
      entries={split.overflow.flatMap((index) => { const tab = tabs[index]; return tab ? [{ id: tab.id, label: tab.count ? `${tab.label} (${tab.count})` : tab.label, run: () => onSelect(tab.id) }] : []; })} />}
    <div ref={measure} className="ui-tabs-measure" aria-hidden="true">
      {tabs.map((tab) => button(tab, true))}
      <button type="button" tabIndex={-1} className="ui-tab ui-tab-more">{words.more} <ChevronDown size={14} /></button>
    </div>
  </div>;
}

export function tabId(base: string, id: string): string { return `${base}-tab-${id}`; }
export function tabPanelId(base: string, id: string): string { return `${base}-panel-${id}`; }

/** A tab panel wired to its tab. */
export function TabPanel({ idBase, id, children, className }: { idBase: string; id: string; children: ReactNode; className?: string }) {
  return <div role="tabpanel" id={tabPanelId(idBase, id)} aria-labelledby={tabId(idBase, id)} tabIndex={0} className={className}>{children}</div>;
}
