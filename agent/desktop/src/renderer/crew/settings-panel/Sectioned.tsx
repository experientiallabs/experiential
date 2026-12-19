import { useEffect, useId, useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { ArrowLeft, ChevronRight, Search, X } from "lucide-react";
import { useT } from "../locales/use-locale.js";
import { matchSections, type SearchableSection } from "./sections.js";

/** One section of a bot's or channel's settings. */
export interface SettingsSpec extends SearchableSection<string> {
  /** Where the section sits; built-in sections and feature pages share one order. */
  order: number;
  /** The short value shown beside the closed section, like the row of a list. */
  summary?: string;
  /** Saving... / Saved beside the section's title. */
  status?: ReactNode;
  render(): ReactNode;
}

/** Sections by order; sections that share an id are drawn as one (a feature's page folds into the built-in one). */
export function mergeSections(sections: readonly SettingsSpec[]): SettingsSpec[] {
  const byId = new Map<string, SettingsSpec>();
  for (const section of [...sections].sort((a, b) => a.order - b.order)) {
    const first = byId.get(section.id);
    if (!first) { byId.set(section.id, section); continue; }
    const { render } = first;
    byId.set(section.id, { ...first, keywords: [...first.keywords, ...section.keywords], render: () => <>{render()}{section.render()}</> });
  }
  return [...byId.values()];
}

/**
 * The settings of a bot or a channel in the right-hand panel: Back, a search over every section, and
 * the sections as one list (the open one expanded). `section` opens one from outside.
 */
export function SectionedSettings({ title, sections, section, close }: { title: string; sections: readonly SettingsSpec[]; section?: string; close(): void }) {
  const t = useT();
  const has = (id: string | undefined): id is string => !!id && sections.some((entry) => entry.id === id);
  // Without a section asked for, every section is closed: the list reads as the settings' table of contents.
  const [open, setOpen] = useState<string>(() => has(section) ? section : "");
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const root = useRef<HTMLElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const titleId = useId();
  const listId = useId();
  const searching = query.trim().length > 0;
  const matches = matchSections(query, sections);
  const shown = searching ? matches : sections.map((entry) => ({ id: entry.id, label: entry.label, rows: [] as string[] }));
  const byId = new Map(sections.map((entry) => [entry.id, entry]));
  const header = (id: string) => root.current?.querySelector<HTMLButtonElement>(`[data-section-header="${CSS.escape(id)}"]`);

  // A section asked for from outside (a menu, the panel) opens and comes into view.
  useLayoutEffect(() => {
    if (!has(section)) return;
    setOpen(section); setQuery("");
    requestAnimationFrame(() => { const button = header(section); button?.scrollIntoView({ block: "nearest" }); button?.focus(); });
  }, [section]);
  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    if (!has(section)) search.current?.focus();
    return () => { if (previous?.isConnected) previous.focus(); };
  }, []);

  function openSection(id: string, focus = true) {
    setOpen(id); setQuery("");
    requestAnimationFrame(() => { const button = header(id); button?.scrollIntoView({ block: "nearest" }); if (focus) button?.focus(); });
  }
  function searchKey(event: KeyboardEvent<HTMLInputElement>) {
    if (event.nativeEvent.isComposing) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (!searching) { if (event.key === "ArrowDown" && shown[0]) header(shown[0].id)?.focus(); return; }
      if (matches.length) setActive((active + (event.key === "ArrowDown" ? 1 : -1) + matches.length) % matches.length);
    } else if (event.key === "Enter" && searching) {
      event.preventDefault();
      const match = matches[Math.min(active, matches.length - 1)];
      if (match) openSection(match.id);
    } else if (event.key === "Escape" && searching) {
      event.preventDefault(); event.stopPropagation(); setQuery("");
    }
  }
  function headerKey(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    if (event.altKey || event.metaKey || event.ctrlKey || event.nativeEvent.isComposing) return;
    const go = (next: number) => { event.preventDefault(); header(shown[next]!.id)?.focus(); };
    if (event.key === "ArrowDown") go(Math.min(index + 1, shown.length - 1));
    else if (event.key === "ArrowUp") { if (index === 0) { event.preventDefault(); search.current?.focus(); } else go(index - 1); }
    else if (event.key === "Home") go(0);
    else if (event.key === "End") go(shown.length - 1);
  }
  function panelKey(event: KeyboardEvent<HTMLElement>) {
    if (event.key !== "Escape" || event.defaultPrevented) return;
    const target = event.target as Element;
    // A dialog or menu opened from the panel handles its own Escape.
    if (target.closest("dialog, [data-ui-menu]") || !root.current?.contains(target)) return;
    event.preventDefault();
    if (searching) setQuery(""); else close();
  }

  const activeIndex = Math.min(active, matches.length - 1);
  return <aside ref={root} className="crew-settings" aria-labelledby={titleId} onKeyDown={panelKey}>
    <header className="crew-settings-header">
      <button type="button" className="crew-settings-back" onClick={close}><ArrowLeft size={15} aria-hidden="true" className="rtl:-scale-x-100" />{t("common.back")}</button>
      <h2 id={titleId} title={title}>{title}</h2>
    </header>
    <div className="crew-settings-search">
      <Search size={14} aria-hidden="true" />
      <input ref={search} type="search" role="combobox" aria-label={t("shellui.settings.search")} placeholder={t("shellui.settings.search")} value={query}
        aria-expanded={searching} aria-controls={listId} aria-autocomplete="list"
        aria-activedescendant={searching && activeIndex >= 0 ? `${listId}-${matches[activeIndex]!.id}` : undefined}
        onChange={(event) => { setQuery(event.target.value); setActive(0); }} onKeyDown={searchKey} />
      {searching && <button type="button" className="icon-button" aria-label={t("shellui.common.clear")} onClick={() => { setQuery(""); search.current?.focus(); }}><X size={13} /></button>}
    </div>
    <div id={listId} className="crew-settings-body" role={searching ? "listbox" : undefined} aria-label={searching ? t("shellui.settings.matching") : undefined}>
      {searching && !matches.length && <p className="crew-settings-empty" role="status">{t("shellui.settings.noMatch")}</p>}
      {shown.map((entry, index) => {
        const spec = byId.get(entry.id)!;
        const expanded = !searching && open === entry.id;
        const panelId = `${listId}-${entry.id}-panel`;
        if (searching) return <div key={entry.id} id={`${listId}-${entry.id}`} role="option" aria-selected={index === activeIndex}
          className="crew-settings-section" data-active={index === activeIndex ? "" : undefined}>
          <button type="button" tabIndex={-1} className="crew-settings-section-header" data-section-header={entry.id} onClick={() => openSection(entry.id)}>
            <span className="crew-settings-section-title">{entry.label}
              {entry.rows.length > 0 && <span className="crew-settings-section-rows">{entry.rows.join(", ")}</span>}
            </span>
            <ChevronRight size={14} aria-hidden="true" />
          </button>
        </div>;
        return <section key={entry.id} className="crew-settings-section" aria-label={entry.label}>
          <button type="button" className="crew-settings-section-header" data-section-header={entry.id} aria-expanded={expanded} aria-controls={panelId}
            onClick={() => openSection(entry.id, false)} onKeyDown={(event) => headerKey(event, index)}>
            <span className="crew-settings-section-title">{entry.label}</span>
            {spec.status}
            {!expanded && spec.summary && <span className="crew-settings-summary">{spec.summary}</span>}
            <ChevronRight size={14} aria-hidden="true" className="crew-settings-chevron" />
          </button>
          {expanded && <div id={panelId} className="crew-settings-section-body">{spec.render()}</div>}
        </section>;
      })}
    </div>
  </aside>;
}
