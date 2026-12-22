import { useEffect, useId, useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { ArrowLeft, ChevronLeft, ChevronRight, Search, X } from "lucide-react";
import { useT } from "../locales/use-locale.js";
import { matchSections, type SearchableSection } from "./sections.js";

/** One section of a bot's or channel's settings. */
export interface SettingsSpec extends SearchableSection<string> {
  /** Where the section sits; built-in sections and feature pages share one order. */
  order: number;
  /** The short value shown beside the section's page in the list. */
  summary?: string;
  /** Saving... / Saved beside the page's title. */
  status?: ReactNode;
  render(): ReactNode;
}

/** A page of the settings list: a few related sections drawn one under another. */
export interface SettingsPageSpec { id: string; label: string; sections: readonly string[] }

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

/** A page as drawn: its label and the sections it holds, in their order. */
export interface SettingsPage { id: string; label: string; sections: SettingsSpec[] }

/**
 * The list's pages: each group with the sections it names that exist, in the group's order, then every
 * section no group names on a page of its own (a feature added later is never unreachable).
 */
export function settingsPages(sections: readonly SettingsSpec[], groups: readonly SettingsPageSpec[] = []): SettingsPage[] {
  const placed = new Set<string>();
  const pages: SettingsPage[] = [];
  for (const group of groups) {
    const own = group.sections.flatMap((id) => sections.filter((section) => section.id === id && !placed.has(id)));
    if (!own.length) continue;
    for (const section of own) placed.add(section.id);
    pages.push({ id: group.id, label: group.label, sections: own });
  }
  for (const section of sections) if (!placed.has(section.id)) pages.push({ id: section.id, label: section.label, sections: [section] });
  return pages;
}

/**
 * The settings of a bot or a channel in the right-hand panel: Back, a search over every section, and
 * a short list of pages like the app's Settings. Choosing one shows its sections; its title leads
 * back to the list. `section` opens the page of one section from outside.
 */
export function SectionedSettings({ title, sections, pages: groups, section, close, header }: {
  title: string; sections: readonly SettingsSpec[]; pages?: readonly SettingsPageSpec[]; section?: string; close(): void;
  /** Drawn under the title on the list, above the search (a bot's overview); a function gets the way to open a section. */
  header?: ReactNode | ((open: (section: string) => void) => ReactNode);
}) {
  const t = useT();
  const pages = settingsPages(sections, groups);
  const pageOf = (id: string | undefined) => id ? pages.find((page) => page.id === id || page.sections.some((entry) => entry.id === id)) : undefined;
  const [open, setOpen] = useState<string>(() => pageOf(section)?.id ?? "");
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const root = useRef<HTMLElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const titleId = useId();
  const listId = useId();
  const searching = query.trim().length > 0;
  const matches = matchSections(query, sections);
  const page = pages.find((entry) => entry.id === open);
  const row = (id: string) => root.current?.querySelector<HTMLButtonElement>(`[data-section-header="${CSS.escape(id)}"]`);

  /** Opens the page holding `id` (a page or a section) and brings that section into view. */
  function show(id: string, focus = true) {
    const target = pageOf(id);
    if (!target) return;
    setOpen(target.id); setQuery("");
    const place = () => {
      const part = target.id === id ? null : root.current?.querySelector<HTMLElement>(`[data-section="${CSS.escape(id)}"]`);
      if (part) part.scrollIntoView({ block: "start" }); else root.current?.querySelector(".crew-settings-body")?.scrollTo({ top: 0 });
    };
    requestAnimationFrame(() => {
      place();
      if (focus) root.current?.querySelector<HTMLButtonElement>(".crew-settings-page-back")?.focus();
    });
    // Sections above it fill in as their data loads and push it down: place it again once they have.
    if (target.id !== id) for (const delay of [150, 450]) setTimeout(place, delay);
  }
  function backToList() {
    const from = open;
    setOpen("");
    requestAnimationFrame(() => row(from)?.focus());
  }

  // A section asked for from outside (a menu, the panel) opens its page and comes into view.
  useLayoutEffect(() => { if (pageOf(section)) show(section!); }, [section]);
  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    // The search takes focus for typing, with no ring until the keyboard moves it.
    if (!pageOf(section)) search.current?.focus({ focusVisible: false } as FocusOptions);
    return () => { if (previous?.isConnected) previous.focus(); };
  }, []);
  // A section's name is said once. Under a section heading, a first row of the same name (Check before done >
  // Check before done) takes the heading's place; on a page of one section, whose title already names it, the
  // row's label stays for screen readers only (Model > Model). Feature pages draw their rows late, so this
  // follows the page's changes.
  useEffect(() => {
    const body = root.current?.querySelector<HTMLElement>(".crew-settings-body[data-page]");
    if (!body) return;
    const tidy = () => {
      for (const part of body.querySelectorAll<HTMLElement>("[data-section]")) {
        const name = part.getAttribute("aria-label")?.trim().toLocaleLowerCase();
        const first = part.querySelector<HTMLElement>(".crew-settings-row-label > :first-child, .crew-settings-switch-label, .settings-row-title, :is(h3, h4):not(.crew-settings-part-title)");
        const repeats = !!first && first.textContent?.trim().toLocaleLowerCase() === name;
        const titled = !!part.querySelector(":scope > .crew-settings-part-title");
        // A feature's own heading never stands in for the section's title; only a row can.
        const heading = !!first?.matches("h3, h4");
        part.toggleAttribute("data-title-repeated", repeats && titled && !heading);
        const hide = repeats && (!titled || heading);
        first?.classList.toggle("sr-only", hide);
        first?.closest(".crew-settings-row")?.toggleAttribute("data-label-hidden", hide && !first.nextElementSibling);
        for (const row of part.querySelectorAll("[data-stands-in]")) row.removeAttribute("data-stands-in");
        if (repeats && titled && !heading) first?.closest(".settings-row")?.setAttribute("data-stands-in", "");
      }
    };
    tidy();
    const observer = new MutationObserver(tidy);
    observer.observe(body, { childList: true, subtree: true });
    return () => observer.disconnect();
  }, [open]);

  function searchKey(event: KeyboardEvent<HTMLInputElement>) {
    if (event.nativeEvent.isComposing) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (!searching) { if (event.key === "ArrowDown" && pages[0]) row(pages[0].id)?.focus(); return; }
      if (matches.length) setActive((active + (event.key === "ArrowDown" ? 1 : -1) + matches.length) % matches.length);
    } else if (event.key === "Enter" && searching) {
      event.preventDefault();
      const match = matches[Math.min(active, matches.length - 1)];
      if (match) show(match.id);
    } else if (event.key === "Escape" && searching) {
      event.preventDefault(); event.stopPropagation(); setQuery("");
    }
  }
  function rowKey(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    if (event.altKey || event.metaKey || event.ctrlKey || event.nativeEvent.isComposing) return;
    const go = (next: number) => { event.preventDefault(); row(pages[next]!.id)?.focus(); };
    if (event.key === "ArrowDown") go(Math.min(index + 1, pages.length - 1));
    else if (event.key === "ArrowUp") { if (index === 0) { event.preventDefault(); search.current?.focus(); } else go(index - 1); }
    else if (event.key === "Home") go(0);
    else if (event.key === "End") go(pages.length - 1);
  }
  function panelKey(event: KeyboardEvent<HTMLElement>) {
    if (event.key !== "Escape" || event.defaultPrevented) return;
    const target = event.target as Element;
    // A dialog or menu opened from the panel handles its own Escape.
    if (target.closest("dialog, [data-ui-menu]") || !root.current?.contains(target)) return;
    event.preventDefault();
    if (searching) setQuery(""); else if (page) backToList(); else close();
  }

  const activeIndex = Math.min(active, matches.length - 1);
  const pageLabel = (id: string) => pageOf(id)?.label;
  const summary = (entry: SettingsPage) => entry.sections.map((part) => part.summary).find(Boolean);
  // One back control, one level up (N5): "← Nova settings" on the list closes them, "‹ Abilities" on a page leads to the list.
  return <aside ref={root} className="crew-settings" aria-labelledby={titleId} onKeyDown={panelKey}>
    <h2 id={titleId} className="sr-only">{title}</h2>
    <header className="crew-settings-header">
      {page ? <>
        <button type="button" className="crew-settings-page-back" title={t("shellui.settings.allSettings")} onClick={backToList}>
          <ChevronLeft size={16} aria-hidden="true" className="rtl:-scale-x-100" /><span>{page.label}</span>
        </button>
        {page.sections.map((part) => <span key={part.id} className="crew-settings-page-status">{part.status}</span>)}
      </> : <button type="button" className="crew-settings-back" title={t("common.back")} onClick={close}>
        <ArrowLeft size={15} aria-hidden="true" className="rtl:-scale-x-100" /><span>{title}</span>
      </button>}
    </header>
    {page ? <>
      <div className="crew-settings-body" data-page={page.id}>
        {page.sections.map((part) => {
          const titled = page.sections.length > 1 && part.label !== page.label;
          return <section key={part.id} className="crew-settings-part" data-section={part.id} aria-label={part.label}>
            {titled && <h3 className="crew-settings-part-title">{part.label}</h3>}
            {part.render()}
          </section>;
        })}
      </div>
    </> : <>
      {header && <div className="crew-settings-intro">{typeof header === "function" ? header((id) => show(id, false)) : header}</div>}
      <div className="crew-settings-search">
        <Search size={14} aria-hidden="true" />
        <input ref={search} type="search" role="combobox" aria-label={t("shellui.settings.search")} placeholder={t("shellui.settings.search")} value={query}
          aria-expanded={searching} aria-controls={listId} aria-autocomplete="list"
          aria-activedescendant={searching && activeIndex >= 0 ? `${listId}-${matches[activeIndex]!.id}` : undefined}
          onChange={(event) => { setQuery(event.target.value); setActive(0); }} onKeyDown={searchKey} />
        {searching && <button type="button" className="icon-button" aria-label={t("shellui.common.clear")} onClick={() => { setQuery(""); search.current?.focus(); }}><X size={13} /></button>}
      </div>
      <div id={listId} className="crew-settings-body crew-settings-list" role={searching ? "listbox" : "list"} aria-label={searching ? t("shellui.settings.matching") : t("shellui.settings.allSettings")}>
        {searching && !matches.length && <p className="crew-settings-empty" role="status">{t("shellui.settings.noMatch")}</p>}
        {searching ? matches.map((match, index) => {
          const where = pageLabel(match.id);
          const context = [where !== match.label ? where : "", ...match.rows].filter(Boolean).join(", ");
          return <div key={match.id} id={`${listId}-${match.id}`} role="option" aria-selected={index === activeIndex} data-active={index === activeIndex ? "" : undefined}>
            <button type="button" tabIndex={-1} className="crew-settings-section-header" data-section-header={match.id} onClick={() => show(match.id)}>
              <span className="crew-settings-section-title">{match.label}{context && <span className="crew-settings-section-rows">{context}</span>}</span>
              <ChevronRight size={14} aria-hidden="true" className="rtl:-scale-x-100" />
            </button>
          </div>;
        }) : pages.map((entry, index) => <div key={entry.id} role="listitem">
          <button type="button" className="crew-settings-section-header" data-section-header={entry.id} onClick={() => show(entry.id)} onKeyDown={(event) => rowKey(event, index)}>
            <span className="crew-settings-section-title">{entry.label}</span>
            {summary(entry) && <span className="crew-settings-summary">{summary(entry)}</span>}
            <ChevronRight size={14} aria-hidden="true" className="rtl:-scale-x-100" />
          </button>
        </div>)}
      </div>
    </>}
  </aside>;
}
