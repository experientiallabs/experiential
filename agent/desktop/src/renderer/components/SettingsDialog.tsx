import { Fragment, useEffect, useMemo, useRef, useState, useSyncExternalStore, type KeyboardEvent, type ReactNode } from "react";
import { Search, X } from "lucide-react";
import type { ConnectorStatus, Conversation, DesktopState } from "../../shared.js";
import { AppearancePicker } from "./AppearancePicker.js";
import { BrowserAccessSetting } from "./BrowserAccessSetting.js";
import { ShellConfinementSetting } from "./ShellConfinementSetting.js";
import { t } from "../crew/locales/use-locale.js";
import { useBackdropClose } from "./dialog-backdrop.js";
import { ConnectorSettings } from "./SettingsConnectors.js";
import { AboutSection, AccountSection, ArchiveSection, SettingsGroup, SettingsRow, SkillsSection } from "./SettingsSections.js";
import { pageOf, settingsPages, type SettingsPageSpec } from "./settings-pages.js";
import { englishSheetText, SheetTextContext, useSheetText, type SheetText } from "./settings-text.js";
import { Kbd, shortcutKeys, Switch } from "../ui/index.js";

export const settingsSections = ["general", "account", "connectors", "skills", "archived", "about"] as const;
export type SettingsSection = typeof settingsSections[number];
/**
 * A section a variant adds after the app's own, such as Crew's feature settings. `rows` are the
 * titles search finds inside it; an `advanced` section is hidden while Advanced mode is off (search
 * still finds it).
 */
export interface ExtraSettingsSection { id: string; label: string; render: () => ReactNode; rows?: string[]; advanced?: boolean }
/** Words of the sheet itself, for a variant that shows another language. */
export interface SettingsWords {
  title: string; search: string; noMatch: (query: string) => string; clear: string; advanced: string; advancedHint: string; advancedTag: string;
  sections: Partial<Record<SettingsSection, string>>;
  /** The words inside the built-in sections; any left out stay English. */
  text?: Partial<SheetText>;
}
/** The rows search finds in the app's own sections, in the window's language (it also reads every drawn title). */
function builtInRows(text: SheetText): Record<SettingsSection, string[]> {
  return {
    general: [text.appearance, text.appearanceLight, text.appearanceDark],
    account: [text.switchAccount, text.signIn, text.remoteGateway, text.creditBalance, text.creditsAndPlan],
    connectors: ["GitHub", "Slack", text.browseConnectors],
    skills: [text.skillLibrary, text.manageSkills],
    archived: [t("classic.archive.restore"), t("classic.archive.deleteConversation")],
    about: [text.version, text.notices],
  };
}
const ADVANCED_KEY = "exp-code.settings.advanced";
/** Whether Advanced mode is on: the settings sheet's switch, which also shows technical detail elsewhere. Off until turned on. */
export function readAdvanced(): boolean {
  try { return localStorage.getItem(ADVANCED_KEY) === "on"; } catch { return false; }
}
/** The row (or group) of a drawn page whose title reads `text`, for a search hit. */
function findRow(node: ParentNode, text: string): HTMLElement | null {
  const wanted = text.toLocaleLowerCase();
  const target = [...node.querySelectorAll<HTMLElement>(`${INDEXED}, strong`)].find((element) => (element.matches("[role=switch][aria-label]") ? element.getAttribute("aria-label") : element.textContent)?.replace(/\s+/g, " ").trim().toLocaleLowerCase() === wanted);
  return target?.closest<HTMLElement>(".settings-row, .settings-group, section, li") ?? target ?? null;
}
/** What the search reads of a drawn section: row titles, group headings, field labels and option names. */
const INDEXED = ".settings-row-title, .settings-part-title, h3, h4, h5, legend, label, .ui-segmented button, [role=radio], [role=switch][aria-label]";
/** The words of one drawn section, for search: each title once, trimmed, short enough to be a setting's name. */
export function harvestRows(node: ParentNode, label: string): string[] {
  const seen = new Set<string>([label.toLocaleLowerCase()]);
  const rows: string[] = [];
  for (const element of node.querySelectorAll<HTMLElement>(INDEXED)) {
    // A label wrapping its whole row (copy and control) is read through its title instead.
    if (element.matches("label") && element.querySelector(".settings-row-title")) continue;
    const text = (element.getAttribute("aria-label") && element.matches("[role=switch]") ? element.getAttribute("aria-label")! : element.textContent ?? "").replace(/\s+/g, " ").trim();
    if (!text || text.length > 64 || seen.has(text.toLocaleLowerCase())) continue;
    seen.add(text.toLocaleLowerCase());
    rows.push(text);
  }
  return rows;
}
/** A search hit: a section, or a row inside one. Lower scores rank first. */
interface Hit { id: SettingsSectionId; row?: string; score: number; advanced: boolean }
export function searchSettings(query: string, sections: Array<{ id: SettingsSectionId; label: string; rows: string[]; advanced: boolean }>): Hit[] {
  const needle = query.trim().toLocaleLowerCase();
  if (!needle) return [];
  const rank = (text: string) => { const value = text.toLocaleLowerCase(); return value === needle ? 0 : value.startsWith(needle) ? 1 : value.split(/\s+/).some((word) => word.startsWith(needle)) ? 2 : value.includes(needle) ? 3 : -1; };
  const hits: Hit[] = [];
  for (const section of sections) {
    const own = rank(section.label);
    if (own >= 0) hits.push({ id: section.id, score: own, advanced: section.advanced });
    for (const row of section.rows) {
      const score = rank(row);
      if (score >= 0 && row.toLocaleLowerCase() !== section.label.toLocaleLowerCase()) hits.push({ id: section.id, row, score: score + 0.5, advanced: section.advanced });
    }
  }
  return hits.sort((a, b) => a.score - b.score).slice(0, 30);
}
/** A built-in section, or the id of an extra section. */
export type SettingsSectionId = SettingsSection | (string & {});
const sections: Record<SettingsSection, { label: string }> = {
  general: { label: "General" },
  account: { label: "Account" },
  connectors: { label: "Connectors" },
  skills: { label: "Skills" },
  archived: { label: "Archived conversations" },
  about: { label: "About" },
};

export interface SettingsProps {
  section: SettingsSectionId;
  onSection: (section: SettingsSectionId) => void;
  extraSections?: ExtraSettingsSection[];
  onClosed: () => void;
  account: DesktopState["account"];
  connected: boolean;
  signingIn: boolean;
  switchDisabled: boolean;
  conversations: Conversation[];
  connectors: ConnectorStatus[];
  connectorProblem: string;
  /** How many models the account can call, for the Account page's glance (Crew passes it). */
  models?: number;
  onLogin: () => void;
  onCancel: () => void;
  onRefresh: () => void;
  onAction: (thread: Conversation, action: "restore" | "delete") => Promise<void>;
  onOpenCredits: () => void;
  words: SettingsWords;
  /** Built-in sections this window has no use for (Crew keeps no archived conversations). */
  hiddenSections?: readonly SettingsSection[];
  /** Groups related sections into pages under nav headings; without it every section is a nav entry. */
  pages?: readonly SettingsPageSpec[];
}

let request: { section: SettingsSectionId; returnFocus: HTMLElement | null } | null = null;
const listeners = new Set<() => void>();
function publish(next: typeof request) { request = next; for (const listener of listeners) listener(); }
/** Whether the settings sheet is open, for a flow that waits for something done there (a bot's Connect an app). */
export function useSettingsOpen(): boolean {
  return useSyncExternalStore(listener => { listeners.add(listener); return () => listeners.delete(listener); }, () => request !== null);
}

/**
 * Opens the settings sheet, or switches its section when it is already open. Focus returns to
 * `returnFocus` (or to whatever had focus) when it closes.
 */
export function openSettings(section: SettingsSectionId = "general", returnFocus?: HTMLElement | null) {
  publish({ section, returnFocus: request?.returnFocus ?? returnFocus ?? (document.activeElement instanceof HTMLElement ? document.activeElement : null) });
}

/** Closes the settings sheet (a link in it that opens a chat). */
export function closeSettings() { if (request) publish(null); }

/**
 * Hosts the settings sheet at the app root, outside the sidebar, so it stays open when the sidebar
 * collapses at narrow widths. The application menu's Settings item (Cmd+, or Ctrl+,) opens it too.
 */
export function SettingsHost(props: Omit<SettingsProps, "section" | "onSection" | "onClosed">) {
  const current = useSyncExternalStore(listener => { listeners.add(listener); return () => listeners.delete(listener); }, () => request);
  useEffect(() => window.desktop.onEvent(event => { if (event.type === "open-settings" && !request) openSettings("general"); }), []);
  if (!current) return null;
  return <SettingsDialog {...props} onLogin={() => { publish(null); props.onLogin(); }} section={current.section} onSection={section => publish({ ...current, section })} onClosed={() => {
    const focus = current.returnFocus;
    publish(null);
    if (focus?.isConnected) focus.focus();
  }} />;
}

/** The settings sheet: a section list on the left and the chosen section on the right. Esc, the close button, or a click outside closes it. */
export function SettingsDialog(props: SettingsProps) {
  const { section, onSection, onClosed, conversations } = props;
  const words = props.words;
  const [advanced, setAdvanced] = useState(readAdvanced);
  const [query, setQuery] = useState("");
  const [anchor, setAnchor] = useState<string | null>(null);
  const labelOf = (id: SettingsSectionId) => words.sections[id as SettingsSection] ?? (sections as Record<string, { label: string }>)[id]?.label ?? props.extraSections?.find(extra => extra.id === id)?.label ?? id;
  const text = useMemo<SheetText>(() => ({ ...englishSheetText, ...words.text }), [words.text]);
  // Every section is drawn once, out of sight, the first time a search is typed: search then finds every
  // title the user can see, not only the rows a section declares (`rows` still covers what loads late).
  const [drawn, setDrawn] = useState<Record<string, string[]> | null>(null);
  const indexing = drawn === null && query.trim().length > 0;
  const index = useRef<HTMLDivElement>(null);
  const rows = builtInRows(text);
  const declared = [...settingsSections.filter((id) => !props.hiddenSections?.includes(id)).map((id) => ({ id: id as SettingsSectionId, label: labelOf(id), rows: rows[id], advanced: false })),
    ...(props.extraSections ?? []).map((extra) => ({ id: extra.id as SettingsSectionId, label: extra.label, rows: extra.rows ?? [], advanced: extra.advanced === true }))];
  const all = declared.map((entry) => ({ ...entry, rows: [...new Set([...entry.rows, ...drawn?.[entry.id] ?? []])] }));
  useEffect(() => {
    if (!indexing) return;
    const timer = setTimeout(() => {
      const node = index.current;
      if (!node) return;
      setDrawn(Object.fromEntries([...node.querySelectorAll<HTMLElement>("[data-index-part]")].map((part) => {
        const id = part.dataset.indexPart!;
        return [id, harvestRows(part, labelOf(id))];
      })));
    }, 400);
    return () => clearTimeout(timer);
  }, [indexing]);
  const pages = settingsPages(all, props.pages);
  const hits = useMemo(() => searchSettings(query, all), [query, all.map((entry) => `${entry.id}:${entry.label}:${entry.rows.join("|")}`).join(",")]);
  // While a search has hits, the page of the first one is shown beside them, its row marked (N12).
  const preview = query.trim() ? hits[0] : undefined;
  const page = pageOf(pages, preview?.id ?? section) ?? pages[0]!;
  // Advanced mode off hides the technical pages, except the one open now.
  const shown = pages.filter((entry) => advanced || !entry.advanced || entry.id === page.id);
  const ids: SettingsSectionId[] = shown.map((entry) => entry.id);
  function choose(hit: Hit) {
    setQuery("");
    setAnchor(hit.row ?? null);
    onSection(hit.id);
  }
  function toggleAdvanced(value: boolean) {
    setAdvanced(value);
    try { localStorage.setItem(ADVANCED_KEY, value ? "on" : "off"); } catch { /* the choice lasts this session */ }
  }
  // A search hit inside a section scrolls to its row and marks it for a moment, once the section has drawn it.
  useEffect(() => {
    if (!anchor) return;
    let tries = 0;
    const find = () => {
      const row = content.current && findRow(content.current, anchor);
      if (!row) return false;
      row.scrollIntoView({ block: "center" });
      row.classList.add("settings-found");
      // Not cleared with the effect: finding the row ends the search, and the mark must still fade.
      setTimeout(() => row.classList.remove("settings-found"), 1600);
      return true;
    };
    const timer = setInterval(() => { if (find() || ++tries > 20) { clearInterval(timer); setAnchor(null); } }, 75);
    return () => clearInterval(timer);
  }, [anchor, section]);
  // The previewed hit's row stays marked while it is the first hit; a section hit shows its part from the top.
  const previewKey = preview ? `${preview.id}\u0000${preview.row ?? ""}` : "";
  useEffect(() => {
    if (!preview) return;
    let marked: HTMLElement | null = null;
    let tries = 0;
    const find = () => {
      const node = content.current;
      if (!node) return false;
      if (!preview.row) {
        const part = preview.id !== page.id ? node.querySelector<HTMLElement>(`#settings-part-${CSS.escape(preview.id)}`) : null;
        if (part) part.scrollIntoView({ block: "start" }); else node.scrollTo({ top: 0 });
        return true;
      }
      marked = findRow(node, preview.row);
      if (!marked) return false;
      marked.scrollIntoView({ block: "center" });
      marked.classList.add("settings-found");
      return true;
    };
    const timer = setInterval(() => { if (find() || ++tries > 20) clearInterval(timer); }, 75);
    return () => { clearInterval(timer); marked?.classList.remove("settings-found"); };
  }, [previewKey]);
  const dialog = useRef<HTMLDialogElement>(null);
  const content = useRef<HTMLDivElement>(null);
  const backdrop = useBackdropClose(() => dialog.current?.close());
  const archivedCount = conversations.filter(thread => thread.archived).length;

  useEffect(() => {
    const node = dialog.current;
    if (!node || node.open) return;
    node.showModal();
    // The open page's tab takes focus for the arrow keys, without a ring: the ring shows once the keyboard moves it.
    node.querySelector<HTMLButtonElement>(`#settings-tab-${CSS.escape(page.id)}`)?.focus({ focusVisible: false } as FocusOptions);
  }, []);
  // A section asked for by id (a link, a search hit) scrolls to its part of the page; a page starts at its top.
  useEffect(() => {
    const part = section !== page.id && page.parts.indexOf(section) > 0 ? content.current?.querySelector<HTMLElement>(`#settings-part-${CSS.escape(section)}`) : null;
    if (part) part.scrollIntoView({ block: "start" }); else content.current?.scrollTo({ top: 0 });
  }, [section]);

  function navigate(event: KeyboardEvent<HTMLDivElement>) {
    const index = ids.indexOf(page.id);
    let next: number;
    switch (event.key) {
      case "ArrowDown": case "ArrowRight": next = (index + 1) % ids.length; break;
      case "ArrowUp": case "ArrowLeft": next = (index + ids.length - 1) % ids.length; break;
      case "Home": next = 0; break;
      case "End": next = ids.length - 1; break;
      default: return;
    }
    event.preventDefault();
    const id = ids[next]!;
    onSection(id);
    event.currentTarget.querySelector<HTMLButtonElement>("#settings-tab-" + CSS.escape(id))?.focus();
  }

  /** Every hit reads "Row / Page": the second line names the page, or its group when the hit is the page itself. */
  function hitPlace(hit: Hit): string {
    const where = pageOf(pages, hit.id);
    const own = hit.row ?? labelOf(hit.id);
    return where && where.label !== own ? where.label : where?.group ?? words.title;
  }
  const label = page.label;
  // Advanced mode is a normal row of General, under its own hint.
  const advancedRow = <SettingsRow title={words.advanced} description={words.advancedHint} controlId="settings-advanced">
    <Switch id="settings-advanced" checked={advanced} onChange={(event) => toggleAdvanced(event.target.checked)} />
  </SettingsRow>;
  // "/" outside a field, or Cmd/Ctrl+F anywhere in the sheet, goes to the settings search.
  const findKey = (event: KeyboardEvent<HTMLDialogElement>) => {
    const target = event.target as HTMLElement;
    const typing = target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName);
    const slash = event.key === "/" && !typing && !event.metaKey && !event.ctrlKey && !event.altKey;
    const find = (event.metaKey || event.ctrlKey) && !event.altKey && !event.shiftKey && event.key.toLowerCase() === "f";
    if (!slash && !find) return;
    event.preventDefault();
    const field = event.currentTarget.querySelector<HTMLInputElement>(".settings-search input");
    field?.focus(); field?.select();
  };
  return <SheetTextContext.Provider value={text}><dialog ref={dialog} className="settings-sheet" aria-labelledby="settings-title" {...backdrop} onKeyDown={findKey}
    // React propagates a nested dialog's close (Manage skills) through the component tree; only this dialog's own close counts.
    onClose={event => { if (event.target === event.currentTarget) onClosed(); }}>
    <nav className="settings-nav" aria-labelledby="settings-title">
      <h2 id="settings-title">{words.title}</h2>
      <div className="settings-search">
        <Search size={14} aria-hidden />
        <input type="search" aria-label={words.search} placeholder={words.search} value={query} spellCheck={false}
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && hits[0]) { event.preventDefault(); choose(hits[0]); }
            if (event.key === "Escape" && query) { event.preventDefault(); event.stopPropagation(); setQuery(""); }
          }} />
        {query && <button type="button" className="icon-button" aria-label={words.clear} onClick={() => setQuery("")}><X size={13} /></button>}
      </div>
      {query.trim() ? <ul className="settings-hits" aria-label={words.search}>
        {hits.length === 0 ? <li className="settings-empty">{words.noMatch(query.trim())}</li>
          : hits.map((hit, index) => <li key={`${hit.id}:${hit.row ?? ""}`}><button type="button" aria-current={index === 0 || undefined} onClick={() => choose(hit)}>
            <span>{hit.row ?? labelOf(hit.id)}</span>
            <small>{[hitPlace(hit), hit.advanced && !advanced ? words.advancedTag : ""].filter(Boolean).join(" · ")}</small>
          </button></li>)}
      </ul> : <div role="tablist" aria-orientation="vertical" aria-label={text.sectionList} onKeyDown={navigate}>
        {shown.map((entry, index) => {
          const id = entry.id;
          const counted = entry.parts.includes("archived") && archivedCount > 0;
          const heading = entry.group && entry.group !== shown[index - 1]?.group ? <p className="settings-nav-heading" role="presentation">{entry.group}</p> : null;
          return <Fragment key={id}>{heading}<button type="button" role="tab" id={"settings-tab-" + id} aria-controls={"settings-panel-" + id} aria-selected={page.id === id}
            tabIndex={page.id === id ? 0 : -1} onClick={() => onSection(id)} aria-describedby={counted ? "settings-archive-count" : undefined}>
            <span>{entry.label}</span>
            {counted && <span id="settings-archive-count" className="settings-nav-count" aria-hidden>{archivedCount}</span>}
          </button></Fragment>;
        })}
      </div>}
    </nav>
    <div className="settings-main">
      <header className="settings-main-header">
        <h3>{label}</h3>
        {page.scope && <p className="settings-scope">{page.scope}</p>}
        <button type="button" className="icon-button ms-auto" aria-label={text.close} title={text.close} onClick={() => dialog.current?.close()}><X size={18} /></button>
      </header>
      <div ref={content} className="settings-content" role="tabpanel" id={"settings-panel-" + page.id} aria-labelledby={"settings-tab-" + page.id}>
        {page.parts.length === 1 ? <SectionBody {...props} section={page.parts[0]!} advanced={advancedRow} />
          : page.parts.map((part) => {
            // A part named like its page (the page's first part, usually) needs no heading of its own.
            const titled = labelOf(part) !== page.label && !page.continues.includes(part);
            return <section key={part} id={"settings-part-" + part} className="settings-part" data-continues={page.continues.includes(part) || undefined} aria-labelledby={titled ? "settings-part-title-" + part : undefined}>
              {titled && <h3 id={"settings-part-title-" + part} className="settings-part-title">{labelOf(part)}</h3>}
              <SectionBody {...props} section={part} advanced={advancedRow} />
            </section>;
          })}
      </div>
    </div>
    {indexing && <div ref={index} hidden aria-hidden className="settings-index">
      {declared.map((entry) => <div key={entry.id} data-index-part={entry.id}><SectionBody {...props} section={entry.id} advanced={advancedRow} /></div>)}
    </div>}
  </dialog></SheetTextContext.Provider>;
}

function SectionBody(props: SettingsProps & { advanced?: ReactNode }) {
  switch (props.section) {
    // Crew lists Commands and browser access on their own page; the classic sheet keeps them under General.
    case "general": return <GeneralSection own={!props.pages} advanced={props.advanced} />;
    case "account": return <AccountSection {...props} />;
    case "connectors": return <ConnectorSettings rows={props.connectors} signedIn={props.connected && !props.signingIn} problem={props.connectorProblem} />;
    case "skills": return <SkillsSection />;
    case "archived": return <ArchiveSection conversations={props.conversations} onAction={props.onAction} />;
    case "about": return <AboutSection />;
    default: return props.extraSections?.find(extra => extra.id === props.section)?.render() ?? null;
  }
}

function GeneralSection({ own, advanced }: { own: boolean; advanced?: ReactNode }) {
  const text = useSheetText();
  return <>
    <SettingsGroup><AppearancePicker />{advanced}</SettingsGroup>
    {own && <SettingsGroup title={text.chrome}><BrowserAccessSetting /></SettingsGroup>}
    {own && <SettingsGroup title={t("security.confine.group")}><ShellConfinementSetting text={{ title: t("security.confine.title"), description: t("security.confine.description"), unavailable: t("security.confine.unavailable"), failed: t("security.confine.failed") }} /></SettingsGroup>}
    {own && <SettingsGroup title={text.keyboard}>
      <SettingsRow title={text.openSettings}>
        <span className="settings-keys"><Kbd keys={shortcutKeys(navigator.platform.startsWith("Mac") ? "⌘," : "Ctrl+,")} /></span>
      </SettingsRow>
    </SettingsGroup>}
  </>;
}
