import { useEffect, useId, useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { ArrowLeft, ChevronRight, Search, X } from "lucide-react";
import type { CrewBot } from "../../../shared.js";
import { APPROVAL_LEVEL_LABELS } from "../../../crew-chat-cards-types.js";
import { useModelName } from "../../components/ModelPicker.js";
import { SaverProvider, useSaver } from "./controls.js";
import { CheckSection } from "./CheckAndChief.js";
import { IdentitySection } from "./IdentityInstructions.js";
import { InstructionsSection, replyStyleLabel } from "./Instructions.js";
import { OverviewSection } from "./Overview.js";
import { ModelSection } from "./ModelSection.js";
import { EveryBotSection, FolderSection, LimitsSection, ManageSection, PermissionsSection, useCrewSettings } from "./OtherSections.js";
import { useT } from "../locales/use-locale.js";
import { isSettingsSection, matchSettings, settingsSections, type SettingsSectionId } from "./sections.js";

/** The short value shown beside a closed section, like the row of a list. */
function useSummaries(bot: CrewBot, defaultLimit: number | null, rules: string | undefined): Partial<Record<SettingsSectionId, string>> {
  const t = useT();
  const name = useModelName();
  const folder = bot.settings.folder;
  return {
    overview: "",
    identity: bot.role,
    instructions: replyStyleLabel(bot.settings.replyStyle),
    model: name(bot.model),
    check: bot.settings.checkWork.enabled ? t("shellui.common.on") : t("shellui.common.off"),
    permissions: APPROVAL_LEVEL_LABELS[bot.settings.approval.level],
    folder: folder.kind === "private" ? t("shellui.settings.summary.private") : folder.path.split("/").filter(Boolean).pop() ?? folder.path,
    limits: bot.settings.threadLimit ? String(bot.settings.threadLimit) : defaultLimit ? t("shellui.settings.summary.defaultLimit", { count: defaultLimit }) : t("shellui.settings.summary.default"),
    "every-bot": rules === undefined ? "" : rules.trim() ? t("shellui.settings.summary.set") : t("shellui.settings.summary.none"),
    manage: bot.paused ? t("shellui.app.paused") : bot.hidden ? t("shellui.settings.summary.hidden") : "",
  };
}

function SectionStatus({ section }: { section: SettingsSectionId }) {
  const t = useT();
  const status = useSaver().status[section];
  const text = status?.state === "saving" ? t("shellui.settings.saving") : status?.state === "saved" ? t("shellui.settings.saved") : "";
  return <span className="crew-settings-status" role="status">{text}</span>;
}

function Panel({ bot, section, close }: { bot: CrewBot; section?: string; close(): void }) {
  const t = useT();
  const [settings, setSettings] = useCrewSettings();
  const defaultLimit = settings?.defaultThreadLimit ?? null;
  const summaries = useSummaries(bot, defaultLimit, settings?.rules);
  // Without a section asked for, the panel opens on the overview.
  const [open, setOpen] = useState<SettingsSectionId>(() => isSettingsSection(section) ? section : "overview");
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const root = useRef<HTMLElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const titleId = useId();
  const listId = useId();
  const searching = query.trim().length > 0;
  const matches = matchSettings(query);
  const shown = searching ? matches : settingsSections.map((entry) => ({ id: entry.id, label: entry.label, rows: [] as string[] }));
  const header = (id: SettingsSectionId) => root.current?.querySelector<HTMLButtonElement>(`[data-section-header="${id}"]`);

  // A section asked for from outside (a menu, the profile) opens and comes into view.
  useLayoutEffect(() => {
    if (!isSettingsSection(section)) return;
    setOpen(section); setQuery("");
    requestAnimationFrame(() => { const button = header(section); button?.scrollIntoView({ block: "nearest" }); button?.focus(); });
  }, [section]);
  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    if (!isSettingsSection(section)) search.current?.focus();
    return () => { if (previous?.isConnected) previous.focus(); };
  }, []);

  function openSection(id: SettingsSectionId, focus = true) {
    setOpen(id); setQuery("");
    requestAnimationFrame(() => { const button = header(id); button?.scrollIntoView({ block: "nearest" }); if (focus) button?.focus(); });
  }
  function searchKey(event: KeyboardEvent<HTMLInputElement>) {
    if (event.nativeEvent.isComposing) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (!searching) { if (event.key === "ArrowDown") header(shown[0]!.id)?.focus(); return; }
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
    // A dialog opened from the panel (the large editor) handles its own Escape.
    if (target.closest("dialog") || !root.current?.contains(target)) return;
    event.preventDefault();
    if (searching) setQuery(""); else close();
  }

  async function chiefChanged() { setSettings(await window.desktop.crew.settings()); }

  const bodies: Record<SettingsSectionId, () => ReactNode> = {
    overview: () => <OverviewSection open={(id) => openSection(id)} close={close} />,
    identity: () => <IdentitySection />,
    instructions: () => <InstructionsSection />,
    model: () => <ModelSection keepWarmDefault={settings?.keepWarm ?? null} />,
    check: () => <CheckSection />,
    permissions: () => <PermissionsSection chiefId={settings ? settings.chiefId : undefined} chiefChanged={chiefChanged} />,
    folder: () => <FolderSection />,
    limits: () => <LimitsSection defaultLimit={defaultLimit} />,
    "every-bot": () => <EveryBotSection settings={settings} saved={setSettings} />,
    manage: () => <ManageSection close={close} />,
  };
  const activeIndex = Math.min(active, matches.length - 1);
  return <aside ref={root} className="crew-settings" aria-labelledby={titleId} onKeyDown={panelKey}>
    <header className="crew-settings-header">
      <button type="button" className="crew-settings-back" onClick={close}><ArrowLeft size={15} aria-hidden="true" />{t("common.back")}</button>
      <h2 id={titleId} title={t("shellui.settings.title", { name: bot.name })}>{t("shellui.settings.title", { name: bot.name })}</h2>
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
            <SectionStatus section={entry.id} />
            {!expanded && summaries[entry.id] && <span className="crew-settings-summary">{summaries[entry.id]}</span>}
            <ChevronRight size={14} aria-hidden="true" className="crew-settings-chevron" />
          </button>
          {expanded && <div id={panelId} className="crew-settings-section-body">{bodies[entry.id]()}</div>}
        </section>;
      })}
    </div>
  </aside>;
}

/**
 * A bot's settings in the right-hand panel. Every field saves on its own as it changes; `section`
 * opens one section. Remounts per bot, so a search or a half-typed field never carries over.
 */
export function BotSettingsPanel({ bot, section, close }: { bot: CrewBot; section?: string; close(): void }) {
  return <SaverProvider key={bot.id} bot={bot}>
    <Panel key={bot.id} bot={bot} section={section} close={close} />
  </SaverProvider>;
}
