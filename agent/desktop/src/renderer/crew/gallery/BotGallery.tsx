import { STARTERS_FEATURE, type StartersApi } from "../../../crew-starters.js";
import { useEffect, useId, useRef, useState, type KeyboardEvent } from "react";
import { Search, X } from "lucide-react";
import { BotAvatar } from "../Avatar.js";
import { crewFeature, useCrewView } from "../view.js";
import { filterTemplates, nextFreeName, templateCategories, type BotTemplate, type TemplateCategory } from "./templates.js";
import { categoryLabel, localTemplates } from "./template-text.js";
import { useT } from "../locales/use-locale.js";

const tabs = ["All", ...templateCategories] as const;
type Tab = typeof tabs[number];

const hostMessage = (error: unknown) => String((error as Error)?.message ?? error).replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** The "Ready-made bots" dialog: pick a template and Add creates the bot and opens it. */
export function BotGallery({ close }: { close(): void }) {
  const t = useT();
  const view = useCrewView();
  const dialog = useRef<HTMLDialogElement>(null);
  const tablist = useRef<HTMLDivElement>(null);
  const [tab, setTab] = useState<Tab>("All");
  const [query, setQuery] = useState("");
  const [adding, setAdding] = useState<string | null>(null);
  const [problem, setProblem] = useState("");
  const titleId = useId();
  const gridId = useId();
  useEffect(() => { dialog.current?.showModal(); }, []);
  const shown = filterTemplates(query, tab as TemplateCategory | "All", localTemplates(), categoryLabel);
  const models = view.state.models;
  const model = models.find((entry) => entry.id === "experiential-large")?.id ?? models[0]?.id ?? "";

  async function add(template: BotTemplate) {
    setProblem(""); setAdding(template.name);
    try {
      const bot = await window.desktop.crew.saveBot(null, {
        name: nextFreeName(template.name, view.roster.bots), role: template.role, personality: template.personality,
        color: template.color, model, settings: { replyStyle: template.replyStyle },
      });
      if (template.asks) await crewFeature<StartersApi>(STARTERS_FEATURE).setStarters(bot.id, template.asks);
      await view.refresh();
      view.select({ kind: "bot", id: bot.id });
      dialog.current?.close();
    } catch (error) {
      setProblem(hostMessage(error));
    } finally { setAdding(null); }
  }
  function tabKey(event: KeyboardEvent<HTMLDivElement>) {
    const index = tabs.indexOf(tab);
    const next = event.key === "ArrowRight" ? index + 1 : event.key === "ArrowLeft" ? index - 1 : event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 : null;
    if (next === null) return;
    event.preventDefault();
    const wrapped = (next + tabs.length) % tabs.length;
    setTab(tabs[wrapped]!);
    tablist.current?.querySelectorAll<HTMLButtonElement>("[role=tab]")[wrapped]?.focus();
  }
  return <dialog ref={dialog} className="crew-gallery" aria-labelledby={titleId} onClose={close}>
    <header className="crew-gallery-header">
      <div className="min-w-0">
        <h2 id={titleId}>{t("shellui.gallery.title")}</h2>
        <p>{t("shellui.gallery.intro")}</p>
      </div>
      <button type="button" className="icon-button" aria-label={t("crew.editor.close")} onClick={() => dialog.current?.close()}><X size={16} /></button>
    </header>
    <div className="crew-gallery-tools">
      <label className="crew-gallery-search">
        <Search size={14} aria-hidden="true" />
        <input type="search" aria-label={t("shellui.gallery.search")} placeholder={t("shellui.common.search")} value={query} autoFocus
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => { if (event.key === "Escape" && query) { event.preventDefault(); setQuery(""); } }} />
      </label>
      <div ref={tablist} role="tablist" aria-label={t("shellui.gallery.categories")} className="crew-gallery-tabs" onKeyDown={tabKey}>
        {tabs.map((entry) => <button key={entry} type="button" role="tab" aria-selected={tab === entry} aria-controls={gridId}
          tabIndex={tab === entry ? 0 : -1} onClick={() => setTab(entry)}>{categoryLabel(entry)}</button>)}
      </div>
    </div>
    {problem && <p role="alert" className="crew-gallery-problem">{problem}</p>}
    <div id={gridId} role="tabpanel" aria-label={t("shellui.gallery.tabLabel", { category: categoryLabel(tab) })} className="crew-gallery-grid">
      {shown.map((template) => <article key={template.name} className="crew-gallery-card" aria-label={template.name}>
        <div className="crew-gallery-card-head">
          <BotAvatar bot={{ name: template.name, color: template.color }} size={32} />
          <div className="min-w-0 flex-1">
            <h3>{template.name}</h3>
            <p className="crew-gallery-role">{template.role} · {categoryLabel(template.category)}</p>
          </div>
          <button type="button" className="crew-gallery-add" aria-label={t("shellui.gallery.addNamed", { name: template.name })} disabled={adding !== null || !model}
            onClick={() => void add(template)}>{adding === template.name ? t("shellui.gallery.adding") : t("shellui.gallery.add")}</button>
        </div>
        <p className="crew-gallery-description">{template.description}</p>
      </article>)}
      {!shown.length && <p className="crew-gallery-empty" role="status">{t("shellui.gallery.noMatch")}</p>}
    </div>
  </dialog>;
}
