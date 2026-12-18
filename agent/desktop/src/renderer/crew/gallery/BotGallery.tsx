import { STARTERS_FEATURE, type StartersApi } from "../../../crew-starters.js";
import { useId, useState } from "react";
import { Search } from "lucide-react";
import { Button, Dialog, Segmented } from "../../ui/index.js";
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
  const [tab, setTab] = useState<Tab>("All");
  const [query, setQuery] = useState("");
  const [adding, setAdding] = useState<string | null>(null);
  const [problem, setProblem] = useState("");
  const gridId = useId();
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
      close();
    } catch (error) {
      setProblem(hostMessage(error));
    } finally { setAdding(null); }
  }
  return <Dialog title={t("shellui.gallery.title")} onClose={close} width="wide" className="crew-gallery" closeLabel={t("crew.editor.close")}>
    <div className="crew-gallery-tools">
      <label className="crew-gallery-search">
        <Search size={14} aria-hidden="true" />
        <input type="search" aria-label={t("shellui.gallery.search")} placeholder={t("shellui.common.search")} value={query}
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => { if (event.key === "Escape" && query) { event.preventDefault(); event.stopPropagation(); setQuery(""); } }} />
      </label>
      <Segmented<Tab> label={t("shellui.gallery.categories")} value={tab} onChange={setTab} options={tabs.map((entry) => ({ value: entry, label: categoryLabel(entry) }))} />
    </div>
    {problem && <p role="alert" className="crew-gallery-problem">{problem}</p>}
    <div id={gridId} role="region" aria-label={t("shellui.gallery.tabLabel", { category: categoryLabel(tab) })} className="crew-gallery-grid">
      {shown.map((template) => <article key={template.name} className="crew-gallery-card" aria-label={template.name}>
        <div className="crew-gallery-card-head">
          <BotAvatar bot={{ name: template.name, color: template.color }} size={32} />
          <div className="min-w-0 flex-1">
            <h3>{template.name}</h3>
            <p className="crew-gallery-role">{template.role} · {categoryLabel(template.category)}</p>
          </div>
          <Button size="sm" aria-label={t("shellui.gallery.addNamed", { name: template.name })} disabled={adding !== null || !model}
            onClick={() => void add(template)}>{adding === template.name ? t("shellui.gallery.adding") : t("shellui.gallery.add")}</Button>
        </div>
        <p className="crew-gallery-description">{template.description}</p>
      </article>)}
      {!shown.length && <p className="crew-gallery-empty" role="status">{t("shellui.gallery.noMatch")}</p>}
    </div>
  </Dialog>;
}
