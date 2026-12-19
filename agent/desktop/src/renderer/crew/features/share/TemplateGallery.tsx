import { useCallback, useEffect, useMemo, useState } from "react";
import { Download, Search, Trash2 } from "lucide-react";
import type { ShareApi, TemplateCard } from "../../../../main/crew-features/share.js";
import { BotAvatar } from "../../Avatar.js";
import { Button, EmptyState, IconButton } from "../../../ui/index.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { messageOf, Problem } from "./ShareDialog.js";
import { PageShell } from "../../workspace/PageShell.js";
import { openShare } from "./store.js";
import { useT } from "../../locales/use-locale.js";

const api = crewFeature<ShareApi>("share");

function Card({ card, open, remove }: { card: TemplateCard; open: () => void; remove?: () => void }) {
  const t = useT();
  const counts = card.kind === "team" ? `${t("sharing.count.bot", { count: card.bots.length })} · ${t("sharing.count.channel", { count: card.channels.length })}` : card.bots[0]?.role ?? t("sharing.kind.bot");
  return <div className="share-card-wrap">
    <button type="button" className="share-card" onClick={open} aria-label={`${card.name}: ${card.description || counts}`}>
      <span className="share-card-head"><strong>{card.name}</strong><span className="share-card-use" aria-hidden="true">{t("sharing.gallery.use")}</span></span>
      {card.description && <p>{card.description}</p>}
      <span className="share-card-foot">
        <span className="share-faces">{card.bots.slice(0, 5).map((bot) => <BotAvatar key={bot.name} bot={bot} size={20} />)}</span>
        <span className="truncate">{counts}{card.skills ? ` · ${t("sharing.count.skill", { count: card.skills })}` : ""}</span>
      </span>
    </button>
    {remove && <IconButton className="share-card-remove" size={24} label={t("sharing.gallery.removeNamed", { name: card.name })} icon={<Trash2 size={14} />} onClick={remove} />}
  </div>;
}

/** Templates, a Workspace page: bundled teams and bots, and the ones the user saved; choosing a card opens its review. */
export function TemplateGallery({ close, covered = false }: { close: () => void; covered?: boolean }) {
  const t = useT();
  const [cards, setCards] = useState<TemplateCard[] | null>(null);
  const [problem, setProblem] = useState("");
  const [query, setQuery] = useState("");
  const load = useCallback(() => void api.templates().then(setCards, (error) => setProblem(messageOf(error))), []);
  useEffect(load, [load]);
  useCrewFeatureEvent("share", "templates-changed", load);
  async function open(card: TemplateCard) {
    setProblem("");
    try {
      const [candidate] = await api.open({ type: "template", id: card.id });
      if (candidate) openShare({ kind: "review", token: candidate.token, from: "gallery" });
    } catch (error) { setProblem(messageOf(error)); }
  }
  async function remove(card: TemplateCard) {
    try { await api.removeTemplate(card.id); load(); } catch (error) { setProblem(messageOf(error)); }
  }
  const shown = useMemo(() => {
    const words = query.trim().toLowerCase();
    return (cards ?? []).filter((card) => !words || [card.name, card.description, ...card.bots.flatMap((bot) => [bot.name, bot.role])].join(" ").toLowerCase().includes(words));
  }, [cards, query]);
  const groups: { title: string; cards: TemplateCard[] }[] = [
    { title: t("sharing.gallery.yours"), cards: shown.filter((card) => card.source === "saved") },
    { title: t("sharing.gallery.teams"), cards: shown.filter((card) => card.source === "builtin" && card.kind === "team") },
    { title: t("sharing.bots"), cards: shown.filter((card) => card.source === "builtin" && card.kind !== "team") },
  ];
  const tools = <label className="crew-page-search"><Search size={14} aria-hidden="true" className="shrink-0" />
    <input type="search" aria-label={t("sharing.gallery.search")} placeholder={t("sharing.gallery.search")} value={query} onChange={(event) => setQuery(event.target.value)} />
  </label>;
  const actions = <Button size="sm" icon={<Download size={14} />} onClick={() => openShare({ kind: "import" })}>{t("sharing.importAction")}</Button>;
  return <PageShell title={t("sharing.templates")} tools={tools} actions={actions} close={close} layered={covered}>
    {cards === null && !problem && <EmptyState layout="page">{t("sharing.loading")}</EmptyState>}
    {groups.filter((group) => group.cards.length).map((group) => <section key={group.title} aria-label={group.title} className="share-gallery-group">
      <h2 className="crew-page-section">{group.title}</h2>
      <div className="share-gallery">{group.cards.map((card) => <Card key={`${card.source}-${card.id}`} card={card} open={() => void open(card)}
        remove={card.source === "saved" ? () => void remove(card) : undefined} />)}</div>
    </section>)}
    {cards !== null && !shown.length && <EmptyState>{t("sharing.gallery.noMatch", { query: query.trim() })}</EmptyState>}
    <Problem text={problem} />
  </PageShell>;
}
