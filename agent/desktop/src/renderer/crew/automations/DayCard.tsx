/**
 * GP-58: Home's "Your day" card, once a bot has a connected app (O-1: mail and calendar come through
 * the person's own connectors). One click sets up a daily brief when they arrive, or meeting prep each
 * weekday morning, on that bot; each opens on the Automations page to read or change. It goes once
 * both exist, or when closed.
 */
import { useState } from "react";
import { X } from "lucide-react";
import { IconButton } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { act, api, openPage, useAutomations } from "./store.js";

const CLOSED = "crew.automations.dayCard";
const readClosed = () => { try { return localStorage.getItem(CLOSED) === "1"; } catch { return false; } };

export function DayCard({ view }: { view: CrewView }) {
  const t = useT();
  const { snapshot } = useAutomations();
  const [closed, setClosed] = useState(readClosed);
  const [problem, setProblem] = useState("");
  const bot = view.roster.bots.find((entry) => entry.archivedAt === null && (view.state.conversations.find((conversation) => conversation.id === entry.conversationId)?.connectors?.length ?? 0) > 0);
  if (!snapshot || !bot || closed) return null;
  const has = (kind: "arrival" | "prep") => snapshot.automations.some((entry) => entry.chat.kind === "bot" && entry.chat.id === bot.id && (kind === "arrival" ? entry.kind === "arrival" : entry.name === t("automations.day.prepName")));
  if (has("arrival") && has("prep")) return null;
  const chat = { kind: "bot" as const, id: bot.id };
  const timeZone = snapshot.timeZone;
  const create = (draft: Parameters<typeof api.save>[1]) => {
    setProblem("");
    void act(() => api.save(null, { ...draft, chat, timeZone })).then((saved) => openPage({ panel: saved.id, view: "list" }), (error: Error) => setProblem(error.message));
  };
  const close = () => { setClosed(true); try { localStorage.setItem(CLOSED, "1"); } catch { /* the card shows again next time */ } };
  return <div className="crew-home-block" role="region" aria-label={t("automations.day.title")}>
    <div className="crew-home-blockhead"><h2>{t("automations.day.title")}</h2>
      <IconButton className="ms-auto" size={24} label={t("automations.day.close")} icon={<X size={14} />} onClick={close} /></div>
    <ul>
      {!has("arrival") && <li><button type="button" className="crew-home-row" onClick={() => create({ kind: "arrival", name: t("automations.day.briefName"), instructions: t("automations.day.briefDoes"), arrival: { idleHours: 6 } })}>
        <span className="crew-home-row-title">{t("automations.day.brief")}<span> · {bot.name}</span></span></button></li>}
      {!has("prep") && <li><button type="button" className="crew-home-row" onClick={() => create({ kind: "schedule", name: t("automations.day.prepName"), instructions: t("automations.day.prepDoes"), schedule: { kind: "weekdays", time: "08:00" } })}>
        <span className="crew-home-row-title">{t("automations.day.prep")}<span> · {bot.name}</span></span></button></li>}
    </ul>
    {problem && <p role="alert" className="crew-inbox-empty">{problem}</p>}
  </div>;
}
