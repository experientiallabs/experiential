import type { CrewBot, Turn } from "../../../../shared.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { openFileBeside } from "../knowledge-slots/panes.js";
import { baseName } from "./format.js";

/** Files the open chat's turns wrote or edited, newest first, once each. */
export function changedPaths(turns: readonly Turn[]): string[] {
  const seen: string[] = [];
  for (const turn of [...turns].reverse()) {
    const events = turn.events.filter((event) => event.type === "tool_start" && (event.name === "write" || event.name === "edit"));
    for (const event of events.reverse()) {
      const path = event.type === "tool_start" ? event.args?.path : undefined;
      if (typeof path === "string" && path && !seen.includes(path)) seen.push(path);
    }
  }
  return seen;
}

/** "Changed in this chat": the files this bot made or changed in the chat that is open, for its Library. */
export function ChangedHere({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const conversationId = view.conversationId;
  if (!conversationId || view.bot?.id !== bot.id || view.channel) return null;
  const paths = changedPaths(view.turns).slice(0, 20);
  return <section className="files-lib-group" aria-label={t("files.changedHere.title")}>
    <h4>{t("files.changedHere.title")}</h4>
    {paths.length ? paths.map((path) => <button key={path} type="button" className="files-lib-row" title={path}
      onClick={() => openFileBeside(conversationId, { root: `bot:${bot.id}`, path })}>
      <span className="truncate">{baseName(path)}</span>
    </button>) : <p className="files-meta">{t("files.changedHere.empty", { name: bot.name })}</p>}
  </section>;
}
