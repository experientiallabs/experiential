import { useEffect, useState } from "react";
import type { CrewBot, Turn } from "../../../../shared.js";
import type { FilesActivity, FilesApi } from "../../../../main/crew-features/files-types.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { openFileBeside } from "../knowledge-slots/panes.js";
import { baseName } from "./format.js";

const api = crewFeature<FilesApi>("files");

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

/**
 * The paths of one conversation in the Files activity log (newest first): what its runs created or
 * changed by any means, a shell command included, which the write and edit calls alone miss.
 */
export function loggedPaths(activity: readonly FilesActivity[], conversationId: string): string[] {
  const seen: string[] = [];
  for (const entry of [...activity].sort((a, b) => b.at - a.at)) {
    if (entry.conversationId !== conversationId || (entry.action !== "created" && entry.action !== "changed")) continue;
    if (!seen.includes(entry.path)) seen.push(entry.path);
  }
  return seen;
}

/** "Changed in this chat": the files this bot made or changed in the chat that is open, for its Library. */
export function ChangedHere({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const conversationId = view.conversationId;
  const [logged, setLogged] = useState<string[]>([]);
  const mine = !!conversationId && view.bot?.id === bot.id && !view.channel;
  const load = () => { if (mine) void api.activity(`bot:${bot.id}`).then((entries) => setLogged(loggedPaths(entries, conversationId!)), () => setLogged([])); };
  useEffect(load, [mine, bot.id, conversationId, view.turns.length]);
  useCrewFeatureEvent("files", "changed", load);
  if (!mine) return null;
  const tools = changedPaths(view.turns).map((path) => path.replace(/^\.\//, ""));
  const paths = [...new Set([...tools, ...logged])].slice(0, 20);
  return <section className="files-lib-group" aria-label={t("files.changedHere.title")}>
    <h4>{t("files.changedHere.title")}</h4>
    {paths.length ? paths.map((path) => <button key={path} type="button" className="files-lib-row" title={path}
      onClick={() => openFileBeside(conversationId!, { root: `bot:${bot.id}`, path })}>
      <span className="truncate">{baseName(path)}</span>
    </button>) : <p className="files-meta">{t("files.changedHere.empty", { name: bot.name })}</p>}
  </section>;
}
