import { useEffect, useState } from "react";
import { ArrowUpRight, Square } from "lucide-react";
import type { LocalApp } from "../../../main/crew/computer/api.js";
import { useT } from "../locales/use-locale.js";
import { computerApi } from "./state.js";

/** Servers the bot's shell started that still listen here (a dev server, a preview): open or stop each. */
export function LocalApps({ botId, report }: { botId: string; report: (problem: string) => void }) {
  const t = useT();
  const [apps, setApps] = useState<LocalApp[]>([]);
  useEffect(() => {
    let live = true;
    const load = () => void computerApi.localApps(botId).then((list) => { if (live) setApps(list); }, () => {});
    load();
    const timer = setInterval(load, 5000);
    return () => { live = false; clearInterval(timer); };
  }, [botId]);
  if (!apps.length) return null;
  return <section aria-label={t("browser.screen.apps.title")}>
    <h3>{t("browser.screen.apps.title")}</h3>
    <ul className="screen-routines">{apps.map((app) => <li className="screen-routine" key={app.group}>
      <span className="min-w-0 flex-1"><span className="block font-mono text-[12px]">{`localhost:${app.ports.join(", ")}`}</span><span className="block truncate text-[11px] text-muted" title={app.command}>{app.command}</span></span>
      <button type="button" className="button" aria-label={t("browser.screen.apps.openPort", { port: String(app.ports[0]) })} onClick={() => void computerApi.openLocalApp(app.url).catch((error: Error) => report(error.message))}>{t("browser.screen.apps.open")}<ArrowUpRight size={12} aria-hidden /></button>
      <button type="button" className="icon-button" aria-label={t("browser.screen.apps.stopPort", { port: String(app.ports[0]) })} title={t("browser.screen.apps.stop")}
        onClick={() => void computerApi.stopLocalApp(botId, app.group).then(setApps, (error: Error) => report(error.message))}><Square size={12} /></button>
    </li>)}</ul>
  </section>;
}
