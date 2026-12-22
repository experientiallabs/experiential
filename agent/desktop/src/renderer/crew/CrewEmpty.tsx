import { useState } from "react";
import { ChevronDown, Download, LayoutGrid, Plus, Users } from "lucide-react";
import type { CrewChat, DesktopModel } from "../../shared.js";
import { BrandMark } from "../components/BrandMark.js";
import { BotAvatar } from "./Avatar.js";
import { starterBots, starterChannel } from "./starters.js";
import { useT } from "./locales/use-locale.js";
import { openShare } from "./features/share/store.js";
import { Button, Menu, useMenu } from "../ui/index.js";

/** One short line per starter bot; the full personality is in its settings after creation. */
const starterLine: Record<string, string> = { nova: "ui.starterNova", orin: "ui.starterOrin", wren: "ui.starterWren" };

/** The first screen of an empty roster: start from a ready-made crew or make a bot from scratch. */
export function CrewEmpty({ models, defaultModel, hasBots, starting, created, failed, newBot }: {
  models: DesktopModel[]; defaultModel: string; hasBots: boolean;
  /** The crew is about to be made: from here on, the person going elsewhere keeps them there. */
  starting?: () => void;
  created: (chat: CrewChat) => void; failed: (problem: string) => void; newBot: () => void;
}) {
  const t = useT();
  const [working, setWorking] = useState(false);
  const other = useMenu();
  async function starterCrew() {
    if (!defaultModel) { failed(t("crew.empty.signInForModels")); return; }
    setWorking(true);
    starting?.();
    try {
      const bots = [];
      for (const bot of starterBots) bots.push(await window.desktop.crew.saveBot(null, { ...bot, model: defaultModel }));
      const lead = bots.find((bot) => bot.name === starterChannel.lead)!;
      const channel = await window.desktop.crew.saveChannel(null, { name: starterChannel.name, instructions: starterChannel.instructions, leadId: lead.id, memberIds: bots.filter((bot) => bot.id !== lead.id).map((bot) => bot.id) });
      // The crew is made in the background: `created` keeps a page the person opened meanwhile (CrewApp).
      created({ kind: "channel", id: channel.id });
    } catch (error) { failed((error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "")); }
    finally { setWorking(false); }
  }
  return <section className="min-h-0 flex-1 overflow-y-auto px-8 py-12">
    <div className="mx-auto max-w-[560px] pt-[6vh]">
      <BrandMark className="mb-4 h-8 w-8" />
      <h1 className="text-title font-semibold tracking-[-0.02em]">{hasBots ? t("crew.empty.pickBot") : t("crew.empty.buildCrew")}</h1>
      <p className="mb-6 mt-1 text-body text-muted">{t("crew.empty.intro")}</p>
      {!hasBots && <>
        <ul className="crew-starters mb-6">{starterBots.map((bot) => <li className="crew-starter" key={bot.name}>
          <BotAvatar bot={bot} size={32} />
          <span className="min-w-0"><strong>{bot.name}</strong><span className="crew-starter-role">{bot.role}</span>
            {starterLine[bot.name.toLowerCase()] && <span className="crew-starter-line">{t(starterLine[bot.name.toLowerCase()]!)}</span>}</span>
        </li>)}</ul>
        <div className="flex flex-wrap gap-2">
          <Button variant="primary" icon={<Users size={15} />} disabled={working || !models.length} onClick={() => void starterCrew()}>{working ? t("crew.empty.creating") : t("crew.empty.createCrew")}</Button>
          <Button aria-haspopup="menu" aria-expanded={!!other.anchor} onClick={(event) => other.toggle(event.currentTarget)}>{t("ui.otherWays")}<ChevronDown size={14} aria-hidden="true" /></Button>
        </div>
        {other.anchor && <Menu label={t("ui.otherWays")} anchor={other.anchor} close={other.close} entries={[
          { id: "new-bot", label: t("crew.sidebar.newBot"), icon: <Plus size={15} />, run: newBot },
          { id: "templates", label: t("shellui.empty.templates"), icon: <LayoutGrid size={15} />, run: () => openShare({ kind: "gallery" }) },
          { id: "import", label: t("shellui.empty.import"), icon: <Download size={15} />, run: () => openShare({ kind: "import" }) },
        ]} />}
      </>}
    </div>
  </section>;
}
