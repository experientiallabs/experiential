import { useState } from "react";
import { Download, LayoutGrid, Plus, Users } from "lucide-react";
import type { CrewChat, DesktopModel } from "../../shared.js";
import { BrandMark } from "../components/BrandMark.js";
import { BotAvatar } from "./Avatar.js";
import { starterBots, starterChannel } from "./starters.js";
import { openShare } from "./features/share/store.js";

/** The first screen of an empty roster: start from a ready-made crew or make a bot from scratch. */
export function CrewEmpty({ models, defaultModel, hasBots, created, failed, newBot }: {
  models: DesktopModel[]; defaultModel: string; hasBots: boolean;
  created: (chat: CrewChat) => void; failed: (problem: string) => void; newBot: () => void;
}) {
  const [working, setWorking] = useState(false);
  async function starterCrew() {
    if (!defaultModel) { failed("Sign in to choose models for your bots."); return; }
    setWorking(true);
    try {
      const bots = [];
      for (const bot of starterBots) bots.push(await window.desktop.crew.saveBot(null, { ...bot, model: defaultModel }));
      const lead = bots.find((bot) => bot.name === starterChannel.lead)!;
      const channel = await window.desktop.crew.saveChannel(null, { name: starterChannel.name, instructions: starterChannel.instructions, leadId: lead.id, memberIds: bots.filter((bot) => bot.id !== lead.id).map((bot) => bot.id) });
      created({ kind: "channel", id: channel.id });
    } catch (error) { failed((error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "")); }
    finally { setWorking(false); }
  }
  return <section className="min-h-0 flex-1 overflow-y-auto px-8 py-12">
    <div className="mx-auto max-w-[640px] pt-[6vh]">
      <BrandMark className="mb-6 h-11 w-11" />
      <h1 className="text-[30px] font-medium tracking-[-0.035em]">{hasBots ? "Pick a bot to chat with" : "Build your crew"}</h1>
      <p className="mb-8 mt-3 text-[15px] leading-7 text-muted">Each bot is an exp-code agent with its own personality, model, skills and connectors. Message a bot like a contact, or start a channel where a lead hands work to the others.</p>
      {!hasBots && <>
        <div className="crew-starters mb-6">{starterBots.map((bot) => <div className="crew-starter" key={bot.name}>
          <div className="flex items-center gap-2.5"><BotAvatar bot={bot} size={30} /><span><strong className="block">{bot.name}</strong><span className="crew-starter-role">{bot.role}</span></span></div>
          <span>{bot.personality}</span>
        </div>)}</div>
        <div className="flex flex-wrap gap-2">
          <button className="button primary" disabled={working || !models.length} onClick={() => void starterCrew()}><Users size={15} />{working ? "Creating..." : "Create this crew"}</button>
          <button className="button" onClick={newBot}><Plus size={15} />New bot</button>
          <button className="button" onClick={() => openShare({ kind: "gallery" })}><LayoutGrid size={15} />Templates</button>
          <button className="button" onClick={() => openShare({ kind: "import" })}><Download size={15} />Import…</button>
        </div>
        <p className="mt-4 text-xs leading-5 text-muted">Bots run on your computer, each in its own folder, and call models through your Experiential gateway. You can edit every bot later.</p>
      </>}
    </div>
  </section>;
}
