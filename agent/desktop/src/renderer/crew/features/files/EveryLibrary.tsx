import type { CrewBot } from "../../../../shared.js";
import { Button, Dialog } from "../../../ui/index.js";
import { BotAvatar } from "../../Avatar.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { closeEveryLibrary, useEveryLibraryOpen } from "./every-library-state.js";
import { BotLibraryLists, useBotLibrary } from "./Library.js";

function BotSection({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const library = useBotLibrary(bot, view);
  return <section className="files-every-bot" aria-label={bot.name}>
    <h3 className="files-every-name"><BotAvatar bot={bot} size={20} />{bot.name}</h3>
    <BotLibraryLists bot={bot} view={view} library={library} opened={closeEveryLibrary} />
  </section>;
}

/** Every bot's library at once: each active bot's pages, apps and files, one section per bot; a row opens like it does in the bot's own Library. */
export function EveryLibraryDialog({ view }: { view: CrewView }) {
  const t = useT();
  const open = useEveryLibraryOpen();
  if (!open) return null;
  const bots = view.roster.bots.filter((bot) => bot.archivedAt === null);
  return <Dialog title={t("shell2.library.every")} width="wide" onClose={closeEveryLibrary} closeLabel={t("crew.editor.close")}
    footer={<Button variant="primary" onClick={closeEveryLibrary}>{t("shell2.palette.done")}</Button>}>
    <div className="files-every">{bots.map((bot) => <BotSection key={bot.id} bot={bot} view={view} />)}</div>
  </Dialog>;
}
