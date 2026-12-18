/**
 * The knowledge features' entries in the chat's slots: message menu items (save to memory, new work,
 * save to Team files), the file comment chip, the room's empty line, the panes beside the chat
 * (a team file, a picture or clip), and the "/" commands (saved workflows, /schedule in rooms).
 */
import { t } from "../../locales/use-locale.js";
import { emptyStates } from "../../slots/empty.js";
import { overlays } from "../../slots/overlays.js";
import { KnowledgeDialogs } from "./forms.js";
import "./chips.js";
import "./menu.js";
import "./panes.js";
import "./slash.js";

emptyStates.register({ id: "rooms-threads", appliesTo: ["channel"],
  render: () => <p className="mx-auto mt-3 max-w-[560px] text-center text-[12px] leading-5 text-muted">{t("knowledge.empty.threads")}</p> });
overlays.register({ id: "knowledge-dialogs", render: (view) => <KnowledgeDialogs key="knowledge-dialogs" view={view} /> });
