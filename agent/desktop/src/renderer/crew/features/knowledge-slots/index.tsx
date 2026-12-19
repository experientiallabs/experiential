/**
 * The knowledge features' entries in the chat's slots: message menu items (save to memory, new work,
 * save to Team files), the file comment chip, the panes beside the chat
 * (a team file, a picture or clip), and the "/" commands (saved workflows, /schedule in rooms).
 */
import { overlays } from "../../slots/overlays.js";
import { KnowledgeDialogs } from "./forms.js";
import "./chips.js";
import "./menu.js";
import "./panes.js";
import "./slash.js";

overlays.register({ id: "knowledge-dialogs", render: (view) => <KnowledgeDialogs key="knowledge-dialogs" view={view} /> });
