/**
 * Attachments: the files a finished bot reply names (pictures, clips, sounds, files, folders of
 * the chat's folder) as a gallery under the reply. The host (`main/crew-features/attachments.ts`)
 * resolves each path inside that conversation's folder only.
 */
import { turnDecorations } from "../../slots/turns.js";
import { AttachmentGallery } from "./Gallery.js";

turnDecorations.register({ id: "attachments", order: 60,
  below: ({ turn, running, view }) => <AttachmentGallery key={`attachments-${turn.id}`} turn={turn} running={running} view={view} /> });
