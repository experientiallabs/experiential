import type { AttachmentRef } from "../../../crew-chat-types.js";

/** What the message box holds for one chat, kept across switching chats and restarts. */
export interface Draft { text: string; attachments: AttachmentRef[]; reply: string | null; goal: boolean }
export const emptyDraft = (): Draft => ({ text: "", attachments: [], reply: null, goal: false });

const PREFIX = "crew-draft:";
const memory = new Map<string, Draft>();

function storage(): Storage | null {
  try { return window.localStorage; } catch { return null; }
}

export function readDraft(key: string): Draft {
  const cached = memory.get(key);
  if (cached) return cached;
  try {
    const saved = JSON.parse(storage()?.getItem(PREFIX + key) ?? "null") as Partial<Draft> | null;
    if (saved && typeof saved.text === "string") {
      const draft: Draft = { text: saved.text, attachments: Array.isArray(saved.attachments) ? saved.attachments : [], reply: typeof saved.reply === "string" ? saved.reply : null, goal: saved.goal === true };
      memory.set(key, draft);
      return draft;
    }
  } catch { /* A damaged draft starts empty. */ }
  return emptyDraft();
}

export function writeDraft(key: string, draft: Draft): void {
  memory.set(key, draft);
  const empty = !draft.text && !draft.attachments.length && !draft.reply && !draft.goal;
  try {
    // Thumbnails stay in memory only; the stored draft keeps the files by staging id.
    if (empty) storage()?.removeItem(PREFIX + key);
    else storage()?.setItem(PREFIX + key, JSON.stringify({ ...draft, attachments: draft.attachments.map(({ thumbnail: _thumbnail, ...ref }) => ref) }));
  } catch { /* Storage full or unavailable: the draft lives for this session. */ }
}
