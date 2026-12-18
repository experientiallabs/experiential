import type { ChatPart } from "./parts.js";

/** What the web part needs from the app. */
export interface WebDeps { openExternal(url: string): Promise<void> }

/** Links and remote images in replies (`WebApi` in crew-chat-web-types.ts). */
export function webPart(_deps: WebDeps): ChatPart {
  return { handlers: {} };
}
