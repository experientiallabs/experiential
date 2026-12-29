/** Requests sent over the desktop runner's existing parent IPC channel. */
export type HostBrowserAction =
  | { action: "list_tabs"; offset?: number }
  | { action: "new_tab"; url?: string }
  | { action: "navigate"; url: string }
  | { action: "read" | "back" }
  | { action: "click"; ref: string }
  | { action: "fill"; ref: string; text: string }
  | { action: "press"; ref: string; key: "Enter" | "Tab" | "Escape" | "ArrowDown" | "ArrowUp" | "Space" }
  | { action: "switch_tab"; tab: number };

export function browserAction(value: unknown): HostBrowserAction {
  if (!value || typeof value !== "object") throw new Error("Invalid browser action.");
  const args = value as Record<string, unknown>;
  switch (args.action) {
    case "list_tabs":
      if (args.offset === undefined) return { action: "list_tabs" };
      if (typeof args.offset === "number" && Number.isSafeInteger(args.offset) && args.offset >= 0) return { action: "list_tabs", offset: args.offset };
      throw new Error("Choose a tab list offset of zero or greater.");
    case "new_tab":
    case "navigate": {
      if (args.action === "new_tab" && args.url === undefined) return { action: "new_tab" };
      if (typeof args.url !== "string" || args.url.length > 8192 || !/^https?:\/\//i.test(args.url) || /[\s\\]/.test(args.url)) {
        throw new Error("Choose an HTTP or HTTPS web address.");
      }
      const url = new URL(args.url);
      if (!url.hostname || url.username || url.password) throw new Error("Choose a web address without embedded credentials.");
      return { action: args.action, url: url.href };
    }
    case "read":
    case "back": return { action: args.action };
    case "switch_tab":
      if (typeof args.tab === "number" && Number.isSafeInteger(args.tab) && args.tab > 0) return { action: "switch_tab", tab: args.tab };
      throw new Error("Choose a tab number from the browser snapshot.");
    case "click":
    case "fill":
    case "press": {
      if (typeof args.ref !== "string" || !/^(?:f\d{1,9})?e\d{1,9}$/.test(args.ref)) throw new Error("Choose an element reference from the latest browser snapshot.");
      if (args.action === "click") return { action: "click", ref: args.ref };
      if (args.action === "fill" && typeof args.text === "string" && args.text.length <= 4096) return { action: "fill", ref: args.ref, text: args.text };
      if (args.action === "press" && (args.key === "Enter" || args.key === "Tab" || args.key === "Escape" || args.key === "ArrowDown" || args.key === "ArrowUp" || args.key === "Space")) {
        return { action: "press", ref: args.ref, key: args.key };
      }
      throw new Error("Choose a supported key or up to 4096 characters of text.");
    }
    default: throw new Error("Unknown browser action.");
  }
}
