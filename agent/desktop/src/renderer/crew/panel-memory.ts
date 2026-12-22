/** The right panel's tab each bot or channel had open last, on this device, so opening it again shows the same page. */
const KEY = "crew-panel-tabs";
const LIMIT = 200;
function read(): Record<string, string> {
  try { const saved = JSON.parse(localStorage.getItem(KEY) ?? "{}") as unknown; return saved && typeof saved === "object" ? saved as Record<string, string> : {}; }
  catch { return {}; }
}
export function rememberedTab(chatKey: string): string | null {
  const tab = read()[chatKey];
  return typeof tab === "string" ? tab : null;
}
export function rememberTab(chatKey: string, tab: string): void {
  const saved = read();
  delete saved[chatKey];
  saved[chatKey] = tab;
  const keys = Object.keys(saved);
  for (const key of keys.slice(0, Math.max(0, keys.length - LIMIT))) delete saved[key];
  try { localStorage.setItem(KEY, JSON.stringify(saved)); } catch { /* Kept for this session only. */ }
}
