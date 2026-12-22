import type { DesktopModel } from "../../shared.js";

/**
 * The model a bot gets here for the model another tool named. An exact id we serve wins; then the same
 * model family (a Claude tier, a GPT, Gemini, ...) by the newest-looking id the catalog lists; a tier
 * alias (opus, sonnet, haiku, inherit) maps to our matching size; anything else takes the default
 * model (experiential-large when listed, else the first).
 */
const TIERS: Record<string, string> = { opus: "experiential-large", sonnet: "experiential-medium", haiku: "experiential-small" };
const FAMILIES = [/claude-(?:\d[\w.-]*-)?(opus|sonnet|haiku)/, /\b(gpt-\d[\w.]*)/, /\b(o\d)(?:-|$)/, /\b(gemini-\d[\w.]*-(?:pro|flash))/, /\b(deepseek-[a-z]+)/, /\b(qwen[\d.]*)/, /\b(kimi|glm|minimax)/];

export function defaultModel(models: readonly DesktopModel[]): string {
  return models.find((model) => model.id === "experiential-large")?.id ?? models[0]?.id ?? "";
}

export function mapModel(named: string | undefined, models: readonly DesktopModel[]): string {
  const fallback = defaultModel(models);
  if (!named) return fallback;
  const raw = named.trim().toLowerCase().replace(/^[\w-]+\//, "").replace(/\[.*\]$/, "");
  if (!raw || raw === "inherit" || raw === "default") return fallback;
  const ids = models.map((model) => model.id);
  const exact = ids.find((id) => id.toLowerCase() === raw);
  if (exact) return exact;
  if (TIERS[raw] && ids.includes(TIERS[raw]!)) return TIERS[raw]!;
  for (const family of FAMILIES) {
    const key = family.exec(raw)?.[1];
    if (!key) continue;
    const match = ids.filter((id) => id.toLowerCase().includes(key)).sort().at(-1);
    if (match) return match;
    if (TIERS[key] && ids.includes(TIERS[key]!)) return TIERS[key]!;
  }
  return fallback;
}
