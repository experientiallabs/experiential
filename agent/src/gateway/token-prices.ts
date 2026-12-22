/** Published standard rates in nano-USD per million tokens. Absent rates are unknown. */
export interface TokenPrices {
  input?: number;
  output?: number;
  cacheRead?: number;
  cacheWrite?: number;
}

export const NANO_PER_USD = 1_000_000_000;

export function tokenPrices(input: unknown, output: unknown, cacheRead: unknown, cacheWrite: unknown): TokenPrices | undefined {
  const prices: TokenPrices = {};
  for (const [key, value] of [["input", input], ["output", output], ["cacheRead", cacheRead], ["cacheWrite", cacheWrite]] as const) {
    if (typeof value === "number" && Number.isFinite(value) && value >= 0) prices[key] = value;
  }
  return Object.keys(prices).length ? prices : undefined;
}

/** Read the pricing object attached to a callable gateway model. */
export function listedTokenPrices(value: unknown): TokenPrices | undefined {
  if (!value || typeof value !== "object") return undefined;
  const row = value as Record<string, unknown>;
  return tokenPrices(row.input_nano_usd_per_million_tokens, row.output_nano_usd_per_million_tokens,
    row.cached_input_nano_usd_per_million_tokens, row.cache_creation_input_nano_usd_per_million_tokens);
}
