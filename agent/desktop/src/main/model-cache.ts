import { createHash } from "node:crypto";
import { mkdir, readFile, rm } from "node:fs/promises";
import { join } from "node:path";
import type { GatewayConfig } from "../../../src/gateway/config.js";
import { clearModelCache, fetchGatewayModels, ListingError, MODEL_CACHE_TTL_MS } from "../../../src/gateway/models.js";
import { tokenPrices } from "../../../src/gateway/token-prices.js";
import type { DesktopModel, PromotionStatus } from "../shared.js";
import { AccountCredits } from "./account-usage.js";
import { fetchPickerModels, pickerModels, retainPickerDetails } from "./model-catalog.js";
import { writeJson } from "./storage.js";

interface Entry {
  gateway: GatewayConfig;
  login?: string;
  path?: string;
  rows?: DesktopModel[];
  status?: PromotionStatus;
  error?: Error;
  disk: Promise<void>;
  first?: Promise<void>;
  pending?: Promise<void>;
  next: number;
}

async function readSnapshot(path: string): Promise<DesktopModel[] | undefined> {
  try {
    const rows: unknown = JSON.parse(await readFile(path, "utf8"));
    if (!Array.isArray(rows) || !rows.every((row) => row && typeof row.id === "string" && row.id.trim())) return;
    return rows.map(({ id, contextWindow, promotion, prices, discountPercent, priceIsUpperBound, vision, tools, reasoning, reasoningEfforts }) => ({
      ...(typeof vision === "boolean" ? { vision } : {}), ...(typeof tools === "boolean" ? { tools } : {}),
      ...(typeof reasoning === "boolean" ? { reasoning } : {}),
      ...(Array.isArray(reasoningEfforts) && reasoningEfforts.every((effort: unknown) => typeof effort === "string") ? { reasoningEfforts } : {}),
      id, contextWindow: Number.isSafeInteger(contextWindow) && contextWindow > 0 ? contextWindow : undefined,
      prices: tokenPrices(prices?.input, prices?.output, prices?.cacheRead, prices?.cacheWrite),
      discountPercent: Number.isFinite(discountPercent) && discountPercent >= 0 && discountPercent <= 100 ? discountPercent : undefined,
      priceIsUpperBound: priceIsUpperBound === true || undefined,
      promotion: typeof promotion === "string" ? promotion : undefined
    }));
  } catch { return undefined; }
}

/** Serve the last catalog for this login while refreshing the callable models and their prices. */
export class DesktopModelCache {
  private current?: Entry;
  private timer?: ReturnType<typeof setTimeout>;
  private writing: Promise<void> = Promise.resolve();
  constructor(private directory: string, private changed: () => void, private credits = new AccountCredits()) {}

  /** The models of the last catalog read, without waiting (empty before the first). */
  get known(): DesktopModel[] { return this.current?.rows ?? []; }

  get promotionStatus(): PromotionStatus {
    return this.current?.status ?? "loading";
  }

  reset(): void {
    clearTimeout(this.timer);
    if (this.current) clearModelCache();
    this.current = undefined;
  }

  async close(): Promise<void> {
    this.reset();
    await this.writing;
  }

  async get(gateway: GatewayConfig, login?: string, force = false): Promise<DesktopModel[]> {
    let entry = this.current;
    if (!entry || entry.login !== login || entry.gateway.apiKey !== gateway.apiKey || entry.gateway.baseUrl !== gateway.baseUrl) {
      this.reset();
      const scope = login && createHash("sha256").update(JSON.stringify([gateway.baseUrl, login])).digest("hex");
      const path = scope ? join(this.directory, "catalog-v1-" + scope + ".json") : undefined;
      const next: Entry = { gateway, login, path, disk: Promise.resolve(), next: 0 };
      if (path) next.disk = readSnapshot(path).then((rows) => { next.rows = rows; });
      this.current = entry = next;
    }
    await entry.disk;
    if (this.current !== entry) return [];
    // An explicit retry supersedes a pending read. Its late reply must not replace the new catalog.
    if (force && entry.pending) {
      this.current = entry = { gateway, login, path: entry.path, disk: entry.disk, rows: entry.rows, status: entry.status, next: 0 };
    }
    if (!entry.pending && (force || Date.now() >= entry.next)) {
      if (force) {
        clearModelCache();
        this.credits.expire();
      }
      this.refresh(entry);
    }
    if (!entry.rows) await entry.first;
    if (this.current !== entry) return [];
    if (!entry.rows && entry.error) throw entry.error;
    return entry.rows ?? [];
  }

  private publish(entry: Entry, rows: DesktopModel[], status = entry.status): void {
    if (entry.status === status && JSON.stringify(entry.rows) === JSON.stringify(rows)) return;
    entry.status = status;
    entry.rows = rows;
    this.changed();
  }

  private persist(entry: Entry): Promise<void> {
    const path = entry.path;
    if (!path) return Promise.resolve();
    const rows = entry.rows;
    this.writing = this.writing.then(async () => {
      if (rows === undefined) { await rm(path, { force: true }); return; }
      await mkdir(this.directory, { recursive: true, mode: 0o700 });
      await writeJson(path, rows);
    }).catch(() => {});
    return this.writing;
  }

  private refresh(entry: Entry): void {
    clearTimeout(this.timer);
    const previous = entry.rows ?? [];
    entry.next = Date.now() + MODEL_CACHE_TTL_MS;
    const listing = fetchGatewayModels(entry.gateway, { ttlMs: 0, onStaleListing(error) { throw error; } });
    entry.first = listing.then((listed) => {
      if (this.current !== entry) return;
      entry.error = undefined;
      this.publish(entry, retainPickerDetails(previous, pickerModels(listed)));
    }, async (error: Error) => {
      if (this.current !== entry) return;
      entry.error = error;
      entry.status = "partial";
      if (error instanceof ListingError && !error.transient) {
        clearModelCache();
        entry.rows = undefined;
        await this.persist(entry);
      }
      this.changed();
    });
    entry.pending = fetchPickerModels(entry.gateway, listing, previous, this.credits).then(async ({ models, status }) => {
      if (this.current !== entry) return;
      this.publish(entry, models, status);
      await this.persist(entry);
    }).catch(() => {}).finally(async () => {
      await entry.first;
      if (this.current !== entry) return;
      entry.pending = undefined;
      const delay = entry.error ? 30_000 : MODEL_CACHE_TTL_MS;
      entry.next = Date.now() + delay;
      this.timer = setTimeout(() => this.refresh(entry), delay);
      this.timer.unref();
    });
  }
}
