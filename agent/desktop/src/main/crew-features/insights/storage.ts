import { lstat, readdir, statfs } from "node:fs/promises";
import { join } from "node:path";

/** Where the disk under Crew's data stands. */
export interface StorageStatus {
  freeBytes: number;
  totalBytes: number;
  /** Bytes in the app's data folder (conversations, Crew's files), counted up to `MAX_ENTRIES` entries. */
  dataBytes: number;
  /** True when the count stopped early, so `dataBytes` is a lower bound. */
  partial: boolean;
  /** Free space is below 2 GB, or below 5% of a disk with under 20 GB left. */
  low: boolean;
}

export const LOW_FREE_BYTES = 2 * 1024 ** 3;
export const LOW_FREE_SHARE = 0.05;
/** Above this much free space a big disk is never called almost full, whatever its share (96 GB on a 2 TB disk is plenty). */
export const ROOMY_FREE_BYTES = 20 * 1024 ** 3;
const MAX_ENTRIES = 200_000;

/** The file system calls the check makes, so tests can stand in for the disk. */
export interface StorageFs {
  statfs(path: string): Promise<{ bavail: number; blocks: number; bsize: number }>;
  lstat(path: string): Promise<{ isDirectory(): boolean; isFile(): boolean; size: number }>;
  readdir(path: string): Promise<string[]>;
}
export const nodeStorageFs: StorageFs = { statfs: (path) => statfs(path), lstat: (path) => lstat(path), readdir: (path) => readdir(path) };

/** Whether free space counts as low: under 2 GB, or under 5% of the disk while under 20 GB are left. */
export function isLow(freeBytes: number, totalBytes: number): boolean {
  return freeBytes < LOW_FREE_BYTES || (freeBytes < ROOMY_FREE_BYTES && totalBytes > 0 && freeBytes / totalBytes < LOW_FREE_SHARE);
}

/** Adds up the sizes of the files under `root`, never following links, and stops after `limit` entries. */
export async function folderSize(root: string, fs: StorageFs, limit = MAX_ENTRIES): Promise<{ bytes: number; partial: boolean }> {
  let bytes = 0, seen = 0;
  const pending = [root];
  while (pending.length) {
    const path = pending.pop()!;
    let info;
    try { info = await fs.lstat(path); } catch { continue; }
    if (++seen > limit) return { bytes, partial: true };
    if (info.isFile()) bytes += info.size;
    else if (info.isDirectory()) {
      try { for (const name of await fs.readdir(path)) pending.push(join(path, name)); } catch { /* unreadable: skip */ }
    }
  }
  return { bytes, partial: false };
}

/**
 * Reads the free space of the disk holding `dataRoot` and the size of the folder. `freeOverride` (from
 * `EXP_CODE_DESKTOP_STORAGE_FREE_BYTES`, for tests and screenshots) replaces the free space the disk reports.
 */
export async function readStorage(dataRoot: string, fs: StorageFs = nodeStorageFs, freeOverride?: number): Promise<StorageStatus> {
  const disk = await fs.statfs(dataRoot);
  const totalBytes = disk.blocks * disk.bsize;
  const freeBytes = freeOverride !== undefined && Number.isFinite(freeOverride) && freeOverride >= 0 ? freeOverride : disk.bavail * disk.bsize;
  const size = await folderSize(dataRoot, fs);
  return { freeBytes, totalBytes, dataBytes: size.bytes, partial: size.partial, low: isLow(freeBytes, totalBytes) };
}
