import { lstat, realpath } from "node:fs/promises";
import { homedir } from "node:os";
import { isAbsolute, relative, resolve, sep } from "node:path";

/**
 * Paths a chat names that lie outside its working folder: where they really are (links followed),
 * and whether they may hold keys, credentials or a browser's saved data, which are never opened,
 * shown or copied from here.
 */

/** Folders whose files are secrets or a browser's profile, matched on any part of the real path. */
const SENSITIVE_FOLDERS = [
  ".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".password-store", ".1password", "keychains",
  ".mozilla", "google-chrome", "bravesoftware",
];
/** Folders of a browser's data under Application Support or .config, matched as a pair of parts. */
const BROWSER_PARENTS = new Set(["google", "chrome", "chromium", "bravesoftware", "microsoft edge", "firefox", "mozilla", "vivaldi", "arc", "opera software", "com.operasoftware.opera"]);
/** File names that are keys, credentials or a browser's saved logins and cookies. */
const SENSITIVE_NAMES = /^(id_(rsa|dsa|ecdsa|ed25519)(_sk)?(\.pub)?|authorized_keys|known_hosts|\.netrc|_netrc|\.npmrc|\.pypirc|\.git-credentials|\.pgpass|\.env(\..+)?|credentials(\.json)?|secrets?\.(json|ya?ml|toml)|login data|cookies|web data|key3\.db|key4\.db|logins\.json|cookies\.sqlite|.*\.(pem|key|p12|pfx|keychain|keychain-db|kdbx|gpg|asc|ovpn))$/i;

/** True when `path` may hold a key, a credential or a browser profile's data. */
export function isSensitivePath(path: string): boolean {
  const parts = path.split(/[\\/]+/).filter(Boolean).map((part) => part.toLowerCase());
  if (parts.some((part) => SENSITIVE_FOLDERS.includes(part))) return true;
  if (SENSITIVE_NAMES.test(parts.at(-1) ?? "")) return true;
  // A browser's data folder: ~/Library/Application Support/<Browser>/..., ~/.config/<browser>/...
  for (let index = 0; index + 1 < parts.length; index += 1) {
    if ((parts[index] === "application support" || parts[index] === ".config") && BROWSER_PARENTS.has(parts[index + 1]!)) return true;
    if (parts[index] === "library" && (parts[index + 1] === "safari" || parts[index + 1] === "cookies")) return true;
  }
  return false;
}

/** `value` as a full path: `~/` is the home folder, a relative path starts at `dir`. */
export function expandPath(value: string, dir: string): string {
  if (value === "~" || value.startsWith("~/")) return resolve(homedir(), value.slice(2));
  return isAbsolute(value) ? resolve(value) : resolve(dir, value);
}

/** Where a named path really is, with whether it is inside `dir` and refused. */
export async function locate(value: string, dir: string): Promise<{ path: string; inside: string | null; exists: boolean; refused: boolean }> {
  const expanded = expandPath(value, dir);
  const real = await realpath(expanded).catch(() => null);
  const target = real ?? expanded;
  const base = await realpath(dir).catch(() => resolve(dir));
  const rel = relative(base, target);
  const inside = rel && !rel.startsWith(`..${sep}`) && rel !== ".." && !isAbsolute(rel) ? rel.split(sep).join("/") : null;
  const info = real ? await lstat(real).catch(() => null) : null;
  return { path: target, inside, exists: !!info?.isFile(), refused: isSensitivePath(expanded) || isSensitivePath(target) };
}
