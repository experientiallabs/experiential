import { useState, type ReactNode } from "react";

/** The avatar sizes: inline 20, mention 24, message 32, row 36, hero 64. */
export type AvatarSize = 20 | 24 | 32 | 36 | 64;
export type AvatarColor = "green" | "blue" | "violet" | "amber" | "rose" | "slate" | "teal" | "coral" | "cyan" | "pink" | "lime" | "indigo";

/** A name's initial: its first letter, upper case, or "?" for an empty name. */
export function initialOf(name: string): string {
  return ([...name.trim()][0] ?? "?").toLocaleUpperCase();
}

/**
 * The one avatar: always a circle (there is no shape option). A picture when given, and the initial
 * on the color until it loads or if it fails, so it is never a blank disc. `status` adds the corner dot.
 */
export function Avatar({ name, color = "green", size = 32, src, status, children }: {
  name: string; color?: AvatarColor; size?: AvatarSize; src?: string | null; status?: "working" | "waiting" | "queued"; children?: ReactNode;
}) {
  const [failed, setFailed] = useState<string | null>(null);
  const [loaded, setLoaded] = useState<string | null>(null);
  const picture = src && failed !== src ? src : null;
  return <span aria-hidden="true" className="ui-avatar" data-color={color} data-size={size}>
    {children ?? (picture && loaded === picture ? null : initialOf(name))}
    {picture && <img src={picture} alt="" data-loaded={loaded === picture || undefined} onLoad={() => setLoaded(picture)} onError={() => setFailed(picture)} />}
    {status && <span className="ui-avatar-status" data-status={status} />}
  </span>;
}
