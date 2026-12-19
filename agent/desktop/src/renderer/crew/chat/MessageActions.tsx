import { useState, type ReactNode } from "react";
import { Check, Copy, Ellipsis, Eye, Heart, Laugh, PartyPopper, Reply, SmilePlus, SquarePen, ThumbsDown, ThumbsUp } from "lucide-react";
import { Menu, useMenu, type MenuEntry } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";

/** The reactions a message can carry, stored by name and drawn as icons; `label` is a locale key. */
export const REACTION_ICONS: Record<string, { icon: typeof ThumbsUp; label: string }> = {
  yes: { icon: ThumbsUp, label: "chatui.reaction.yes" },
  no: { icon: ThumbsDown, label: "chatui.reaction.no" },
  love: { icon: Heart, label: "chatui.reaction.love" },
  funny: { icon: Laugh, label: "chatui.reaction.funny" },
  celebrate: { icon: PartyPopper, label: "chatui.reaction.celebrate" },
  looking: { icon: Eye, label: "chatui.reaction.looking" },
};

function IconButton({ label, onClick, children, expanded, done }: { label: string; onClick(event: React.MouseEvent<HTMLButtonElement>): void; children: ReactNode; expanded?: boolean; done?: boolean }) {
  return <button type="button" aria-label={label} title={label} aria-expanded={expanded} data-done={done || undefined} onClick={onClick}>{children}</button>;
}

/**
 * The bar that appears beside a message on hover or focus: on a bot's reply, reply, copy, react and
 * "more" (the same menu opens on right click); on the person's own message, copy and edit only.
 */
export function MessageActions({ copy, reply, react, menu, edit, hidden }: {
  copy(): Promise<void>;
  reply?: () => void;
  react?: (reaction: string) => void;
  /** The "more" menu; leave it out for a bar without one (it still opens on right click). */
  menu?: MenuEntry[];
  edit?: () => void;
  hidden?: boolean;
}) {
  const t = useT();
  const [copied, setCopied] = useState<"done" | "failed" | null>(null);
  const more = useMenu();
  const reactions = useMenu();
  if (hidden) return null;
  return <div className="crew-actions" data-open={more.anchor || reactions.anchor ? "" : undefined} role="toolbar" aria-label={t("chatui.actions.label")}>
    {reply && <IconButton label={t("chatui.actions.reply")} onClick={reply}><Reply size={15} /></IconButton>}
    <IconButton label={copied === "done" ? t("chatui.actions.copied") : copied === "failed" ? t("chatui.actions.copyFailed") : t("chatui.actions.copy")} done={copied === "done"} onClick={() => {
      void copy().then(() => setCopied("done"), () => setCopied("failed")).finally(() => setTimeout(() => setCopied(null), 1600));
    }}>{copied === "done" ? <Check size={15} /> : <Copy size={15} />}</IconButton>
    {edit && <IconButton label={t("chatui.message.edit")} onClick={edit}><SquarePen size={15} /></IconButton>}
    {react && <IconButton label={t("chatui.actions.react")} expanded={!!reactions.anchor} onClick={(event) => reactions.toggle(event.currentTarget)}><SmilePlus size={15} /></IconButton>}
    {menu && <IconButton label={t("chatui.actions.more")} expanded={!!more.anchor} onClick={(event) => more.toggle(event.currentTarget)}><Ellipsis size={15} /></IconButton>}
    {more.anchor && menu && <Menu label={t("chatui.actions.label")} anchor={more.anchor} close={more.close} entries={menu} />}
    {reactions.anchor && react && <Menu label={t("chatui.actions.react")} anchor={reactions.anchor} close={reactions.close}
      entries={Object.entries(REACTION_ICONS).map(([id, { icon: Icon, label }]) => ({ id, label: t(label), icon: <Icon size={15} />, run: () => react(id) }))} />}
  </div>;
}

/** Reaction chips under a message; clicking one takes the reaction back. */
export function Reactions({ reactions, toggle }: { reactions: string[]; toggle(reaction: string): void }) {
  const t = useT();
  if (!reactions.length) return null;
  return <div className="crew-reactions">
    {reactions.map((reaction) => {
      const entry = REACTION_ICONS[reaction];
      if (!entry) return null;
      const Icon = entry.icon;
      return <button key={reaction} type="button" aria-label={t("chatui.reaction.remove", { reaction: t(entry.label) })} title={t("chatui.reaction.yours", { reaction: t(entry.label) })} onClick={() => toggle(reaction)}><Icon size={13} /></button>;
    })}
  </div>;
}
