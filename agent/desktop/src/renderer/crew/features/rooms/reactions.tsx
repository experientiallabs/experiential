import { useCallback, useEffect, useState } from "react";
import { BadgeCheck, CheckCheck, Eye, Flag, HandHeart, MessageCircleQuestion } from "lucide-react";
import { ROOMS_FEATURE, type ReactionMark } from "../../../../crew-rooms.js";
import type { Turn } from "../../../../shared.js";
import { useT } from "../../locales/use-locale.js";
import { turnDecorations } from "../../slots/turns.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { roomsApi } from "./store.js";

const ICONS: Record<ReactionMark, typeof Eye> = { agree: BadgeCheck, done: CheckCheck, seen: Eye, thanks: HandHeart, question: MessageCircleQuestion, important: Flag };

/** One conversation's marks, read again when a bot marks a message there. */
function useReactions(conversationId: string | null): Record<string, Record<string, ReactionMark>> {
  const [marks, setMarks] = useState<Record<string, Record<string, ReactionMark>>>({});
  const load = useCallback(() => { if (conversationId) void roomsApi.reactions(conversationId).then(setMarks, () => setMarks({})); }, [conversationId]);
  useEffect(load, [load]);
  useCrewFeatureEvent(ROOMS_FEATURE, "reactions", (payload) => { if ((payload as { conversationId?: string } | null)?.conversationId === conversationId) load(); });
  return marks;
}

/** A bot's quiet mark on the message it was given (react): a small icon and a word per bot, never an emoji. */
function ReactionMarks({ turn, view }: { turn: Turn; view: CrewView }) {
  const t = useT();
  const marks = useReactions(view.conversationId ?? null)[turn.id];
  if (!marks || !Object.keys(marks).length) return null;
  return <ul className="crew-reactions" aria-label={t("roster.react.label")}>{Object.entries(marks).map(([botId, mark]) => {
    const Icon = ICONS[mark];
    const name = view.roster.bots.find((bot) => bot.id === botId)?.name ?? t("shell.removedBot");
    return <li key={botId} className="crew-reaction" title={t("roster.react.by", { name, mark: t(`roster.react.${mark}`) })}>
      <Icon size={12} aria-hidden /><span>{name}: {t(`roster.react.${mark}`)}</span>
    </li>;
  })}</ul>;
}

turnDecorations.register({ id: "rooms-reactions", order: 70, below: ({ turn, view }) => view.channel ? <ReactionMarks turn={turn} view={view} /> : null });
