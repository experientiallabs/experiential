// Crew's insights renderer module: run traces, the Insights settings page, limit cards, the chat's usage
// chip and plan ring, and the low-storage notice.
import { t } from "../../locales/use-locale.js";
import { composerAccessories } from "../../slots/composer.js";
import { eventRenderer, messageRenderers } from "../../slots/messages.js";
import { classifyLimit } from "./limit.js";
import { windowNotices } from "../../slots/notices.js";
import { settingsSections } from "../../slots/settings.js";
import type { SettingsSectionEntry } from "../../slots/types.js";
import { UsageRing } from "./ChatUsage.js";
import { InsightsSection } from "./InsightsSection.js";
import { LimitCard } from "./LimitCard.js";
import { StorageNotice } from "./StorageNotice.js";
import { TurnDigest } from "./TurnDigest.js";
import { turnDecorations } from "../../slots/turns.js";

const section = { id: "insights", order: 12, render: (view) => <InsightsSection view={view} /> } as Omit<SettingsSectionEntry, "label">;
// The label is read when drawn, so it follows the window's language.
settingsSections.register(Object.defineProperty(section, "label", { get: () => t("insights.section"), enumerable: true }) as SettingsSectionEntry);
messageRenderers.register(eventRenderer({ id: "insights-limit", event: "error",
  render: ({ event, view, turn }) => event.type === "error" ? <LimitCard event={event} view={view} turn={turn} /> : null,
  replaces: (event) => event.type === "error" && classifyLimit(event) !== null }));
composerAccessories.register({ id: "insights-ring", order: 90, render: ({ view }) => <UsageRing view={view} /> });
windowNotices.register({ id: "insights-storage", order: 20, render: () => <StorageNotice /> });
// "What this turn did" under a finished turn that used several tools, with its trace.
turnDecorations.register({ id: "insights-digest", order: 80, below: ({ turn, running, view }) => <TurnDigest key={`digest-${turn.id}`} turn={turn} running={running} view={view} /> });
