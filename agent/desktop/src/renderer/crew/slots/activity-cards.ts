import type { ReactNode } from "react";
import type { CrewBot } from "../../../shared.js";
import { defineSlot } from "./registry.js";
import type { CrewView } from "./types.js";

/**
 * A card in a bot's Activity tab, under what it is doing now and what waits for it: its
 * automations, what is waiting to happen, its computer, example asks. A card renders nothing when
 * it has nothing to show. Each card is one section with an h3 heading; no bordered box inside it.
 */
export interface ActivityCard { id: string; order?: number; render(props: { bot: CrewBot; view: CrewView }): ReactNode }

export const activityCards = defineSlot<ActivityCard>("activity card");
