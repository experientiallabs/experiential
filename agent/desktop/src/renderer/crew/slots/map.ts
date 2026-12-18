import type { ReactNode } from "react";
import type { CrewBot } from "../../../shared.js";
import { defineSlot } from "./registry.js";
import type { CrewView } from "./types.js";

/** Something a feature shows on a bot's card on the Team map (its screen, for example), under the name. */
export interface MapCardExtra { id: string; order?: number; render(props: { bot: CrewBot; view: CrewView }): ReactNode }
export const mapCardExtras = defineSlot<MapCardExtra>("map card extra");
