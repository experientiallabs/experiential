/**
 * Cards in a bot's Activity tab (N-1016..N-1020): its automations, what is waiting to happen, its
 * computer and example asks. Each reads its own feature's state; this file only places them.
 */
import { activityCards } from "../../slots/activity-cards.js";
import { AutomationsCard, PendingCard } from "./automations.js";
import { ComputerCard } from "./computer.js";
import { TryAskingCard } from "./try-asking.js";

activityCards.register({ id: "try-asking", order: 10, render: ({ bot, view }) => <TryAskingCard bot={bot} view={view} /> });
activityCards.register({ id: "pending", order: 20, render: ({ bot, view }) => <PendingCard bot={bot} view={view} /> });
activityCards.register({ id: "automations", order: 30, render: ({ bot, view }) => <AutomationsCard bot={bot} view={view} /> });
activityCards.register({ id: "computer", order: 40, render: ({ bot }) => <ComputerCard bot={bot} /> });
