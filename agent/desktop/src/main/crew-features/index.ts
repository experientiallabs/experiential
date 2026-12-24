import { appearanceFeature } from "./appearance/index.js";
import { inboxFeature } from "./inbox/index.js";
import { insightsFeature } from "./insights/index.js";
import { shellFeature } from "./shell/index.js";
import { updatesFeature } from "./updates/index.js";
import { skills } from "./skills.js";
import { board } from "./board.js";
import { memory } from "./memory.js";
import { meetings } from "./meetings.js";
import { files } from "./files.js";
import { data } from "./data.js";
import { threads } from "./threads.js";
import type { CrewFeature } from "./types.js";
import { departments } from "./departments.js";
import { rooms } from "./rooms.js";
import { automations } from "./automations.js";
import { workflows } from "./workflows.js";
import { share } from "./share.js";
import { connect } from "./connect.js";
import { botapi } from "./botapi.js";
import { tools } from "./tools.js";
import { assignments } from "./assignments.js";
import { plugins } from "./plugins.js";
import { backup } from "./backup.js";
import { localapps } from "./localapps.js";
import { voice } from "./voice.js";
import { botBrowser } from "./bot-browser.js";
import { computer } from "./computer.js";
import { sandboxDesktop } from "./sandbox-desktop.js";
import { attachments } from "./attachments.js";
import { reportReview } from "./report-review.js";
import { discovery } from "./discovery.js";
import { rows } from "./rows.js";
import { help } from "./help.js";
import { appModels } from "./app-models.js";
import { health } from "./health.js";

/**
 * Every Crew feature's host module, in the order their tools, instructions and hooks apply.
 * Adding a feature is one line here (and one in `renderer/crew/features/index.ts`).
 * See `renderer/crew/EXTENDING.md`.
 */
import { starters } from "./starters.js";
import { cloud } from "./cloud.js";

export const crewFeatures: readonly CrewFeature[] = [
  shellFeature,
  updatesFeature,
  insightsFeature,
  inboxFeature,
  appearanceFeature,
  departments,
  rooms,
  automations,
  workflows,
  share,
  connect,
  botapi,
  tools,
  assignments,
  plugins,
  backup,
  localapps,
  voice,
  skills,
  board,
  memory,
  meetings,
  files,
  attachments,
  data,
  threads,
  computer,
  botBrowser,
  sandboxDesktop,
  starters,
  reportReview,
  discovery,
  rows,
  help,
  appModels,
  health,
  cloud,
];
