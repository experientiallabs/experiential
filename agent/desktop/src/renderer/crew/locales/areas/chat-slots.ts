/** English text of the chat's feature slots and the features that fill them; merged into `en` (see ../en.ts). */
export const chatSlotsEn = {
  "slots.sidePane.resize": "Resize panel",
  "slots.sidePane.close": "Close panel",
  "slots.chip.remove": "Take {label} out of the message",

  // Message menu, chips, empty states, panes and slash commands of the knowledge features.
  // (end of knowledge)

  // Departments in skills and files.
  // (end of departments)

  // Notices, credits and the meetings calendar.
  "notices.incident.title": "{who} hit a problem",
  "notices.incident.body": "Open Problems to look at to see what happened.",
  "notices.dispatch.short": "Automatic starts wait",
  "notices.dispatch.credits": "Automatic starts wait until you add credits.",
  "notices.dispatch.appCap": "Automatic starts wait: the app's spend limit is reached until {when}.",
  "notices.dispatch.appCapNoDate": "Automatic starts wait: the app's spend limit is reached.",
  "notices.calendar.section": "Meeting calendar",
  "notices.calendar.enable": "Offer notes when a meeting starts",
  "notices.calendar.enableHint": "Checks a connected calendar for meetings with a video link. Nothing is recorded on its own.",
  "notices.calendar.whose": "Calendar of",
  "notices.calendar.chooseBot": "Choose a bot or channel",
  "notices.calendar.source": "Calendar",
  "notices.calendar.chooseSource": "Choose a calendar",
  "notices.calendar.loading": "Looking for calendars...",
  "notices.calendar.noSource": "{name} has no calendar connected. Connect one in its connectors.",
  "notices.calendar.every": "Check every",
  "notices.calendar.minutes": "{count} minutes",
  "notices.calendar.checkNow": "Check now",
  "notices.calendar.checked": "Checked at {when}",
  "notices.calendar.never": "Not checked yet",
  "notices.calendar.title": "Start notes for {meeting}?",
  "notices.calendar.body": "It is starting now. Open Meeting notes to record it.",
  "notices.calendar.untitled": "a meeting",
  "notices.calendar.open": "Open meeting notes",
  "notices.calendar.dismiss": "Dismiss",
  // (end of notices)
} as const;
