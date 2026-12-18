/** English text of the chat's feature slots and the features that fill them; merged into `en` (see ../en.ts). */
export const chatSlotsEn = {
  "slots.sidePane.resize": "Resize panel",
  "slots.sidePane.close": "Close panel",
  "slots.chip.remove": "Take {label} out of the message",

  // Message menu, chips, empty states, panes and slash commands of the knowledge features.
  // (end of knowledge)

  // Departments in skills and files.
  "depts.files.scope": "Files scope",
  "depts.files.scopeAll": "All Organization",
  "depts.files.empty": "No files in {department} yet",
  "depts.finder.group": "Departments",
  "depts.finder.row": "{department}, skills: {count}",
  "depts.finder.noBots": "No bots yet",
  "depts.finder.aBot": "A bot",
  "depts.finder.moved": "Moved {bot} to {department}.",
  "depts.finder.released": "Took {bot} out of its department.",
  "depts.finder.granted": "{department} now has {skill}.",
  "depts.finder.grantedMany": "Skills given to {department}: {count}.",
  "depts.picker.title": "Departments",
  "depts.picker.hint": "Every bot in these departments gets it, and no other bot.",
  "depts.picker.none": "Every bot has it. Add a department to give it only to that department's bots.",
  "depts.picker.remove": "Take {department} off",
  "depts.picker.add": "Add a department",
  "depts.share.title": "Share learned skills with the department",
  "depts.share.detail": "When you enable a skill a bot learned, the bots of its department can get it too.",
  "depts.share.off": "Off",
  "depts.share.ask": "Ask",
  "depts.share.auto": "Automatic",
  "depts.share.offerTitle": "Share {skill} with {department}?",
  "depts.share.offerDetail": "It moves to the library and every bot in {department} gets it. Conversations already under way are told about it once.",
  "depts.share.offerAction": "Share",
  // (end of departments)

  // Notices, credits and the meetings calendar.
  // (end of notices)
} as const;
