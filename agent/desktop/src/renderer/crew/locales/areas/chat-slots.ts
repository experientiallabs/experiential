/** English text of the chat's feature slots and the features that fill them; merged into `en` (see ../en.ts). */
export const chatSlotsEn = {
  "slots.sidePane.resize": "Resize panel",
  "slots.sidePane.close": "Close panel",
  "slots.chip.remove": "Take {label} out of the message",

  // Message menu, chips, empty states, panes and slash commands of the knowledge features.
  "knowledge.close": "Close",
  "knowledge.cancel": "Cancel",
  "knowledge.empty.threads": "A bot can split big work into threads and report back here.",
  "knowledge.menu.saveTeamMemory": "Save to team memory",
  "knowledge.menu.saveMemory": "Save to {name}'s memory",
  "knowledge.toast.savedTeamMemory": "Saved to {name}'s team memory",
  "knowledge.toast.savedMemory": "Saved to {name}'s memory",
  "knowledge.menu.newWork": "New work...",
  "knowledge.menu.newWorkHint": "Add it to the board for a team",
  "knowledge.menu.saveFile": "Save to Team files",
  "knowledge.toast.savedFile": "Saved {name} to Team files",
  "knowledge.toast.workAdded": "Added \"{title}\" to the board",
  "knowledge.toast.scheduled": "Scheduled for {when}",
  "knowledge.work.title": "New work",
  "knowledge.work.team": "Team",
  "knowledge.work.noTeam": "No team",
  "knowledge.work.owner": "Owner",
  "knowledge.work.nobody": "Nobody yet",
  "knowledge.work.excerpt": "What to do",
  "knowledge.work.excerptHint": "Only this text goes to the card, not the conversation.",
  "knowledge.work.add": "Add to board",
  "knowledge.work.openBoard": "Open board",
  "knowledge.schedule.title": "Schedule a message",
  "knowledge.schedule.message": "Message for {room}",
  "knowledge.schedule.when": "Send at",
  "knowledge.schedule.save": "Schedule",
  "knowledge.schedule.past": "Pick a time in the future.",
  "knowledge.slash.schedule": "Schedule a message for this room",
  "knowledge.slash.scheduleAttachments": "A scheduled message can't carry attachments. Remove them first.",
  "knowledge.slash.workflow": "Run a saved workflow",
  "knowledge.slash.workflowTag": "workflow",
  "knowledge.slash.inputs": "Inputs: {inputs}",
  "knowledge.pane.closePreview": "Close preview",
  "knowledge.pane.loading": "Loading preview...",
  "knowledge.pane.open": "Open in its app",
  "knowledge.pane.reveal": "Show in folder",
  "knowledge.media.fullView": "Full view",
  "knowledge.media.showBeside": "Show beside the chat",
  "knowledge.media.playBeside": "Play beside the chat",
  "knowledge.media.copy": "Copy image",
  "knowledge.media.download": "Download",
  "knowledge.media.zoomHint": "Scroll or double click to zoom",
  "knowledge.media.zoomBack": "Zoom {percent}%: back to fit",
  "knowledge.media.loadVideo": "Load video",
  "knowledge.media.onRequest": "Plays on request",
  "knowledge.media.unplayable": "This can't play here. You can still save a copy.",
  // (end of knowledge)

  // Departments in skills and files.
  // (end of departments)

  // Notices, credits and the meetings calendar.
  // (end of notices)
} as const;
