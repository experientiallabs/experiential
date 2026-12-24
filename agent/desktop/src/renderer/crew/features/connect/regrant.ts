import type { ConnectorId } from "../../../../shared.js";

/**
 * After a connector the chat went without is signed in again: the bots of that chat (the bot, or a
 * channel's members) that held its ended sign-in use the new one. Other bots keep their choices; an
 * Always allow given to the old sign-in does not carry over (it is asked again).
 */
export async function regrantAfterReconnect(conversationId: string | null, id: ConnectorId): Promise<void> {
  if (!conversationId) return;
  const [roster, state, rows] = await Promise.all([window.desktop.crew.roster(), window.desktop.state(), window.desktop.connectors()]);
  const live = new Set((rows.find((row) => row.id === id)?.accounts ?? []).filter((entry) => !entry.signedOut).map((entry) => entry.connectionId));
  const channel = roster.channels.find((entry) => entry.conversationId === conversationId);
  const bots = roster.bots.filter((bot) => bot.conversationId === conversationId || channel?.memberIds.includes(bot.id) || channel?.leadId === bot.id);
  for (const bot of bots) {
    const chosen = state.conversations.find((entry) => entry.id === bot.conversationId)?.connectors ?? [];
    const stale = (entry: { id: string; connectionId: string }) => entry.id === id && !live.has(entry.connectionId);
    if (!chosen.some(stale)) continue;
    await window.desktop.crew.setConnectors(bot.id, [...chosen.filter((entry) => !stale(entry)).map((entry) => `${entry.id}/${entry.connectionId}`), id]);
  }
}

/** Gives one bot the connector's current sign-in, replacing a sign-in of it that ended. */
export async function grantToBot(botId: string, id: ConnectorId): Promise<void> {
  const [roster, state, rows] = await Promise.all([window.desktop.crew.roster(), window.desktop.state(), window.desktop.connectors()]);
  const bot = roster.bots.find((entry) => entry.id === botId);
  if (!bot) return;
  const live = new Set((rows.find((row) => row.id === id)?.accounts ?? []).filter((entry) => !entry.signedOut).map((entry) => entry.connectionId));
  const chosen = state.conversations.find((entry) => entry.id === bot.conversationId)?.connectors ?? [];
  if (chosen.some((entry) => entry.id === id && live.has(entry.connectionId))) return;
  await window.desktop.crew.setConnectors(bot.id, [...chosen.filter((entry) => entry.id !== id).map((entry) => `${entry.id}/${entry.connectionId}`), id]);
}

/**
 * Connect pressed in a chat (a bot's card or the line under its reply): signs in right there, then
 * lets that bot use it, since the person answered the bot's own ask. An app that needs setting up
 * first (its own sign-in app, or a key) opens its row in Settings instead.
 */
export async function connectInChat(id: ConnectorId, botId: string | null, open: (id: ConnectorId) => void): Promise<"connected" | "settings" | "stopped"> {
  const row = (await window.desktop.connectors()).find((entry) => entry.id === id);
  if (!row || !row.configured || row.custom) { open(id); return "settings"; }
  if (!row.connectionId) await window.desktop.connect(id);
  const after = (await window.desktop.connectors()).find((entry) => entry.id === id);
  if (!after?.connectionId) return "stopped";
  if (botId) await grantToBot(botId, id);
  return "connected";
}
