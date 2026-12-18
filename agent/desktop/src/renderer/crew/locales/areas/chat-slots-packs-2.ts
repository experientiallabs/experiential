import type { ChatSlotsPack } from "./chat-slots-packs.js";

/** Translations of the chat slots' text (pl, pt-br, ru, th, tr, uk, vi, zh, zh-tw). */
export const chatSlotsPacks2: Record<"pl" | "pt-br" | "ru" | "th" | "tr" | "uk" | "vi" | "zh" | "zh-tw", ChatSlotsPack> = {
  "pl": {
    "slots.sidePane.resize": "Zmień rozmiar panelu",
    "slots.sidePane.close": "Zamknij panel",
    "slots.chip.remove": "Usuń {label} z wiadomości",
  },
  "pt-br": {
    "slots.sidePane.resize": "Redimensionar painel",
    "slots.sidePane.close": "Fechar painel",
    "slots.chip.remove": "Tirar {label} da mensagem",
  },
  "ru": {
    "slots.sidePane.resize": "Изменить размер панели",
    "slots.sidePane.close": "Закрыть панель",
    "slots.chip.remove": "Убрать {label} из сообщения",
  },
  "th": {
    "slots.sidePane.resize": "ปรับขนาดแผง",
    "slots.sidePane.close": "ปิดแผง",
    "slots.chip.remove": "เอา {label} ออกจากข้อความ",
  },
  "tr": {
    "slots.sidePane.resize": "Paneli yeniden boyutlandır",
    "slots.sidePane.close": "Paneli kapat",
    "slots.chip.remove": "{label} öğesini mesajdan çıkar",
  },
  "uk": {
    "slots.sidePane.resize": "Змінити розмір панелі",
    "slots.sidePane.close": "Закрити панель",
    "slots.chip.remove": "Прибрати {label} з повідомлення",
  },
  "vi": {
    "slots.sidePane.resize": "Đổi kích thước bảng",
    "slots.sidePane.close": "Đóng bảng",
    "slots.chip.remove": "Bỏ {label} khỏi tin nhắn",
  },
  "zh": {
    "slots.sidePane.resize": "调整面板大小",
    "slots.sidePane.close": "关闭面板",
    "slots.chip.remove": "从消息中移除 {label}",
  },
  "zh-tw": {
    "slots.sidePane.resize": "調整面板大小",
    "slots.sidePane.close": "關閉面板",
    "slots.chip.remove": "從訊息中移除 {label}",
  },
};
