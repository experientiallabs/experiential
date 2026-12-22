/** English text of the roster's guards: Archive's reasons, a bot deletion's own card, a row queued behind work; and per-language packs. */
import type { LocaleCode } from "../index.js";

export const rosterGuardsEn = {
  "roster.archive.leads": "Leads {channels}",
  "roster.archive.last": "Your only active bot",
  "roster.delete.title": "Delete {name}?",
  "roster.delete.because": "{bot} asks because: {reason}",
  "roster.delete.asks": "{bot} asks to delete it.",
  "roster.delete.keep": "Keep",
  "roster.delete.confirm": "Delete",
  "roster.row.workingQueued": "{step} · Queued",
  "chatui.approval.verb.deleteBot": "delete a bot",
  "chatui.step.deleteBot.now": "Asking to delete a bot",
  "chatui.step.deleteBot.past": "Asked to delete a bot",
} as const;

type Pack = Record<keyof typeof rosterGuardsEn, string>;
const pack = (leads: string, last: string, title: string, because: string, asks: string, keep: string, confirm: string, queued: string, verb: string, now: string, past: string): Pack => ({
  "roster.archive.leads": leads, "roster.archive.last": last, "roster.delete.title": title, "roster.delete.because": because, "roster.delete.asks": asks,
  "roster.delete.keep": keep, "roster.delete.confirm": confirm, "roster.row.workingQueued": queued,
  "chatui.approval.verb.deleteBot": verb, "chatui.step.deleteBot.now": now, "chatui.step.deleteBot.past": past,
});

/** The same keys in every other language Crew ships. */
export const rosterGuardsPacks: Record<Exclude<LocaleCode, "en">, Pack> = {
  "de": pack("Leitet {channels}", "Dein einziger aktiver Bot", "{name} löschen?", "{bot} fragt, weil: {reason}", "{bot} möchte ihn löschen.", "Behalten", "Löschen", "{step} · In der Warteschlange", "einen Bot löschen", "Fragt, ob ein Bot gelöscht wird", "Hat gefragt, ob ein Bot gelöscht wird"),
  "es": pack("Dirige {channels}", "Tu único bot activo", "¿Eliminar a {name}?", "{bot} lo pide porque: {reason}", "{bot} pide eliminarlo.", "Conservar", "Eliminar", "{step} · En cola", "eliminar un bot", "Pidiendo eliminar un bot", "Pidió eliminar un bot"),
  "fa": pack("سرپرست {channels}", "تنها بات فعال شما", "{name} حذف شود؟", "{bot} می‌خواهد چون: {reason}", "{bot} می‌خواهد آن را حذف کند.", "نگه دار", "حذف", "{step} · در صف", "یک بات را حذف کند", "درخواست حذف یک بات", "درخواست حذف یک بات داد"),
  "fr": pack("Anime {channels}", "Votre seul bot actif", "Supprimer {name} ?", "{bot} le demande car : {reason}", "{bot} demande de le supprimer.", "Garder", "Supprimer", "{step} · En file d'attente", "supprimer un bot", "Demande la suppression d'un bot", "A demandé la suppression d'un bot"),
  "hi": pack("{channels} का नेतृत्व करता है", "आपका इकलौता सक्रिय बॉट", "{name} को हटाएं?", "{bot} पूछ रहा है क्योंकि: {reason}", "{bot} इसे हटाना चाहता है।", "रखें", "हटाएं", "{step} · कतार में", "एक बॉट हटाना", "एक बॉट हटाने के लिए पूछ रहा है", "एक बॉट हटाने के लिए पूछा"),
  "id": pack("Memimpin {channels}", "Satu-satunya bot aktif Anda", "Hapus {name}?", "{bot} meminta karena: {reason}", "{bot} meminta untuk menghapusnya.", "Simpan", "Hapus", "{step} · Dalam antrean", "menghapus bot", "Meminta menghapus bot", "Meminta menghapus bot tadi"),
  "it": pack("Guida {channels}", "Il tuo unico bot attivo", "Eliminare {name}?", "{bot} lo chiede perché: {reason}", "{bot} chiede di eliminarlo.", "Mantieni", "Elimina", "{step} · In coda", "eliminare un bot", "Chiede di eliminare un bot", "Ha chiesto di eliminare un bot"),
  "ja": pack("{channels} のリーダー", "唯一のアクティブなボット", "{name} を削除しますか?", "{bot} の理由: {reason}", "{bot} が削除を求めています。", "残す", "削除", "{step} · 待機中", "ボットを削除", "ボットの削除を確認中", "ボットの削除を確認しました"),
  "ko": pack("{channels} 리더", "유일한 활성 봇", "{name}을(를) 삭제할까요?", "{bot}의 요청 이유: {reason}", "{bot}이(가) 삭제를 요청합니다.", "유지", "삭제", "{step} · 대기 중", "봇 삭제", "봇 삭제를 요청하는 중", "봇 삭제를 요청함"),
  "pl": pack("Prowadzi {channels}", "Twój jedyny aktywny bot", "Usunąć {name}?", "{bot} prosi, ponieważ: {reason}", "{bot} prosi o usunięcie.", "Zachowaj", "Usuń", "{step} · W kolejce", "usunąć bota", "Prosi o usunięcie bota", "Poprosił o usunięcie bota"),
  "pt-br": pack("Lidera {channels}", "Seu único bot ativo", "Excluir {name}?", "{bot} pede porque: {reason}", "{bot} pede para excluí-lo.", "Manter", "Excluir", "{step} · Na fila", "excluir um bot", "Pedindo para excluir um bot", "Pediu para excluir um bot"),
  "ru": pack("Ведёт {channels}", "Ваш единственный активный бот", "Удалить {name}?", "{bot} просит, потому что: {reason}", "{bot} просит удалить его.", "Оставить", "Удалить", "{step} · В очереди", "удалить бота", "Просит удалить бота", "Попросил удалить бота"),
  "th": pack("นำ {channels}", "บอทที่ใช้งานอยู่ตัวเดียวของคุณ", "ลบ {name} ไหม", "{bot} ขอเพราะ: {reason}", "{bot} ขอให้ลบ", "เก็บไว้", "ลบ", "{step} · อยู่ในคิว", "ลบบอท", "กำลังขอลบบอท", "ขอลบบอทแล้ว"),
  "tr": pack("{channels} lideri", "Tek etkin botunuz", "{name} silinsin mi?", "{bot} şu nedenle istiyor: {reason}", "{bot} silinmesini istiyor.", "Tut", "Sil", "{step} · Sırada", "bir botu silmek", "Bir botu silmeyi soruyor", "Bir botu silmeyi sordu"),
  "uk": pack("Веде {channels}", "Ваш єдиний активний бот", "Видалити {name}?", "{bot} просить, бо: {reason}", "{bot} просить його видалити.", "Залишити", "Видалити", "{step} · У черзі", "видалити бота", "Просить видалити бота", "Попросив видалити бота"),
  "vi": pack("Dẫn dắt {channels}", "Bot đang hoạt động duy nhất của bạn", "Xóa {name}?", "{bot} yêu cầu vì: {reason}", "{bot} yêu cầu xóa bot này.", "Giữ lại", "Xóa", "{step} · Đang chờ", "xóa một bot", "Đang yêu cầu xóa một bot", "Đã yêu cầu xóa một bot"),
  "zh": pack("负责 {channels}", "你唯一的活跃机器人", "删除 {name}?", "{bot} 的理由: {reason}", "{bot} 请求删除它。", "保留", "删除", "{step} · 排队中", "删除机器人", "正在请求删除机器人", "已请求删除机器人"),
  "zh-tw": pack("負責 {channels}", "你唯一的使用中機器人", "刪除 {name}?", "{bot} 的理由: {reason}", "{bot} 請求刪除它。", "保留", "刪除", "{step} · 排隊中", "刪除機器人", "正在請求刪除機器人", "已請求刪除機器人"),
};
