/** English text of the chat's waiting messages (the run scheduler's reasons) and per-language packs; merged into each pack. */
import type { LocaleCode } from "../index.js";

export const queueEn = {
  "queue.limit": "Waiting for a free slot ({count} at once)",
  "queue.limitAny": "Waiting for a free slot",
  "queue.archived": "{name} is archived",
  "queue.failed": "Could not start: {problem}",
  "queue.retry": "Retry",
} as const;

/** The same keys in every other language Crew ships. */
export const queuePacks: Record<Exclude<LocaleCode, "en">, Record<keyof typeof queueEn, string>> = {
  "de": { "queue.limit": "Wartet auf einen freien Platz ({count} gleichzeitig)", "queue.limitAny": "Wartet auf einen freien Platz", "queue.archived": "{name} ist archiviert", "queue.failed": "Konnte nicht starten: {problem}", "queue.retry": "Erneut versuchen" },
  "es": { "queue.limit": "Esperando un hueco libre ({count} a la vez)", "queue.limitAny": "Esperando un hueco libre", "queue.archived": "{name} está archivado", "queue.failed": "No se pudo iniciar: {problem}", "queue.retry": "Reintentar" },
  "fa": { "queue.limit": "در انتظار جای خالی ({count} همزمان)", "queue.limitAny": "در انتظار جای خالی", "queue.archived": "{name} بایگانی شده است", "queue.failed": "شروع نشد: {problem}", "queue.retry": "تلاش دوباره" },
  "fr": { "queue.limit": "En attente d'une place libre ({count} à la fois)", "queue.limitAny": "En attente d'une place libre", "queue.archived": "{name} est archivé", "queue.failed": "Démarrage impossible : {problem}", "queue.retry": "Réessayer" },
  "hi": { "queue.limit": "खाली जगह की प्रतीक्षा ({count} एक साथ)", "queue.limitAny": "खाली जगह की प्रतीक्षा", "queue.archived": "{name} संग्रहीत है", "queue.failed": "शुरू नहीं हो सका: {problem}", "queue.retry": "फिर कोशिश करें" },
  "id": { "queue.limit": "Menunggu slot kosong ({count} sekaligus)", "queue.limitAny": "Menunggu slot kosong", "queue.archived": "{name} diarsipkan", "queue.failed": "Tidak dapat dimulai: {problem}", "queue.retry": "Coba lagi" },
  "it": { "queue.limit": "In attesa di un posto libero ({count} alla volta)", "queue.limitAny": "In attesa di un posto libero", "queue.archived": "{name} è archiviato", "queue.failed": "Impossibile avviare: {problem}", "queue.retry": "Riprova" },
  "ja": { "queue.limit": "空き枠を待っています (同時に {count} 件)", "queue.limitAny": "空き枠を待っています", "queue.archived": "{name} はアーカイブ済みです", "queue.failed": "開始できませんでした: {problem}", "queue.retry": "再試行" },
  "ko": { "queue.limit": "빈 자리를 기다리는 중 (동시에 {count}개)", "queue.limitAny": "빈 자리를 기다리는 중", "queue.archived": "{name}은(는) 보관됨", "queue.failed": "시작할 수 없음: {problem}", "queue.retry": "다시 시도" },
  "pl": { "queue.limit": "Czeka na wolne miejsce ({count} naraz)", "queue.limitAny": "Czeka na wolne miejsce", "queue.archived": "{name} jest zarchiwizowany", "queue.failed": "Nie udało się uruchomić: {problem}", "queue.retry": "Ponów" },
  "pt-br": { "queue.limit": "Aguardando uma vaga livre ({count} por vez)", "queue.limitAny": "Aguardando uma vaga livre", "queue.archived": "{name} está arquivado", "queue.failed": "Não foi possível iniciar: {problem}", "queue.retry": "Tentar de novo" },
  "ru": { "queue.limit": "Ждёт свободного места ({count} одновременно)", "queue.limitAny": "Ждёт свободного места", "queue.archived": "{name} в архиве", "queue.failed": "Не удалось запустить: {problem}", "queue.retry": "Повторить" },
  "th": { "queue.limit": "รอช่องว่าง (พร้อมกัน {count})", "queue.limitAny": "รอช่องว่าง", "queue.archived": "{name} ถูกเก็บถาวร", "queue.failed": "เริ่มไม่ได้: {problem}", "queue.retry": "ลองอีกครั้ง" },
  "tr": { "queue.limit": "Boş yer bekleniyor (aynı anda {count})", "queue.limitAny": "Boş yer bekleniyor", "queue.archived": "{name} arşivlendi", "queue.failed": "Başlatılamadı: {problem}", "queue.retry": "Yeniden dene" },
  "uk": { "queue.limit": "Чекає на вільне місце ({count} одночасно)", "queue.limitAny": "Чекає на вільне місце", "queue.archived": "{name} в архіві", "queue.failed": "Не вдалося запустити: {problem}", "queue.retry": "Повторити" },
  "vi": { "queue.limit": "Đang chờ chỗ trống ({count} cùng lúc)", "queue.limitAny": "Đang chờ chỗ trống", "queue.archived": "{name} đã được lưu trữ", "queue.failed": "Không thể bắt đầu: {problem}", "queue.retry": "Thử lại" },
  "zh": { "queue.limit": "正在等待空位 (同时 {count} 个)", "queue.limitAny": "正在等待空位", "queue.archived": "{name} 已归档", "queue.failed": "无法开始: {problem}", "queue.retry": "重试" },
  "zh-tw": { "queue.limit": "正在等待空位 (同時 {count} 個)", "queue.limitAny": "正在等待空位", "queue.archived": "{name} 已封存", "queue.failed": "無法開始: {problem}", "queue.retry": "重試" },
};
