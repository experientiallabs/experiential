/** Words the Automations area added with the shared ui layer (Tools group, health facts, goal group, workflow rows); merged into `automationsEn` and each pack. */
import type { LocaleCode } from "../index.js";

export const automationsUiEn = {
  "automations.tools": "Tools",
  "automations.goals.turnsCount.one": "{count} turn",
  "automations.goals.turnsCount.other": "{count} turns",
  "automations.health.done": "Done this week",
  "automations.health.failed": "Failed",
  "automations.health.missed": "Missed",
  "automations.health.waits": "Open waits",
  "automations.health.footnote": "{on} on, {paused} paused",
  "automations.workflows.copyCommand": "Copy command",
  "automations.workflows.continueFrom": "Continue from {step}",
  "automations.workflows.viewStep": "Show the full step",
} as const;

type Pack = Record<keyof typeof automationsUiEn, string> & { readonly [plural: `${string}.${"few" | "many"}`]: string };

export const automationsUiPacks: Record<Exclude<LocaleCode, "en">, Pack> = {
  de: {
    "automations.tools": "Werkzeuge", "automations.goals.turnsCount.one": "{count} Runde", "automations.goals.turnsCount.other": "{count} Runden",
    "automations.health.done": "Diese Woche erledigt", "automations.health.failed": "Fehlgeschlagen", "automations.health.missed": "Verpasst", "automations.health.waits": "Offene Wartezeiten",
    "automations.health.footnote": "{on} aktiv, {paused} pausiert", "automations.workflows.copyCommand": "Befehl kopieren", "automations.workflows.continueFrom": "Weiter ab {step}",
    "automations.workflows.viewStep": "Ganzen Schritt zeigen",
  },
  es: {
    "automations.tools": "Herramientas", "automations.goals.turnsCount.one": "{count} turno", "automations.goals.turnsCount.other": "{count} turnos",
    "automations.health.done": "Hechas esta semana", "automations.health.failed": "Fallidas", "automations.health.missed": "Perdidas", "automations.health.waits": "Esperas abiertas",
    "automations.health.footnote": "{on} activas, {paused} en pausa", "automations.workflows.copyCommand": "Copiar comando", "automations.workflows.continueFrom": "Continuar desde {step}",
    "automations.workflows.viewStep": "Ver el paso completo",
  },
  fr: {
    "automations.tools": "Outils", "automations.goals.turnsCount.one": "{count} tour", "automations.goals.turnsCount.other": "{count} tours",
    "automations.health.done": "Faites cette semaine", "automations.health.failed": "Échouées", "automations.health.missed": "Manquées", "automations.health.waits": "Attentes ouvertes",
    "automations.health.footnote": "{on} actives, {paused} en pause", "automations.workflows.copyCommand": "Copier la commande", "automations.workflows.continueFrom": "Reprendre à {step}",
    "automations.workflows.viewStep": "Voir l'étape entière",
  },
  it: {
    "automations.tools": "Strumenti", "automations.goals.turnsCount.one": "{count} turno", "automations.goals.turnsCount.other": "{count} turni",
    "automations.health.done": "Fatte questa settimana", "automations.health.failed": "Non riuscite", "automations.health.missed": "Saltate", "automations.health.waits": "Attese aperte",
    "automations.health.footnote": "{on} attive, {paused} in pausa", "automations.workflows.copyCommand": "Copia comando", "automations.workflows.continueFrom": "Continua da {step}",
    "automations.workflows.viewStep": "Mostra il passaggio intero",
  },
  "pt-br": {
    "automations.tools": "Ferramentas", "automations.goals.turnsCount.one": "{count} rodada", "automations.goals.turnsCount.other": "{count} rodadas",
    "automations.health.done": "Feitas nesta semana", "automations.health.failed": "Com falha", "automations.health.missed": "Perdidas", "automations.health.waits": "Esperas abertas",
    "automations.health.footnote": "{on} ativas, {paused} pausadas", "automations.workflows.copyCommand": "Copiar comando", "automations.workflows.continueFrom": "Continuar de {step}",
    "automations.workflows.viewStep": "Ver a etapa inteira",
  },
  pl: {
    "automations.tools": "Narzędzia", "automations.goals.turnsCount.one": "{count} tura", "automations.goals.turnsCount.few": "{count} tury", "automations.goals.turnsCount.many": "{count} tur",
    "automations.goals.turnsCount.other": "{count} tury",
    "automations.health.done": "Zrobione w tym tygodniu", "automations.health.failed": "Nieudane", "automations.health.missed": "Pominięte", "automations.health.waits": "Otwarte oczekiwania",
    "automations.health.footnote": "Włączone: {on}, wstrzymane: {paused}", "automations.workflows.copyCommand": "Kopiuj polecenie", "automations.workflows.continueFrom": "Kontynuuj od {step}",
    "automations.workflows.viewStep": "Pokaż cały krok",
  },
  tr: {
    "automations.tools": "Araçlar", "automations.goals.turnsCount.one": "{count} tur", "automations.goals.turnsCount.other": "{count} tur",
    "automations.health.done": "Bu hafta tamamlanan", "automations.health.failed": "Başarısız", "automations.health.missed": "Kaçırılan", "automations.health.waits": "Açık beklemeler",
    "automations.health.footnote": "{on} açık, {paused} duraklatıldı", "automations.workflows.copyCommand": "Komutu kopyala", "automations.workflows.continueFrom": "{step} adımından devam et",
    "automations.workflows.viewStep": "Adımın tamamını göster",
  },
  ru: {
    "automations.tools": "Инструменты", "automations.goals.turnsCount.one": "{count} ход", "automations.goals.turnsCount.few": "{count} хода", "automations.goals.turnsCount.many": "{count} ходов",
    "automations.goals.turnsCount.other": "{count} хода",
    "automations.health.done": "Сделано за неделю", "automations.health.failed": "С ошибкой", "automations.health.missed": "Пропущено", "automations.health.waits": "Открытые ожидания",
    "automations.health.footnote": "Включено: {on}, на паузе: {paused}", "automations.workflows.copyCommand": "Скопировать команду", "automations.workflows.continueFrom": "Продолжить с шага {step}",
    "automations.workflows.viewStep": "Показать шаг целиком",
  },
  uk: {
    "automations.tools": "Інструменти", "automations.goals.turnsCount.one": "{count} хід", "automations.goals.turnsCount.few": "{count} ходи", "automations.goals.turnsCount.many": "{count} ходів",
    "automations.goals.turnsCount.other": "{count} ходу",
    "automations.health.done": "Зроблено цього тижня", "automations.health.failed": "З помилкою", "automations.health.missed": "Пропущено", "automations.health.waits": "Відкриті очікування",
    "automations.health.footnote": "Увімкнено: {on}, на паузі: {paused}", "automations.workflows.copyCommand": "Скопіювати команду", "automations.workflows.continueFrom": "Продовжити з кроку {step}",
    "automations.workflows.viewStep": "Показати крок повністю",
  },
  fa: {
    "automations.tools": "ابزارها", "automations.goals.turnsCount.one": "{count} نوبت", "automations.goals.turnsCount.other": "{count} نوبت",
    "automations.health.done": "انجام‌شده در این هفته", "automations.health.failed": "ناموفق", "automations.health.missed": "ازدست‌رفته", "automations.health.waits": "انتظارهای باز",
    "automations.health.footnote": "{on} روشن، {paused} متوقف", "automations.workflows.copyCommand": "کپی فرمان", "automations.workflows.continueFrom": "ادامه از {step}",
    "automations.workflows.viewStep": "نمایش کامل مرحله",
  },
  hi: {
    "automations.tools": "टूल", "automations.goals.turnsCount.one": "{count} बारी", "automations.goals.turnsCount.other": "{count} बारियाँ",
    "automations.health.done": "इस हफ़्ते पूरे हुए", "automations.health.failed": "विफल", "automations.health.missed": "छूटे", "automations.health.waits": "खुले इंतज़ार",
    "automations.health.footnote": "{on} चालू, {paused} रुके हुए", "automations.workflows.copyCommand": "कमांड कॉपी करें", "automations.workflows.continueFrom": "{step} से जारी रखें",
    "automations.workflows.viewStep": "पूरा चरण दिखाएँ",
  },
  th: {
    "automations.tools": "เครื่องมือ", "automations.goals.turnsCount.one": "{count} รอบ", "automations.goals.turnsCount.other": "{count} รอบ",
    "automations.health.done": "เสร็จในสัปดาห์นี้", "automations.health.failed": "ล้มเหลว", "automations.health.missed": "พลาด", "automations.health.waits": "การรอที่เปิดอยู่",
    "automations.health.footnote": "เปิด {on} หยุดชั่วคราว {paused}", "automations.workflows.copyCommand": "คัดลอกคำสั่ง", "automations.workflows.continueFrom": "ทำต่อจาก {step}",
    "automations.workflows.viewStep": "แสดงขั้นตอนทั้งหมด",
  },
  vi: {
    "automations.tools": "Công cụ", "automations.goals.turnsCount.one": "{count} lượt", "automations.goals.turnsCount.other": "{count} lượt",
    "automations.health.done": "Xong trong tuần", "automations.health.failed": "Thất bại", "automations.health.missed": "Bị lỡ", "automations.health.waits": "Lượt chờ đang mở",
    "automations.health.footnote": "{on} đang bật, {paused} tạm dừng", "automations.workflows.copyCommand": "Sao chép lệnh", "automations.workflows.continueFrom": "Tiếp tục từ {step}",
    "automations.workflows.viewStep": "Xem toàn bộ bước",
  },
  id: {
    "automations.tools": "Alat", "automations.goals.turnsCount.one": "{count} giliran", "automations.goals.turnsCount.other": "{count} giliran",
    "automations.health.done": "Selesai minggu ini", "automations.health.failed": "Gagal", "automations.health.missed": "Terlewat", "automations.health.waits": "Penantian terbuka",
    "automations.health.footnote": "{on} aktif, {paused} dijeda", "automations.workflows.copyCommand": "Salin perintah", "automations.workflows.continueFrom": "Lanjutkan dari {step}",
    "automations.workflows.viewStep": "Tampilkan seluruh langkah",
  },
  ja: {
    "automations.tools": "ツール", "automations.goals.turnsCount.one": "{count} ターン", "automations.goals.turnsCount.other": "{count} ターン",
    "automations.health.done": "今週の完了", "automations.health.failed": "失敗", "automations.health.missed": "見逃し", "automations.health.waits": "待機中",
    "automations.health.footnote": "オン {on}、一時停止 {paused}", "automations.workflows.copyCommand": "コマンドをコピー", "automations.workflows.continueFrom": "{step} から続ける",
    "automations.workflows.viewStep": "ステップ全体を表示",
  },
  ko: {
    "automations.tools": "도구", "automations.goals.turnsCount.one": "{count}턴", "automations.goals.turnsCount.other": "{count}턴",
    "automations.health.done": "이번 주 완료", "automations.health.failed": "실패", "automations.health.missed": "놓침", "automations.health.waits": "대기 중",
    "automations.health.footnote": "켜짐 {on}, 일시 중지 {paused}", "automations.workflows.copyCommand": "명령 복사", "automations.workflows.continueFrom": "{step}부터 계속",
    "automations.workflows.viewStep": "전체 단계 보기",
  },
  zh: {
    "automations.tools": "工具", "automations.goals.turnsCount.one": "{count} 轮", "automations.goals.turnsCount.other": "{count} 轮",
    "automations.health.done": "本周完成", "automations.health.failed": "失败", "automations.health.missed": "错过", "automations.health.waits": "等待中",
    "automations.health.footnote": "已开启 {on}，已暂停 {paused}", "automations.workflows.copyCommand": "复制命令", "automations.workflows.continueFrom": "从 {step} 继续",
    "automations.workflows.viewStep": "显示完整步骤",
  },
  "zh-tw": {
    "automations.tools": "工具", "automations.goals.turnsCount.one": "{count} 輪", "automations.goals.turnsCount.other": "{count} 輪",
    "automations.health.done": "本週完成", "automations.health.failed": "失敗", "automations.health.missed": "錯過", "automations.health.waits": "等待中",
    "automations.health.footnote": "已開啟 {on}，已暫停 {paused}", "automations.workflows.copyCommand": "複製命令", "automations.workflows.continueFrom": "從 {step} 繼續",
    "automations.workflows.viewStep": "顯示完整步驟",
  },
};
