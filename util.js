// Мелкие утилиты без зависимостей от DOM (работают и в браузере, и в Node).
export const DAY = 86400000;
export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const logit = (p) => { p = clamp(p, 1e-4, 1 - 1e-4); return Math.log(p / (1 - p)); };
export const sigm = (z) => 1 / (1 + Math.exp(-z));

export function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function hash32(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}

export function shuffle(arr, rnd = Math.random) {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

const STOP = new Set(('что как при или для это если него нему его она они все всех быть может можно '
  + 'ли по на не из от до за под над без про при между через после перед только такой такая такое '
  + 'этом этой этих вас вам ваш ваши вами вы мы нас').split(' '));

/** Грубая «стемминг-нормализация»: нижний регистр, ё→е, первые 5 букв слова. */
export function tokens(text) {
  return (text || '').toLowerCase().replace(/ё/g, 'е').split(/[^a-zа-я0-9]+/)
    .filter((w) => w.length > 2 && !STOP.has(w)).map((w) => w.slice(0, 5));
}

export function median(a) {
  if (!a.length) return 0;
  const s = a.slice().sort((x, y) => x - y);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** AUC (вероятность, что случайная ошибка получила оценку выше случайного правильного ответа). */
export function auc(scores, labels) {
  const idx = scores.map((s, i) => i).sort((a, b) => scores[a] - scores[b]);
  let rankSum = 0, pos = 0, neg = 0;
  for (let r = 0; r < idx.length;) {
    let e = r;
    while (e + 1 < idx.length && scores[idx[e + 1]] === scores[idx[r]]) e++;
    const avg = (r + e) / 2 + 1;
    for (let k = r; k <= e; k++) if (labels[idx[k]] === 1) { rankSum += avg; pos++; } else neg++;
    r = e + 1;
  }
  if (!pos || !neg) return null;
  return (rankSum - pos * (pos + 1) / 2) / (pos * neg);
}

export const pct = (x) => Math.round(x * 100);
