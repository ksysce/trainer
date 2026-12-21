import { readinessRange, fitParams, setParams, PAR, PAR_DEFAULT, diagnostic100, prepare, replay, applyAttempt, buildSession, computeProbs, examReadiness, progress, analyze, diagnose, neighbors,
  examExtra, requeue, trainNN, unresolvedErrors, nnWeight, frequentErrors } from './engine.js';
import { MLP } from './nn.js';
import { shuffle, pct, DAY, tokens, median, clamp, mulberry32 } from './util.js';
import { store } from './store.js';
import * as AI from './ai.js';

const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const I = (d, extra = '') => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" ${extra}>${d}</svg>`;
const ICON = {
  palette: I('<path d="M12 3a9 9 0 100 18c1.2 0 2-.8 2-1.8 0-.5-.2-.9-.5-1.2-.3-.4-.5-.8-.5-1.3 0-1 .8-1.7 1.8-1.7H17a4 4 0 004-4c0-4.4-4-8-9-8z"/><circle cx="7.5" cy="11" r="1"/><circle cx="10" cy="7" r="1"/><circle cx="15" cy="7.5" r="1"/>'),
  bell: I('<path d="M6 17V11a6 6 0 1112 0v6l1.5 2h-15z"/><path d="M10 21h4"/>'),
  db: I('<ellipse cx="12" cy="6" rx="7" ry="3"/><path d="M5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6M5 12c0 1.7 3.1 3 7 3s7-1.3 7-3"/>'),
  info: I('<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.5"/>'),
  home: I('<path d="M3 11l9-8 9 8"/><path d="M5 10v10h14V10"/>'),
  ticket: I('<rect x="3" y="5" width="18" height="14" rx="3"/><path d="M9 5v14" stroke-dasharray="2 3"/>'),
  err: I('<circle cx="12" cy="12" r="9"/><path d="M12 7v6M12 16.5v.5"/>'),
  stats: I('<path d="M4 20V10M10 20V4M16 20v-8M22 20H2"/>'),
  gear: I('<circle cx="12" cy="12" r="3"/><path d="M19 12a7 7 0 00-.1-1.2l2-1.5-2-3.4-2.3.9a7 7 0 00-2-1.2L14 3h-4l-.6 2.6a7 7 0 00-2 1.2l-2.3-.9-2 3.4 2 1.5A7 7 0 005 12c0 .4 0 .8.1 1.2l-2 1.5 2 3.4 2.3-.9a7 7 0 002 1.2L10 21h4l.6-2.6a7 7 0 002-1.2l2.3.9 2-3.4-2-1.5c.1-.4.1-.8.1-1.2z"/>'),
  bolt: I('<path d="M13 2L4 14h7l-1 8 9-12h-7z"/>'),
  flag: I('<path d="M5 21V4M5 4h11l-2 4 2 4H5"/>'),
  book: I('<path d="M4 4h6a3 3 0 013 3v13a2 2 0 00-2-2H4zM20 4h-6a3 3 0 00-3 3v13a2 2 0 012-2h7z"/>'),
  redo: I('<path d="M3 12a9 9 0 0115-6.7L21 8M21 3v5h-5M21 12a9 9 0 01-15 6.7L3 16M3 21v-5h5"/>'),
  x: I('<path d="M6 6l12 12M18 6L6 18"/>'),
  grid: I('<rect x="3" y="3" width="7" height="7" rx="2"/><rect x="14" y="3" width="7" height="7" rx="2"/><rect x="3" y="14" width="7" height="7" rx="2"/><rect x="14" y="14" width="7" height="7" rx="2"/>'),
  check: I('<path d="M5 12.5l4.5 4.5L19 7.5"/>'),
  cross: I('<path d="M6 6l12 12M18 6L6 18"/>'),
  cards: I('<rect x="3" y="7" width="13" height="14" rx="3"/><path d="M8 7V6a2 2 0 012-2h9a2 2 0 012 2v9a2 2 0 01-2 2h-1"/>'),
  timer: I('<circle cx="12" cy="13.5" r="7.5"/><path d="M12 9.5v4l2.5 2M9.5 2.5h5"/>'),
  snow: I('<path d="M12 3v18M4.5 7.5l15 9M19.5 7.5l-15 9M9.5 4.5L12 7l2.5-2.5M9.5 19.5L12 17l2.5 2.5"/>'),
  target: I('<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.2"/>'),
  path: I('<path d="M5 21c0-6 14-6 14-12M5 21h0M19 9V3M19 3l-3 3M19 3l3 3"/>'),
  spark: I('<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8zM19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8z"/>'),
};
const MODE = { diag100: 'd', cards: 'c', cardtest: 'c', blitz: 'b', freq: 'f', freqx: 'f', smart: 's', diag: 'd', topic: 't', errors: 'e', review: 'r', ticket: 'k', exam: 'x' };
const A = { open: new Set(JSON.parse(sessionStorage.getItem('pdd.open') || '[]')), settings: store.settings(), ctx: null, st: null, log: [], nn: null, cache: {}, sel: null, training: false };
let R = null; // текущая сессия

// ───────── утилиты интерфейса ─────────
// ───────── виброотклик ─────────
// Android: navigator.vibrate. iPhone (iOS 17.4+/18): Safari не даёт vibrate, но нажатие на скрытый переключатель
// <input switch> даёт системный «тик» — используем его. Работает только из обработчика нажатия.
const HAP = { tap: 7, ok: 14, bad: [28, 45, 28], done: [14, 60, 22, 60, 34], sel: 5 };
let hapSw = null;
function haptic(k = 'tap') {
  if (A.settings.haptic === false) return;
  try {
    if (navigator.vibrate) { navigator.vibrate(HAP[k]); return; }
    if (!hapSw) { hapSw = document.createElement('label'); hapSw.setAttribute('aria-hidden', 'true'); hapSw.style.display = 'none'; hapSw.innerHTML = '<input type="checkbox" switch>'; document.head.append(hapSw); }
    hapSw.click();                                   // первый «тик» — синхронно, внутри нажатия
    const n = k === 'bad' ? 2 : k === 'done' ? 3 : 1;
    for (let q = 1; q < n; q++) setTimeout(() => hapSw.click(), q * 85);
  } catch {}
}
function toast(t, ms = 2400) { const e = $('#toast'); e.textContent = t; e.classList.add('on'); clearTimeout(toast._t); toast._t = setTimeout(() => e.classList.remove('on'), ms); }
function hslOf(hex) { const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255), mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn, l = (mx + mn) / 2;
  let h = d === 0 ? 0 : mx === r ? ((g - b) / d + 6) % 6 : mx === g ? (b - r) / d + 2 : (r - g) / d + 4; const sa = d === 0 ? 0 : d / (1 - Math.abs(2 * l - 1));
  return [Math.round(h * 60), Math.round(clamp(sa * 100, 20, 100)), Math.round(clamp(l * 100, 30, 80))]; }
function hexOf(h, sa, l) { sa /= 100; l /= 100; const k = (n) => (n + h / 30) % 12, a = sa * Math.min(l, 1 - l), f = (n) => l - a * Math.max(-1, Math.min(k(n) - 3, Math.min(9 - k(n), 1)));
  return '#' + [f(0), f(8), f(4)].map((x) => Math.round(x * 255).toString(16).padStart(2, '0')).join(''); }
const DEF_ACC = { dark: '#c8f65d', light: '#3f9d00', classic: '#4c8dff' };
const ACCENTS = [['#c8f65d', 'Лайм'], ['#ff3d77', 'Малина'], ['#4c8dff', 'Синий'], ['#ffa23d', 'Оранжевый'], ['#2fd1b0', 'Бирюзовый'], ['#a07bff', 'Фиолетовый']];
const lum = (h) => { const [r, g, b] = [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
const shade = (h, k) => '#' + [1, 3, 5].map((i) => Math.round(Math.min(255, Math.max(0, parseInt(h.slice(i, i + 2), 16) * (1 + k)))).toString(16).padStart(2, '0')).join('');
const THEME_SURF = { dark: '28,32,41', light: '255,255,255', classic: '36,42,53' }, THEME_GLASS = { dark: 40, light: 28, classic: 22 };
function applyStyle() {
  const st = A.settings, root = document.documentElement, acc = st.accent || DEF_ACC[st.theme] || DEF_ACC.dark;
  root.dataset.theme = st.theme;
  root.style.setProperty('--accent', acc); root.style.setProperty('--accent2', shade(acc, -0.28)); root.style.setProperty('--accent-hi', shade(acc, 0.22));
  { const [r, g, b] = [1, 3, 5].map((i) => parseInt(acc.slice(i, i + 2), 16) / 255), mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
    let h = d === 0 ? 0 : mx === r ? ((g - b) / d + 6) % 6 : mx === g ? (b - r) / d + 2 : (r - g) / d + 4; h *= 60;
    root.dataset.clash = d > 0.12 && h >= 70 && h <= 175 ? '1' : '0'; }
  root.style.setProperty('--btnt', lum(acc) > 0.38 ? '#0b0e12' : '#fff');
  root.style.setProperty('--vol', ((st.vol ?? 70) / 70).toFixed(2));
  root.style.setProperty('--surface', THEME_SURF[st.theme] || THEME_SURF.dark);
  root.style.setProperty('--op', (1 - (st.glass ?? THEME_GLASS[st.theme] ?? 40) / 100).toFixed(2));
  Object.assign(root.dataset, { btngrad: st.btngrad === false ? 'off' : 'on', ico: st.ico || 'color', font: st.font || 'norms', pattern: st.pattern ? 'on' : 'off', radius: st.radius, fs: st.fs, anim: st.anim ? 'on' : 'off' });
  document.querySelector('meta[name=theme-color]').content = { dark: '#0a0c10', light: '#f2f4f7', classic: '#1b1f27' }[st.theme];
}
const theme = applyStyle;
function confetti() {
  if (A.settings.anim === false) return;
  const box = document.createElement('div'); box.className = 'confetti';
  const cols = ['var(--accent)', '#ff3d77', '#4c8dff', '#ffa23d', '#2fd1b0'];
  for (let i = 0; i < 44; i++) { const e = document.createElement('i'); e.style.cssText = `left:${Math.random() * 100}%;background:${cols[i % 5]};animation-duration:${1.6 + Math.random() * 1.4}s;animation-delay:${Math.random() * 0.5}s;transform:rotate(${Math.random() * 360}deg)`; box.appendChild(e); }
  document.body.appendChild(box); setTimeout(() => box.remove(), 3600);
}
function fx() {
  if (A.settings.anim === false) return;
  document.querySelectorAll('.ring .v').forEach((e) => {
    const m = /^(\d+)%$/.exec(e.textContent); if (!m) return;
    const to = +m[1], t0 = performance.now();
    const step = (t) => { const k = Math.min(1, (t - t0) / 1000), v = Math.round(to * (1 - Math.pow(1 - k, 3))); e.textContent = v + '%'; if (k < 1) requestAnimationFrame(step); };
    e.textContent = '0%'; requestAnimationFrame(step);
  });
}
const ring = (p, color = 'var(--accent)', size = 104) => { const r = 44, c = 2 * Math.PI * r; return `<div class="ring" style="width:${size}px;height:${size}px"><svg width="${size}" height="${size}" viewBox="0 0 104 104"><circle cx="52" cy="52" r="${r}" fill="none" stroke="var(--card2)" stroke-width="9"/><circle class="prog" cx="52" cy="52" r="${r}" fill="none" stroke="${color}" stroke-width="9" stroke-linecap="round" stroke-dasharray="${(c * Math.max(0.001, p)).toFixed(1)} ${c.toFixed(1)}"/></svg><div class="v">${pct(p)}%</div></div>`; };
const fmtExpl = (t) => esc(t);
const dayKey = (t) => { const d = new Date(t); return d.getFullYear() * 400 + d.getMonth() * 32 + d.getDate(); };
function today() { const k = dayKey(Date.now()); let n = 0; for (let i = A.log.length - 1; i >= 0 && dayKey(A.log[i].t) === k; i--) n++; return n; }


// ───────── уровень, серия, задания ─────────
let flameN = 0;
const flameSvg = (on = true, sz = 22) => { const g = 'fg' + (++flameN); return `<svg class="flm${on ? '' : ' off'}" width="${sz}" height="${sz}" viewBox="0 0 24 24" aria-hidden="true"><defs><linearGradient id="${g}" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="#ff3d77"/><stop offset=".5" stop-color="#ff8a2a"/><stop offset="1" stop-color="#ffd86b"/></linearGradient></defs><path class="fo" d="M12 2c1 3.500 5.500 5.800 5.500 11a5.500 5.500 0 0 1-11 0c0-2.200 1-3.800 2.200-5 .2 1.600.9 2.600 1.900 3C10.200 8 10.500 4.500 12 2z" fill="url(#${g})"/><path class="fi" d="M12 21a3.200 3.200 0 0 1-3.200-3.200c0-1.800 1.600-2.600 2.200-4.300 1.600 1 4.200 2.600 4.200 4.300A3.200 3.200 0 0 1 12 21z" fill="#fff1b8"/></svg>`; };
const LV = (xp) => Math.floor(Math.sqrt(xp / 100)) + 1, LV_XP = (l) => (l - 1) * (l - 1) * 100;
const TITLES = ['Новичок', 'Ученик', 'Практикант', 'Водитель', 'Знаток знаков', 'Знаток ПДД', 'Эксперт', 'Мастер', 'Гуру дороги', 'Легенда'];
const lvTitle = (l) => TITLES[Math.min(l - 1, TITLES.length - 1)];
const dayIdx = (t) => Math.floor((t - new Date(t).getTimezoneOffset() * 60000) / DAY);
const MIN_DAY = () => Math.min(10, A.settings.goal || 40);
const MAX_FREEZE = 3;
/** Состояние серии: хранится в настройках; для старых данных считается по журналу. */
function skState() {
  let s = A.settings.sk;
  if (!s) {
    const days = new Set(A.log.map((a) => dayIdx(a.t))); let last = -1e9, c = 0;
    if (days.size) { last = Math.max(...days); for (let d = last; days.has(d); d--) c++; }
    s = A.settings.sk = { count: c, last, fr: 0, best: c, at: 0 };
  }
  return s;
}
/** Сколько дней серии видно сейчас (серия «жива», если пропущенные дни можно закрыть заморозками). */
function skAlive(now = Date.now()) { const s = skState(), gap = dayIdx(now) - s.last; return gap <= 1 || gap - 1 <= s.fr ? s.count : 0; }
const skMult = (alive) => 1 + Math.min(0.3, Math.floor(alive / 7) * 0.1);
function saveSettings() { store.saveSettings(A.settings); }
function grantXP(n, silent = true) {
  const before = LV(A.settings.xp || 0); A.settings.xp = (A.settings.xp || 0) + Math.round(n);
  const after = LV(A.settings.xp);
  if (after > before) {
    const s = skState(); let msg = `Уровень ${after}: ${lvTitle(after)}`;
    for (let l = before + 1; l <= after; l++) if (l % 2 === 0 && s.fr < MAX_FREEZE) { s.fr++; msg += ' · +1 заморозка серии'; }
    toast(msg, 3400); if (A.settings.anim !== false) setTimeout(confetti, 200);
  }
  saveSettings();
}
function touchStreak() {
  const s = skState(), t = dayIdx(Date.now()); if (s.last === t || today() < MIN_DAY()) return;
  const gap = t - s.last, miss = gap - 1;
  if (gap === 1) s.count++;
  else if (miss <= s.fr) { s.fr -= miss; s.count++; toast('Заморозка сохранила серию', 3000); }
  else s.count = 1;
  s.last = t; s.best = Math.max(s.best, s.count);
  if (s.count % 7 === 0 && s.at !== s.count) { s.at = s.count; if (s.fr < MAX_FREEZE) s.fr++; grantXP(50); toast(`Серия ${s.count} дн.: +50 XP и заморозка`, 3400); }
  saveSettings();
}
/** Задания дня: считаются по журналу за сегодня, награда выдаётся один раз. */
function quests() {
  const t = dayIdx(Date.now()), goal = A.settings.goal || 40, seen = new Map(), ses = {};
  let ans = 0, fixed = 0, rev = 0;
  for (const a of A.log) {
    const p = seen.get(a.q);
    if (dayIdx(a.t) === t) { ans++; if (a.ok && p) { if (!p.ok) fixed++; else if (dayIdx(p.t) < t) rev++; } if (a.s) { const x = ses[a.s] || (ses[a.s] = { n: 0, ok: 0 }); x.n++; x.ok += a.ok; } }
    seen.set(a.q, { ok: a.ok, t: a.t });
  }
  const good = Object.values(ses).some((x) => x.n >= 10 && x.ok / x.n >= 0.9) ? 1 : 0;
  const errs = unresolvedErrors(A.ctx, A.st, Date.now(), 60).length;
  const q = [{ id: 'a', t: `Ответить на ${goal} вопросов`, v: ans, n: goal, xp: 40 }];
  if (errs || fixed) q.push({ id: 'f', t: 'Исправить 3 ошибки', v: fixed, n: 3, xp: 30 });
  q.push({ id: 'r', t: 'Повторить 8 знакомых вопросов', v: rev, n: 8, xp: 30 }, { id: 's', t: 'Сессия от 10 вопросов на 90%+', v: good, n: 1, xp: 30 });
  return q;
}
function checkQuests() {
  const t = dayIdx(Date.now()); let qd = A.settings.qd; if (!qd || qd.d !== t) qd = A.settings.qd = { d: t, c: [] };
  const list = quests(); let got = 0, names = [];
  list.forEach((q) => { if (q.v >= q.n && !qd.c.includes(q.id)) { qd.c.push(q.id); got += q.xp; names.push(q.t); } });
  if (got) { if (list.every((q) => qd.c.includes(q.id)) && !qd.all) { qd.all = 1; got += 50; names.push('все задания дня'); } grantXP(got); toast(`Задание выполнено · +${got} XP`, 3000); }
}

function dgState() { const c = A.settings.cat, all = A.settings.dg || (A.settings.dg = {}); return all[c] || (all[c] = { used: [], rounds: 0, cycle: 0, hist: [] }); }


// ───────── напоминания ─────────
const remCfg = () => A.settings.rem || (A.settings.rem = { on: false, time: '19:00', last: '' });
const localKey = () => { const d = new Date(); return `${d.getFullYear()}-${d.getMonth() + 1}-${d.getDate()}`; };
const plu = (n, a, b, c) => { const m = n % 100, k = n % 10; return m > 10 && m < 15 ? c : k === 1 ? a : k > 1 && k < 5 ? b : c; };
function remTime() { const c = remCfg(), [h, m] = c.time.split(':').map(Number), n = new Date(); return n.getHours() * 60 + n.getMinutes() >= h * 60 + m; }
async function notify(title, body) {
  try {
    const reg = 'serviceWorker' in navigator ? await navigator.serviceWorker.getRegistration() : null;
    if (reg) { await reg.showNotification(title, { body, icon: 'icon-192.png', badge: 'icon-192.png', tag: 'pdd-rem' }); return true; }
    new Notification(title, { body, icon: 'icon-192.png' }); return true;
  } catch { return false; }
}
function remTick() {
  const c = remCfg(); if (!c.on || !A.ctx || !A.st) return;
  const due = progress(A.ctx, A.st, Date.now()).due;
  try { if (due) navigator.setAppBadge?.(due); else navigator.clearAppBadge?.(); } catch {}
  if (!remTime() || c.last === localKey() || due < 1 || today() >= MIN_DAY()) return;
  if ('Notification' in window && Notification.permission === 'granted')
    notify('Пора повторить ПДД', `К повтору ${due} ${plu(due, 'вопрос', 'вопроса', 'вопросов')}: это займёт пару минут.`).then((ok) => { if (ok) { c.last = localKey(); saveSettings(); } });
}
function remIcs() {
  const c = remCfg(), [h, m] = c.time.split(':'), d = new Date(), p = (n) => String(n).padStart(2, '0'), url = location.href.split('#')[0];
  const ics = ['BEGIN:VCALENDAR', 'VERSION:2.0', 'PRODID:-//PDD trainer//RU', 'BEGIN:VEVENT', `UID:pdd-reminder-${Date.now()}@pdd-trainer`, `DTSTAMP:${new Date().toISOString().replace(/[-:]|\.\d{3}/g, '')}`,
    `DTSTART:${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}T${p(h)}${p(m)}00`, 'DURATION:PT15M', 'RRULE:FREQ=DAILY', 'SUMMARY:Повторить вопросы ПДД', `DESCRIPTION:Откройте тренажёр: ${url}`, `URL:${url}`,
    'BEGIN:VALARM', 'ACTION:DISPLAY', 'DESCRIPTION:Повторить вопросы ПДД', 'TRIGGER:PT0M', 'END:VALARM', 'END:VEVENT', 'END:VCALENDAR'].join('\r\n');
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([ics], { type: 'text/calendar' })); a.download = 'pdd-napominanie.ics'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}

// ───────── данные ─────────
const dataCache = {};
async function loadCat(cat) {
  if (!dataCache[cat]) { const r = await fetch(`${cat}.json`); if (!r.ok) throw new Error('Не удалось загрузить базу вопросов'); dataCache[cat] = await r.json(); }
  A.ctx = prepare(dataCache[cat]); rebuild();
  A.imgs = null; A.imgP = fetch(`images-${cat}.json`).then((r) => r.json()).then((m) => { A.imgs = m; }).catch(() => { A.imgs = {}; });
}
function rebuild() {
  A.log = store.log(); setParams((A.settings.par || {})[A.settings.cat]?.par); A.st = replay(A.ctx, A.log);
  const n = store.nn(A.settings.cat);
  try { A.nn = n ? { model: MLP.fromJSON(n.model), meta: n.meta } : null; } catch { A.nn = null; }
  A.cache = {};
}
const probs = () => (A.cache.pc ||= computeProbs(A.ctx, A.st, Date.now(), A.nn));
const invalidate = () => { A.cache = {}; };

function record(ix, dp, ch, ms) {
  const u = A.ctx.units[ix], ok = ch === u.c, wasWrong = !!A.st.lastWrong[ix];
  const a = { q: u.id, t: Date.now(), ok: ok ? 1 : 0, ch, dp, ms: Math.min(ms, 120000), m: MODE[R.mode] || 's', s: R.sid, p: R.answered };
  A.log.push(a); applyAttempt(A.ctx, A.st, a); store.saveLog(A.log); invalidate();
  if (R.mode !== 'blitz') grantXP((ok ? (wasWrong ? 8 : 4) : 2) * skMult(skAlive()));
  touchStreak(); checkQuests();
  return ok;
}

// личные параметры памяти: пересчитываем раз в ~120 ответов (и по кнопке «Переобучить»)
function maybeFit(force = false) {
  const n = A.log.length, rec = (A.settings.par || {})[A.settings.cat], last = rec?.at || 0;
  if (n < 150 || (!force && n - last < 120)) return false;
  const r = fitParams(A.ctx, A.log, rec?.par);
  A.settings.par = { ...(A.settings.par || {}), [A.settings.cat]: { par: r.par, at: n, gain: r.gain } }; store.saveSettings(A.settings);
  setParams(r.par); A.st = replay(A.ctx, A.log); invalidate(); return true;
}
async function maybeTrain(force = false) {
  setTimeout(() => { try { if (maybeFit(force) && location.hash === '#/stats') route(); } catch (e) { console.warn(e); } }, 50);
  const n = A.log.length, last = A.nn?.meta.logLen || 0;
  if (A.training || (!force && (n < 40 || n - last < 25))) return;
  A.training = true;
  try {
    const r = await trainNN(A.ctx, A.log, { yieldFn: () => new Promise((res) => setTimeout(res, 0)) });
    if (r) { r.meta.logLen = n; A.nn = r; store.saveNN(A.settings.cat, { model: r.model.toJSON(), meta: r.meta }); invalidate(); if (force) toast('Нейросеть обновлена'); }
    else if (force) toast('Нужно хотя бы 40 ответов');
  } finally { A.training = false; if (location.hash === '#/stats') route(); }
}

// ───────── навигация ─────────
const TABS = [['home', 'Главная', 'home'], ['tickets', 'Билеты', 'ticket'], ['errors', 'Ошибки', 'err'], ['stats', 'Анализ', 'stats'], ['settings', 'Ещё', 'gear']];
let tabCur = null;
function renderTabs(cur) {
  const nav = $('#tabs');
  if (!nav.querySelector('.ind')) nav.innerHTML = TABS.map(([k, l, ic]) => `<a href="#/${k}" data-tab="${k}">${ICON[ic]}<span>${l}</span><i class="dot" hidden></i></a>`).join('') + '<b class="ind"></b>';
  const e = A.st ? unresolvedErrors(A.ctx, A.st, Date.now(), 60).length : 0;
  const dot = nav.querySelector('[data-tab=errors] .dot'); dot.hidden = !e; dot.textContent = e > 99 ? '99+' : e;
  nav.querySelectorAll('a').forEach((a) => a.classList.toggle('on', a.dataset.tab === cur));
  moveInd(cur);
}
/** Полоска «перетекает» к новому разделу: растягивается до него и сжимается. Только transform — без дёрганья, не выходит за панель. */
let indAnim = null;
function moveInd(cur) {
  const nav = $('#tabs'), ind = nav.querySelector('.ind'), a = nav.querySelector(`[data-tab=${cur}]`);
  if (!a || !a.offsetWidth) return;
  const W = 22, x1 = Math.round(a.offsetLeft + a.offsetWidth / 2 - W / 2);
  const tf = (x, k) => `translate3d(${x}px,0,0) scaleX(${k})`;
  let x0 = x1, k0 = 1;
  if (indAnim) { const r = ind.getBoundingClientRect(), n = nav.getBoundingClientRect(); x0 = r.left - n.left - nav.clientLeft; k0 = r.width / W; indAnim.cancel(); indAnim = null; }
  else if (ind.dataset.x) x0 = +ind.dataset.x;
  const animate = ind.dataset.x !== undefined && tabCur !== cur && A.settings.anim !== false && (x0 !== x1 || k0 !== 1);
  ind.dataset.x = x1; ind.style.transform = tf(x1, 1); tabCur = cur;
  if (!animate) return;
  const lo = Math.min(x0, x1), hi = Math.max(x0 + W * k0, x1 + W), mid = tf(lo, (hi - lo) / W);
  indAnim = ind.animate([{ transform: tf(x0, k0) }, { transform: mid, offset: 0.45, easing: 'cubic-bezier(.4,0,.2,1)' }, { transform: tf(x1, 1) }], { duration: 420, easing: 'cubic-bezier(.3,.7,.3,1)' });
  indAnim.onfinish = indAnim.oncancel = () => { indAnim = null; };
}
window.addEventListener('resize', () => { if (tabCur) { const c = tabCur; if (indAnim) { indAnim.cancel(); indAnim = null; } delete $('#tabs .ind').dataset.x; tabCur = null; moveInd(c); } });
document.fonts?.ready.then(() => { if (tabCur) { const c = tabCur; delete $('#tabs .ind').dataset.x; tabCur = null; moveInd(c); } });
function route() {
  if (!A.ctx) return;
  const name = (location.hash.replace('#/', '') || 'home').split('?')[0];
  const v = VIEWS[name] || VIEWS.home, cur = VIEWS[name] ? (name === 'frequent' ? 'errors' : (name === 'topics' || name === 'path') ? 'home' : name === 'report' ? 'stats' : name) : 'home';
  $('#app').innerHTML = v(); renderTabs(cur); window.scrollTo(0, 0); fx(); fontStatus();
}
/** Есть ли файлы TT Norms Pro: шрифт коммерческий, в архив я его не кладу — файлы добавляете вы. */
function fontStatus() {
  const el = $('#fontst'); if (!el || !document.fonts) return;
  const no = () => { el.textContent = 'Файлы TT Norms Pro не найдены. Загрузите TTNormsPro-Regular.woff2, -Medium, -Bold и другие рядом с index.html. Пока используется системный шрифт.'; };
  document.fonts.load('400 16px "TT Norms Pro"').then((r) => { if (r.length) el.textContent = 'TT Norms Pro загружен.'; else no(); }, no);
}

const errSeg = (cur) => `<div class="seg" style="margin:10px 0 14px"><button data-act="go" data-to="errors" class="${cur === 'errors' ? 'on' : ''}">Очередь</button><button data-act="go" data-to="frequent" class="${cur === 'frequent' ? 'on' : ''}">Частые → билет</button></div>`;
const tile = (cls, ic, title, sub, act, data = '') => `<button class="tile" data-act="${act}" ${data}><div class="ico ${cls}">${ICON[ic]}</div><div><b>${title}</b><span>${sub}</span></div></button>`;

// ───────── экраны ─────────
const GOLD_TODAY = ['Это уже мощь! Норма выполнена трижды', 'Тройная норма — вы в потоке!', 'Феноменальная усидчивость: ×3 к плану', 'Вот это рвение! Так экзамен точно сдаётся'];
const GOLD_PASS = ['Практически без шансов на ошибку — вы готовы!', 'Уровень «отлично»: экзамен в кармане', 'Теория выучена на золото', 'Безупречная подготовка — смело на экзамен'];
const pick = (a) => a[new Date().getDate() % a.length];
const goldCls = (on) => on ? 'glow gold' : '';
const rng = (r) => r ? `вероятно ${pct(r.lo)}–${pct(r.hi)}% · ` : '';
const VIEWS = {
  home() {
    const { ctx, st } = A, now = Date.now(), pg = progress(ctx, st, now), pc = probs();
    const sim = examReadiness(ctx, pc), first = st.glob.n < 20, rg = first ? null : readinessRange(ctx, st, pc, now);
    const cov = st.seen / ctx.N, conf = cov < 0.2 ? 'оценка пока грубая' : cov < 0.6 ? 'оценка средней точности' : 'оценка надёжная';
    const rc = remCfg(), dueN = pg.due, ban = rc.on && remTime() && dueN > 0 && today() < MIN_DAY() ? `<div class="card mt rem"><div class="row sp"><div><b>Пора повторить</b><p class="muted small">К повтору ${dueN} ${plu(dueN, 'вопрос', 'вопроса', 'вопросов')}: ещё не засчитано сегодняшнее занятие.</p></div><button class="btn small" data-act="start" data-mode="review">Начать</button></div></div>` : '';
    const td = today(), goal = A.settings.goal, alive = skAlive(), lvl = LV(A.settings.xp || 0), qs = quests(), qd = A.settings.qd, qdone = qs.filter((q) => qd && qd.d === dayIdx(Date.now()) && qd.c.includes(q.id)).length;
    return `<div class="row sp"><div><h1>ПДД · тренажёр</h1><p class="muted small">Категории ${A.settings.cat === 'ab' ? 'A, B, M' : 'C, D'} · ${ctx.N} вопросов</p></div>
      <div class="row" style="gap:6px"><button class="chip" data-act="go" data-to="path" title="Уровень, задания и награды">Ур. ${lvl}</button><button class="chip" data-act="go" data-to="path" title="Серия дней">${flameSvg(alive > 0, 18)}${alive ? alive + ' дн.' : 'серия 0'}</button></div></div>
    ${ban}
    <div class="card mt ${!first && sim.pass > 0.98 ? goldCls(1) : !first && sim.pass > 0.75 ? 'glow' : ''}"><div class="row" style="gap:16px">${ring(first ? 0 : sim.pass, sim.pass > 0.98 ? 'var(--gold)' : sim.pass > 0.75 ? 'var(--lime)' : sim.pass > 0.4 ? 'var(--orange)' : 'var(--rasp)')}
      <div class="grow"><b>Шанс сдать теорию</b>${!first && sim.pass > 0.98 ? `<p class="praise">★ ${pick(GOLD_PASS)}</p>` : ''}<p class="muted small">${first ? 'Ответьте на 20 вопросов — алгоритм оценит ваш уровень.' : `${rng(rg)}В среднем ${sim.errors.toFixed(1)} ош. на билет · изучено ${pct(cov)}% базы · ${conf}`}</p></div></div>
      <button class="btn block mt" data-act="start" data-mode="${first ? 'diag' : 'smart'}">${first ? 'Пройти диагностику' : 'Умная тренировка'}</button></div>
    <div class="card ${td >= 3 * goal ? goldCls(1) : td >= goal ? 'glow' : ''}"><div class="row sp"><b>Сегодня</b><span class="small ${td >= 3 * goal ? 'gtxt' : td >= goal ? 'pass' : 'muted'}">${td >= 3 * goal ? '★ ×3 нормы · ' : td >= goal ? 'норма выполнена · ' : ''}${td} / ${goal} ответов</span></div>${td >= 3 * goal ? `<p class="praise">${pick(GOLD_TODAY)}</p>` : ''}<div class="bar mt"><i style="width:${Math.min(100, 100 * td / goal)}%"></i></div>
      <div class="row mt" style="flex-wrap:wrap"><span class="chip">к повтору: ${pg.due}</span><span class="chip">ошибок: ${pg.errors}</span><span class="chip">выучено: ${pg.mastered}</span><span class="chip" title="3 верных подряд — вопрос откладывается">отложено: ${pg.deferred}</span><span class="chip">новых: ${ctx.N - st.seen}</span><button class="chip" data-act="go" data-to="path">задания: ${qdone}/${qs.length}</button></div></div>
    <h2>Режимы</h2><div class="grid2">
      ${tile('c-lime', 'bolt', 'Умная тренировка', 'Подбор под ваши ошибки', 'start', 'data-mode="smart"')}
      ${tile('c-rasp', 'flag', 'Экзамен', '20 вопросов, 20 минут', 'exam')}
      ${tile('c-teal', 'cards', 'Карточки', 'Вспомни → проверь себя', 'start', 'data-mode="cards"')}
      ${tile('c-org', 'timer', 'Блиц', '12 секунд на вопрос, комбо', 'start', 'data-mode="blitz"')}
      ${tile('c-blue', 'ticket', 'Билеты', '40 официальных билетов', 'go', 'data-to="tickets"')}
      ${tile('c-teal', 'book', 'Темы', `${ctx.nT} разделов`, 'go', 'data-to="topics"')}
      ${tile('c-rasp', 'err', 'Частые ошибки', 'Один билет из самых трудных', 'go', 'data-to="frequent"')}
      ${tile('c-org', 'err', 'Работа над ошибками', `${pg.errors} в очереди`, 'start', 'data-mode="errors"')}
      ${tile('c-lime', 'target', 'Диагностика ×100', '100 вопросов по всем темам', 'start', 'data-mode="diag100"')}
      ${tile('c-blue', 'redo', 'Повторение', `${pg.due} пора освежить`, 'start', 'data-mode="review"')}
      ${tile('c-lime', 'stats', 'Анализ', 'Слабые места и прогноз', 'go', 'data-to="stats"')}
    </div>`;
  },

  tickets() {
    const pg = progress(A.ctx, A.st, Date.now()), sel = A.sel;
    const cells = Object.keys(A.ctx.tickets).map(Number).map((t) => {
      const x = pg.tickets[t], bad = x.answered - x.ok > 0 && x.answered === 20;
      return `<button class="tcell ${bad ? 'bad' : ''}" data-act="pick" data-t="${t}" aria-label="Билет ${t}: верно ${x.ok} из 20">${t}<i><b style="width:${x.ok * 5}%;display:block"></b></i></button>`;
    }).join('');
    return `<h1>Билеты</h1><p class="muted">Полоска — сколько вопросов билета вы знаете сейчас.</p>
    ${sel ? `<div class="card"><b>Билет ${sel}</b><div class="row mt"><button class="btn grow" data-act="start" data-mode="ticket" data-t="${sel}">Учить с разбором</button><button class="btn ghost grow" data-act="exam" data-t="${sel}">Экзамен</button></div></div><div class="mt"></div>` : ''}
    <div class="tgrid">${cells}</div>
    <button class="btn ghost block mt" data-act="exam">Случайный экзамен</button>`;
  },

  topics() {
    const pg = progress(A.ctx, A.st, Date.now()), rows = pg.topics.map((m, i) => ({ m, i })).sort((a, b) => (b.m.n - a.m.n));
    return `<div class="row"><button class="btn ghost small" data-act="go" data-to="home">‹ Назад</button></div><h1>Темы</h1><p class="muted">Нажмите на тему — получите тренировку только по ней.</p>
    <div class="card list" style="padding:6px 14px">${rows.map(({ m, i }) => `<button class="li" data-act="start" data-mode="topic" data-topic="${i}"><div class="t">${esc(A.ctx.topics[i])}<small>${m.seen}/${m.n} встречено${m.att ? ` · верных ${pct(m.a / m.att)}%` : ''}</small><div class="bar mt" style="margin-top:6px"><i style="width:${100 * m.mastered / m.n}%"></i></div></div><span class="muted">›</span></button>`).join('')}</div>`;
  },

  errors() {
    const { ctx, st } = A, list = unresolvedErrors(ctx, st, Date.now(), 60).sort((a, b) => st.last[b] - st.last[a]);
    if (!list.length) return `<h1>Ошибки</h1>${errSeg('errors')}<div class="card"><b>Очередь пуста</b><p class="muted">Здесь появятся вопросы, на которые вы ответили неверно. Они исчезают после верного ответа.</p></div>`;
    return `<h1>Ошибки</h1>${errSeg('errors')}<p class="muted">Неисправленных: ${list.length}</p><button class="btn block" data-act="start" data-mode="errors">Работа над ошибками</button>
    <div class="card list mt" style="padding:6px 14px">${list.slice(0, 40).map((ix) => { const u = ctx.units[ix]; return `<div class="li"><div class="t">${esc(u.q)}<small>${esc(ctx.topics[u.tp[0]])}${st.lapses[ix] > 1 ? ` · ошибок: ${st.lapses[ix]}` : ''}</small></div></div>`; }).join('')}</div>`;
  },

  frequent() {
    const { ctx, st } = A, rows = frequentErrors(ctx, st, Date.now(), probs(), 20);
    if (rows.length < 3) return `<h1>Ошибки</h1>${errSeg('frequent')}<div class="card"><b>Пока мало данных</b><p class="muted">Здесь соберётся билет из 20 вопросов, на которых вы ошибаетесь чаще всего. Нужно хотя бы 3 вопроса с ошибками.</p></div>`;
    return `<h1>Ошибки</h1>${errSeg('frequent')}<div class="card"><b>Ваш билет частых ошибок</b><p class="muted small">${rows.length} вопросов: чаще всего неверные, свежие и повторные провалы. Билет обновляется по мере занятий.</p>
      <div class="row mt"><button class="btn grow" data-act="start" data-mode="freq">Учить с разбором</button><button class="btn ghost grow" data-act="start" data-mode="freqx">Как экзамен</button></div></div>
    <div class="card list mt" style="padding:6px 14px">${rows.map((r, i) => { const u = ctx.units[r.ix]; return `<div class="li"><span class="chip">${i + 1}</span><div class="t">${esc(u.q)}<small>${esc(ctx.topics[u.tp[0]])} · ошибок ${r.wrong} из ${r.n}</small><div class="bar rasp" style="margin-top:6px"><i style="width:${100 * r.wrong / r.n}%"></i></div></div></div>`; }).join('')}</div>`;
  },

  path() {
    const xp = A.settings.xp || 0, l = LV(xp), lo = LV_XP(l), hi = LV_XP(l + 1), s = skState(), alive = skAlive(), now = Date.now();
    const td = today(), need = MIN_DAY(), mult = skMult(alive), qs = quests(), qd = A.settings.qd, done = (q) => qd && qd.d === dayIdx(now) && qd.c.includes(q.id);
    const nextMs = (Math.floor(alive / 7) + 1) * 7, ms = [7, 14, 21, 30].map((d) => `<span class="chip ${alive >= d ? 'on' : ''}">${d} дн.</span>`).join('');
    return `<div class="row sp"><h1>Путь</h1><button class="btn small ghost" data-act="go" data-to="home">Назад</button></div>
    <div class="card"><div class="row sp"><div><span class="muted small">Уровень</span><div class="big" style="font-size:40px">${l}</div></div><div style="text-align:right"><b>${lvTitle(l)}</b><p class="muted small">${xp} XP</p></div></div>
      <div class="bar mt"><i style="width:${100 * (xp - lo) / (hi - lo)}%"></i></div><p class="muted small mt">До уровня ${l + 1}: ${hi - xp} XP${(l + 1) % 2 === 0 ? ' · награда: заморозка серии' : ''}</p></div>
    <div class="card"><div class="row" style="gap:14px">${flameSvg(alive > 0, 54)}<div class="grow"><div class="big" style="font-size:34px">${alive}<span class="muted small" style="margin-left:8px">дн. подряд</span></div><p class="muted small">Рекорд: ${s.best} дн.</p></div>
      <div class="frz" title="Заморозки пропущенных дней">${Array.from({ length: MAX_FREEZE }, (_, i) => `<span class="${i < s.fr ? 'on' : ''}">${ICON.snow}</span>`).join('')}</div></div>
      <div class="bar rasp mt"><i style="width:${Math.min(100, 100 * td / need)}%"></i></div>
      <p class="muted small mt">${td >= need ? 'Сегодня серия засчитана.' : `Серия засчитывается от ${need} ответов за день: сегодня ${td}.`}${alive >= 7 ? ` Бонус серии: ×${mult.toFixed(1)} к XP.` : ''}</p>
      <div class="row mt" style="flex-wrap:wrap">${ms}</div><p class="muted small mt">Следующая веха — ${nextMs} дн.: +50 XP и заморозка.</p></div>
    <h2>Задания на сегодня</h2><div class="card">${qs.map((q) => `<div class="qs ${done(q) ? 'done' : ''}"><div class="row sp"><span>${done(q) ? ICON.check.replace('<svg', '<svg width="16" height="16"') : ''} ${esc(q.t)}</span><span class="muted small">+${q.xp} XP</span></div><div class="bar mt"><i style="width:${Math.min(100, 100 * q.v / q.n)}%"></i></div><span class="muted small">${Math.min(q.v, q.n)} / ${q.n}</span></div>`).join('')}
      <p class="muted small mt">Все задания дня — ещё +50 XP.</p></div>
    <h2>Зачем это нужно</h2><div class="card muted small"><p><b>Серия.</b> Знания держатся на регулярных повторах: алгоритм выбирает вопросы по тому, что вы начали забывать. Пропуск дня сбивает расписание повторов, поэтому серия — это страховка от пропусков, а не украшение.</p>
      <p><b>Заморозка</b> закрывает пропущенный день, чтобы серия не сгорела. Даётся за каждые 7 дней серии и за каждый чётный уровень, хранится до ${MAX_FREEZE}.</p>
      <p><b>XP</b> начисляется за любую учёбу: 2 за ответ, 4 за верный, 8 за верный ответ на вопрос, где вы ошибались. Серия 7 / 14 / 21 дней даёт ×1.1 / ×1.2 / ×1.3. Большая диагностика — +100 XP.</p></div>`;
  },
  report() {
    const now = Date.now(), W = 7 * DAY, ctx = A.ctx, log = A.log, ixOf = new Map(ctx.units.map((u, i) => [u.id, i]));
    const per = (a, b) => log.filter((x) => x.t > a && x.t <= b), cur = per(now - W, now), prev = per(now - 2 * W, now - W);
    const stat = (l) => { const n = l.length, ok = l.reduce((a, x) => a + x.ok, 0), ms = median(l.filter((x) => x.ms > 0).map((x) => x.ms)); return { n, acc: n ? ok / n : null, days: new Set(l.map((x) => dayIdx(x.t))).size, ms: ms || null }; };
    const c = stat(cur), p = stat(prev);
    const arrow = (a, b, up, unit = '', f = (v) => Math.round(v)) => { if (a == null || b == null) return '<span class="muted small">—</span>'; const d = a - b; if (Math.abs(d) < (unit === '%' ? 0.5 : 0.05)) return '<span class="muted small">без изменений</span>'; const good = up ? d > 0 : d < 0; return `<span class="${good ? 'pass' : 'fail'} small">${d > 0 ? '▲' : '▼'} ${d > 0 ? '+' : '−'}${f(Math.abs(d))}${unit}</span>`; };
    const row = (name, v, was, arr) => `<div class="li"><div class="t">${name}<small>${was}</small></div><div style="text-align:right"><b>${v}</b><br>${arr}</div></div>`;
    // шанс сдать неделю назад и сейчас: обе оценки без нейросети, чтобы сравнение было честным
    const before = log.filter((x) => x.t <= now - W); let pa = null, pn = null;
    if (before.length >= 20) { pa = examReadiness(ctx, computeProbs(ctx, replay(ctx, before), now - W, null)).pass * 100; }
    if (log.length >= 20) pn = examReadiness(ctx, computeProbs(ctx, A.st, now, null)).pass * 100;
    // темы
    const tp = (l) => { const m = {}; l.forEach((x) => { const i = ixOf.get(x.q); if (i === undefined) return; const t = ctx.units[i].tp[0], o = m[t] || (m[t] = { n: 0, ok: 0 }); o.n++; o.ok += x.ok; }); return m; };
    const tc = tp(cur), tpv = tp(prev), better = [], worse = [], weak = [];
    Object.keys(tc).forEach((t) => { const a = tc[t], b = tpv[t]; if (a.n < 4) return; const ac = a.ok / a.n; if (ac < 0.6) weak.push([t, ac, a.n]); if (b && b.n >= 3) { const d = ac - b.ok / b.n; if (d >= 0.15) better.push([t, d, a.n]); else if (d <= -0.15) worse.push([t, d, a.n]); } });
    const list = (arr, cls, fmt) => arr.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 4).map(([t, v, n]) => `<div class="li"><div class="t">${esc(ctx.topics[t])}<small>${n} ${plu(n, 'ответ', 'ответа', 'ответов')} за неделю</small></div><b class="${cls}">${fmt(v)}</b></div>`).join('');
    const sec = (ms) => (ms / 1000).toFixed(1) + ' с';
    let text = '';
    if (!c.n) text = 'На этой неделе вы не занимались. Даже 10 вопросов в день возвращают серию и обновляют расписание повторов.';
    else {
      text = `За неделю вы ответили на ${c.n} ${plu(c.n, 'вопрос', 'вопроса', 'вопросов')}${p.n ? ` (неделей ранее — ${p.n})` : ''}, точность ${pct(c.acc)}%.`;
      if (pa != null && pn != null) text += ` Шанс сдать ${pn - pa >= 1 ? 'вырос' : pn - pa <= -1 ? 'снизился' : 'почти не изменился'}: ${Math.round(pa)}% → ${Math.round(pn)}%.`;
      if (better.length) text += ` Лучше всего подтянулась тема «${ctx.topics[better.sort((a, b) => b[1] - a[1])[0][0]]}».`;
      if (worse.length) text += ` Просела тема «${ctx.topics[worse.sort((a, b) => a[1] - b[1])[0][0]]}»: загляните в неё.`;
    }
    return `<div class="row sp"><h1>Отчёт за неделю</h1><button class="btn small ghost" data-act="go" data-to="stats">Назад</button></div>
    <p class="muted small">${new Date(now - W).toLocaleDateString('ru-RU', { day: 'numeric', month: 'long' })} — ${new Date(now).toLocaleDateString('ru-RU', { day: 'numeric', month: 'long' })}, сравнение с неделей до этого</p>
    <div class="card"><p>${text}</p></div>
    <div class="card list" style="padding:6px 14px">
      ${row('Шанс сдать', pn == null ? '—' : Math.round(pn) + '%', pa == null ? 'неделю назад данных мало' : 'неделю назад: ' + Math.round(pa) + '%', arrow(pn, pa, true, ' п.п.'))}
      ${row('Ответов', c.n, 'раньше: ' + p.n, arrow(c.n, p.n, true))}
      ${row('Точность', c.acc == null ? '—' : pct(c.acc) + '%', p.acc == null ? 'раньше данных нет' : 'раньше: ' + pct(p.acc) + '%', arrow(c.acc == null ? null : c.acc * 100, p.acc == null ? null : p.acc * 100, true, '%'))}
      ${row('Дней с занятиями', c.days + ' из 7', 'раньше: ' + p.days, arrow(c.days, p.days, true))}
      ${row('Скорость ответа', c.ms ? sec(c.ms) : '—', p.ms ? 'раньше: ' + sec(p.ms) : 'раньше данных нет', arrow(c.ms, p.ms, false, ' с', (v) => (v / 1000).toFixed(1)))}</div>
    ${better.length ? `<h2>Подтянулись</h2><div class="card list" style="padding:6px 14px">${list(better, 'pass', (v) => '+' + Math.round(v * 100) + ' п.п.')}</div>` : ''}
    ${worse.length ? `<h2>Просели</h2><div class="card list" style="padding:6px 14px">${list(worse, 'fail', (v) => '−' + Math.round(-v * 100) + ' п.п.')}</div>` : ''}
    ${weak.length ? `<h2>Слабые сейчас</h2><div class="card list" style="padding:6px 14px">${list(weak, 'fail', (v) => Math.round(v * 100) + '%')}</div>` : ''}
    <p class="muted small mt">Скорость считается по медиане времени ответа. Шанс сдать здесь считается без нейросети и за обе недели одинаково, чтобы сравнение было честным.</p>`;
  },
  stats() {
    const { ctx, st } = A, now = Date.now();
    const pg = progress(ctx, st, now), an = analyze(ctx, st, now), pc = probs(), sim = examReadiness(ctx, pc);
    // динамика по занятиям
    const by = new Map(); st.attempts.forEach((a) => { if (a.s) { const x = by.get(a.s) || { n: 0, ok: 0 }; x.n++; x.ok += a.ok; by.set(a.s, x); } });
    const pts = [...by.values()].filter((x) => x.n >= 5).slice(-24).map((x) => x.ok / x.n);
    let chart = '<p class="muted small">Появится после нескольких занятий.</p>';
    if (pts.length >= 2) {
      const W = 320, H = 120, px = (i) => 14 + (i * (W - 28)) / (pts.length - 1), py = (v) => 10 + (1 - v) * (H - 28);
      chart = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Точность по занятиям"><line x1="14" x2="${W - 14}" y1="${py(0.9)}" y2="${py(0.9)}" stroke="var(--line)" stroke-dasharray="4 4"/><text x="${W - 14}" y="${py(0.9) - 4}" text-anchor="end">порог 90%</text>
        <polyline fill="none" stroke="var(--ok)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="${pts.map((v, i) => `${px(i).toFixed(1)},${py(v).toFixed(1)}`).join(' ')}"/>
        ${pts.map((v, i) => `<circle cx="${px(i).toFixed(1)}" cy="${py(v).toFixed(1)}" r="3.2" fill="var(--ok)" stroke="var(--bg)" stroke-width="2"><title>Занятие ${i + 1}: ${pct(v)}%</title></circle>`).join('')}
        <text x="14" y="${H - 4}">старые</text><text x="${W - 14}" y="${H - 4}" text-anchor="end">новые</text></svg>`;
    }
    const meta = A.nn?.meta, w = nnWeight(meta);
    const icon = { warn: '!', info: 'i', good: '✓' };
    const ins = an.enough ? an.insights.map((x) => `<div class="card ins ${x.level}"><div class="m">${icon[x.level]}</div><div><b>${esc(x.title)}</b><span class="muted">${esc(x.text)}</span>${x.action ? `<div class="mt"><button class="btn small ghost" data-act="start" data-mode="${x.action.type === 'topic' ? 'topic' : 'errors'}" ${x.action.topic !== undefined ? `data-topic="${x.action.topic}"` : ''}>Потренировать</button></div>` : ''}</div></div>`).join('') || '<div class="card muted">Явных проблем не найдено — продолжайте.</div>' : '<div class="card muted">Нужно хотя бы 15 ответов, чтобы искать закономерности.</div>';
    const weakTbl = an.lift.weak?.length ? `<div class="card list" style="padding:6px 14px">${an.lift.weak.slice(0, 8).map((r) => `<div class="li"><div class="t">${esc(r.label)}<small>${r.e} ошибок из ${r.n} · в ${r.lift.toFixed(1)}× чаще среднего</small></div><b class="fail">${pct(r.rate)}%</b></div>`).join('')}</div>` : '';
    const ai = A.settings.provider !== 'none' && A.settings.key;
    return `<div class="row sp"><h1>Анализ</h1><button class="btn small ghost" data-act="go" data-to="report">Отчёт за неделю</button></div>
    <div class="card ${sim.pass > 0.98 ? goldCls(1) : sim.pass > 0.75 ? 'glow' : ''}"><div class="row" style="gap:16px">${ring(sim.pass, sim.pass > 0.98 ? 'var(--gold)' : sim.pass > 0.75 ? 'var(--lime)' : sim.pass > 0.4 ? 'var(--orange)' : 'var(--rasp)')}<div class="grow"><b>Шанс сдать</b>${sim.pass > 0.98 ? `<p class="praise">★ ${pick(GOLD_PASS)}</p>` : ''}<p class="muted small">Точный расчёт по текущей оценке каждого вопроса, с правилами «+5 вопросов за ошибку». Ожидаемо ${sim.errors.toFixed(1)} ошибки на билет.</p></div></div>
      <div class="row mt small muted" style="flex-wrap:wrap"><span class="chip">выучено ${pg.mastered}</span><span class="chip">в процессе ${pg.learning}</span><span class="chip">не встречались ${ctx.N - pg.seen}</span></div></div>
    <h2>Динамика</h2><div class="card">${chart}</div>
    <h2>Что показывает анализ ошибок</h2>${ins}${weakTbl ? '<h2>Слабые места в цифрах</h2>' + weakTbl : ''}
    <h2>Ваши параметры памяти</h2><div class="card">${(() => { const r = (A.settings.par || {})[A.settings.cat]; if (!r) return '<p class="muted small">Подберутся автоматически после 150 ответов: скорость забывания, эффект разбора ошибок, склонность к случайным промахам и влияние скорости ответа.</p>'; const p = r.par, f = (v) => (v >= 1 ? '×' + v.toFixed(1) : '×' + v.toFixed(2));
      return `<p>Забываете ${p.fz > 1.15 ? 'медленнее' : p.fz < 0.87 ? 'быстрее' : 'как обычно'} типичного ученика (${f(p.fz)}). Разбор ошибки закрепляется ${p.learn > 0.35 ? 'лучше' : p.learn < 0.25 ? 'слабее' : 'как у большинства'}, повторы укрепляют память ${p.gf > 1.15 ? 'сильнее' : p.gf < 0.87 ? 'слабее' : 'обычно'}.</p><p class="muted small">Подбор по ${r.at} ответам${r.gain > 0.001 ? `, прогноз стал точнее на ${(r.gain * 100).toFixed(1)}%` : ', заметной разницы с типичным учеником нет'}. Обновляется каждые ~120 ответов.${p.lat > 0 ? ' Скорость ответа учитывается: быстрый верный ответ считается более надёжным.' : ''}</p>`; })()}</div>
    <h2>Нейросеть</h2><div class="card"><p>${meta ? `Обучена на ${meta.n} ваших ответах. ${meta.auc != null ? `Качество на отложенных ответах: AUC ${meta.auc.toFixed(2)} (0.5 — угадывание). Влияет на подбор с весом ${pct(w)}%.` : 'Качество пока не проверено.'}` : 'Ещё не обучена: нужно хотя бы 40 ответов.'}</p>
      <p class="muted small">Небольшая сеть работает прямо в браузере и учится только на ваших ответах. Если её прогнозы не лучше угадывания, вес автоматически снижается до нуля.</p>
      <div class="row mt" style="flex-wrap:wrap"><button class="btn small ghost" data-act="train" ${A.training ? 'disabled' : ''}>${A.training ? 'Обучается…' : 'Переобучить'}</button><button class="btn small" data-act="start" data-mode="diag100">Диагностика ×100</button></div>
      <p class="muted small mt">Диагностика: 100 новых для вас вопросов по всем темам, без подсказок. Раунды не повторяются, а после каждого модель переобучается — чем больше раундов, тем точнее прогноз. ${dgState().rounds ? `Пройдено раундов: ${dgState().rounds}.` : ''}</p></div>
    <h2>План от ИИ</h2><div class="card"><p class="muted small">Отправляет в ИИ только обезличенную сводку (темы и проценты), без ваших ответов.</p>${ai ? '<button class="btn small mt" data-act="coach">Составить план на неделю</button><div id="coachBox" class="ai mt"></div>' : '<p class="muted small">Нужен ключ в «Ещё → ИИ-помощник».</p>'}</div>`;
  },

  settings() {
    const s = A.settings, seg = (k, o) => `<div class="seg" data-seg="${k}">${o.map(([v, l]) => `<button data-v="${v}" class="${String(s[k]) === String(v) ? 'on' : ''}">${l}</button>`).join('')}</div>`;
    const sel = (k, opts) => `<select data-set="${k}">${opts.map(([v, l]) => `<option value="${v}" ${String(s[k]) === String(v) ? 'selected' : ''}>${l}</option>`).join('')}</select>`;
    let ai_ = 0; const AI_ = { study: ['book', 'c-lime'], look: ['palette', 'c-rasp'], rem: ['bell', 'c-org'], ai: ['spark', 'c-blue'], data: ['db', 'c-teal'], about: ['info', 'c-blue'] };
    const acc = (id, t, h) => `<details class="acc" data-acc="${id}" style="--i:${ai_++}" ${A.open.has(id) ? 'open' : ''}><summary><div class="ico ${AI_[id][1]}">${ICON[AI_[id][0]]}</div><span>${t}</span><i></i></summary><div class="accb"><div class="acci">${h}</div></div></details>`;
    return `<h1>Настройки</h1>
    ${acc('study','Обучение',`<label class="f" style="margin-top:0">Комплект билетов</label><div class="seg" data-seg="cat"><button data-v="ab" class="${s.cat === 'ab' ? 'on' : ''}">A, B, M</button><button data-v="cd" class="${s.cat === 'cd' ? 'on' : ''}">C, D</button></div>
      <label class="f">Цель на день</label>${sel('goal', [[20, '20 ответов'], [40, '40 ответов'], [60, '60 ответов'], [100, '100 ответов']])}
      <label class="f">Подтверждать ответ кнопкой</label>${seg('confirm', [[false, 'Выкл — сразу по нажатию'], [true, 'Вкл']])}
      <label class="f">Виброотклик</label>${seg('haptic', [[true, 'Вкл'], [false, 'Выкл']])}
      <button class="btn small ghost mt" data-act="hapt">Проверить вибрацию</button>
      <p class="muted small">${navigator.vibrate ? 'Короткая вибрация при нажатиях, верном и неверном ответе.' : 'Этот браузер не даёт прямой вибрации. На iPhone с iOS 18 и новее отклик идёт через системный тактильный «тик»: он работает, если включено «Настройки → Звуки, тактильные сигналы → Системные тактильные сигналы».'}</p>
      <label class="f">Перемешивать варианты ответов (в тренировке)</label>${sel('shuffle', [[true, 'Да — чтобы не запоминать позицию'], [false, 'Нет — как в билете']])}`)}
    ${acc('look','Оформление',`
      <label class="f" style="margin-top:0">Тема</label>${seg('theme', [['dark', 'Тёмная'], ['light', 'Светлая'], ['classic', 'Классика']])}
      <label class="f">Акцентный цвет</label><div class="sw">${ACCENTS.map(([c, n]) => `<button class="swb ${s.accent === c ? 'on' : ''}" style="background:${c}" data-act="accent" data-c="${c}" aria-label="${n}"></button>`).join('')}<button class="swb custom ${s.accent && !ACCENTS.some((a) => a[0] === s.accent) ? 'on' : ''}" data-act="custcol" aria-label="Свой цвет"></button>${s.accent ? '<button class="btn small ghost" data-act="accent" data-c="">Сбросить</button>' : ''}</div>
      <div class="cpanel" id="cpanel" ${A.custOpen ? '' : 'hidden'}>${(() => { const [h, sa, l] = hslOf(s.accent || DEF_ACC[s.theme]); A.hsl = [h, sa, l];
        return [['h', 'Оттенок', 0, 360, h], ['s', 'Насыщенность', 20, 100, sa], ['l', 'Яркость', 30, 80, l]].map(([k, n, mn, mx, v]) => `<div class="cr"><span>${n}</span><input type="range" min="${mn}" max="${mx}" value="${v}" data-hsl="${k}" class="hs-${k}"></div>`).join('') + `<div class="row mt"><span class="cprev" id="cprev" style="background:${s.accent || DEF_ACC[s.theme]}"></span><b id="chex">${(s.accent || DEF_ACC[s.theme]).toUpperCase()}</b></div>`; })()}</div>
      <label class="f">Объём иконок</label><div class="rng"><input type="range" min="0" max="100" value="${s.vol ?? 70}" data-range="vol"><output>${s.vol ?? 70}%</output></div>
      <label class="f">Прозрачность блоков (размытие остаётся)</label><div class="rng"><input type="range" min="0" max="85" value="${s.glass ?? { dark: 40, light: 28, classic: 22 }[s.theme]}" data-range="glass"><output>${s.glass ?? { dark: 40, light: 28, classic: 22 }[s.theme]}%</output></div>
      <label class="f">Градиент на кнопках</label>${seg('btngrad', [[true, 'Вкл'], [false, 'Выкл']])}
      <label class="f">Цвет иконок</label>${seg('ico', [['color', 'Цветные'], ['accent', 'Акцент'], ['dark', 'Тёмные']])}
      <label class="f">Значки на фоне</label>${seg('pattern', [[true, 'Вкл'], [false, 'Выкл']])}
      <label class="f">Скругления</label>${seg('radius', [['s', 'Мелкие'], ['m', 'Средние'], ['l', 'Крупные']])}
      <label class="f">Шрифт</label>${seg('font', [['norms', 'TT Norms Pro'], ['system', 'Системный'], ['round', 'Округлый'], ['serif', 'С засечками']])}
      <p class="muted small" id="fontst">${s.font === 'norms' || !s.font ? 'Проверяю файлы шрифта…' : ''}</p>
      <label class="f">Размер текста</label>${seg('fs', [['s', 'Меньше'], ['m', 'Обычный'], ['l', 'Больше']])}
      <label class="f">Анимации</label>${seg('anim', [[true, 'Вкл'], [false, 'Выкл']])}`)}
    ${acc('rem','Напоминания',`${(() => { const c = remCfg(), perm = 'Notification' in window ? Notification.permission : 'none';
      return `<label class="f" style="margin-top:0">Напоминать о повторе</label><div class="seg"><button data-act="remon" data-v="1" class="${c.on ? 'on' : ''}">Вкл</button><button data-act="remon" data-v="0" class="${c.on ? '' : 'on'}">Выкл</button></div>
      <label class="f">Время</label><input type="time" value="${c.time}" data-rem="time">
      <div class="row mt" style="flex-wrap:wrap"><button class="btn small ghost" data-act="remperm">Разрешить уведомления</button><button class="btn small ghost" data-act="remics">Добавить в календарь</button></div>
      <p class="muted small mt">${perm === 'granted' ? 'Уведомления разрешены.' : perm === 'denied' ? 'Уведомления заблокированы в настройках браузера.' : perm === 'none' ? 'Этот браузер не поддерживает уведомления.' : 'Уведомления ещё не разрешены.'} Сайт не может присылать их, когда закрыт: напоминание придёт, если страница открыта или добавлена на экран «Домой». Чтобы напоминание приходило всегда, добавьте событие в календарь телефона. Оно будет повторяться каждый день.</p>`; })()}`)}
    ${acc('ai','ИИ-помощник',`<p class="muted small">Подробные разборы ошибок «простыми словами» и план на неделю. Ключ хранится только в этом браузере и уходит напрямую провайдеру. Без ключа работают официальные пояснения и локальный анализ.</p>
      <label class="f">Провайдер</label>${sel('provider', [['none', 'Не использовать'], ['anthropic', 'Anthropic (Claude)'], ['openai', 'OpenAI-совместимый API']])}
      <label class="f">API-ключ</label><input type="password" data-set="key" value="${esc(s.key)}" autocomplete="off" placeholder="sk-…">
      <label class="f">Модель</label><input type="text" data-set="model" value="${esc(s.model)}">
      ${s.provider === 'openai' ? `<label class="f">Базовый URL</label><input type="text" data-set="base" value="${esc(s.base)}">` : ''}`)}
    ${acc('data','Прогресс и данные',`<p class="muted small">Прогресс хранится в браузере. Чтобы перенести на другое устройство, сохраните файл и загрузите его там.</p>
      <div class="row mt" style="flex-wrap:wrap"><button class="btn small ghost" data-act="export">Сохранить в файл</button><button class="btn small ghost" data-act="import">Загрузить из файла</button><button class="btn small ghost" data-act="reset" style="color:var(--bad)">Сбросить всё</button></div><input type="file" id="imp" accept=".json" hidden>`)}
    ${acc('about','О проекте',`<div class="muted small"><p>Вопросы, картинки и пояснения — из открытого набора <b>etspring/pdd_russia</b> (экзаменационные билеты ГИБДД). Это неофициальный учебный тренажёр: перед экзаменом сверяйтесь с действующей редакцией ПДД.</p></div>`)}`;
  },
};

// ───────── сессия ─────────
function start(mode, o = {}) {
  if (!A.imgs) { toast('Загружаю картинки…'); A.imgP.then(() => start(mode, o)); return; }
  if (mode === 'smart' && A.st.glob.n < 20) mode = 'diag';
  const size = o.size || (mode === 'diag100' ? 100 : mode === 'cards' || mode === 'blitz' ? 12 : 20), topic = o.topic ?? null, ticket = o.t || null;
  let list;
  const bmode = mode === 'freqx' ? 'freq' : mode === 'blitz' ? 'smart' : mode;
  if (mode === 'exam') {
    const t = ticket || 1 + Math.floor(Math.random() * 40); list = A.ctx.tickets[t].slice(); o.t = t;
  } else if (mode === 'diag100') {
    const r = diagnostic100(A.ctx, A.st, new Set(dgState().used)); list = r.list; o.fresh = r.fresh;
  } else list = buildSession(A.ctx, A.st, { mode: bmode, size, topic, ticket, pc: probs(), nn: A.nn, now: Date.now() });
  if (!list.length) return toast(mode.startsWith('freq') ? 'Пока нет ошибок для билета' : mode === 'errors' ? 'Неисправленных ошибок нет' : mode === 'review' ? 'Повторять пока нечего' : 'Нет подходящих вопросов');
  R = { kind: mode === 'cards' ? 'cards' : 'mc', cardRes: {}, blitz: { combo: 0, best: 0, xp: 0, times: [] }, mode, topic, ticket: o.t || ticket, queue: list.map((ix) => ({ ix, rep: 0 })), cur: 0, rows: [], sid: store.nextSid(), answered: 0,
    feedback: !['exam', 'freqx', 'diag100'].includes(mode), adaptive: !['ticket', 'exam', 'diag', 'diag100', 'freq', 'freqx', 'cards', 'blitz'].includes(mode), shuffle: A.settings.shuffle && !['ticket', 'exam', 'freqx'].includes(mode), simBefore: mode === 'diag100' ? examReadiness(A.ctx, probs()) : null, nnBefore: A.nn ? { ...A.nn.meta } : null, nBefore: A.log.length,
    phase: 'main', title: { diag100: 'Диагностика · 100 вопросов', smart: 'Умная тренировка', diag: 'Диагностика', topic: A.ctx.topics[topic] || '', errors: 'Работа над ошибками', cards: 'Карточки', blitz: 'Блиц', freq: 'Билет частых ошибок', freqx: 'Частые ошибки · как экзамен', review: 'Повторение', ticket: `Билет ${ticket}`, exam: `Экзамен · билет ${o.t}` }[mode], mainLen: list.length };
  if (mode === 'exam' || mode === 'freqx') R.deadline = Date.now() + 20 * 60000;
  $('#run').hidden = false; $('#tabs').hidden = true; document.body.style.overflow = 'hidden';
  R.timer = setInterval(tick, 500); R.kind === 'cards' ? showCard() : showQ();
}
function closeRun(goHome = true) {
  if (R) { clearInterval(R.timer); clearTimeout(R.qTimer); }
  R = null; $('#run').hidden = true; $('#tabs').hidden = false; document.body.style.overflow = '';
  store.flush(A.log); maybeTrain(); if (goHome) route();
}
function tick() {
  if (!R?.deadline) return;
  const left = Math.max(0, R.deadline - Date.now()), e = $('#timer');
  if (e) { e.textContent = `${Math.floor(left / 60000)}:${String(Math.floor(left / 1000) % 60).padStart(2, '0')}`; e.classList.toggle('low', left < 120000); }
  if (left <= 0 && !R.over) { R.over = true; toast('Время вышло'); finish(true); }
}
function shell(inner, prog) {
  $('#run').innerHTML = `<div class="in"><div class="rh"><button class="x" data-act="quit" aria-label="Закрыть">${ICON.x}</button><div class="bar"><i style="width:${prog}%"></i></div>${R.deadline ? '<span class="timer" id="timer"></span>' : ''}</div>${inner}</div>`;
  $('#run').scrollTop = 0; tick(); fx();
  { const a = $('#qnav .cur'); if (a) { const n = a.parentElement; n.scrollLeft = a.offsetLeft - n.clientWidth / 2 + a.offsetWidth / 2; } }
}

/** Счётчик и номера вопросов: цвет — верно/неверно, нажатие открывает пройденный вопрос. */
function counter(pos) {
  const n = R.rows.length, ok = R.rows.filter((r) => r.ok).length, total = R.queue.length;
  return `${pos + 1} / ${total}${R.feedback && n && R.mode !== 'blitz' ? ` · <b class="pass">✓ ${ok}</b> <b class="fail">✕ ${n - ok}</b>` : ''}`;
}
function navHtml(active) {
  if (['blitz', 'cards'].includes(R.mode)) return '';
  return `<div class="qnav" id="qnav">${R.queue.map((_, i) => {
    const r = R.rows[i], st = r ? (R.feedback ? (r.ok ? 'ok' : 'bad') : 'done') : 'todo', can = r || i === R.cur;
    return `<button class="qd ${st} ${i === active ? 'cur' : ''}" data-act="qgo" data-p="${i}" ${can ? '' : 'disabled'} aria-label="Вопрос ${i + 1}${r && R.feedback ? (r.ok ? ', верно' : ', ошибка') : ''}">${i + 1}</button>`;
  }).join('')}</div>`;
}
function viewQ(pos) {
  const r = R.rows[pos], it = R.queue[pos]; if (!r || !it) return;
  const u = A.ctx.units[it.ix], perm = r.perm || u.a.map((_, i) => i), isCur = pos === R.cur; R.viewing = pos;
  const opts = perm.map((o, i) => { const chosen = o === r.ch, cls = R.feedback ? (o === u.c ? 'ok' : chosen ? 'bad' : 'dim') : (chosen ? 'sel' : ''); return `<button class="opt ${cls}" disabled style="animation:none"><span class="n">${i + 1}</span><span>${esc(u.a[o])}</span></button>`; }).join('');
  const tail = R.feedback ? feedback(it.ix, r.ch, r.ok, r.ms, !isCur) : `<div class="fb"><p class="muted small">Ответ принят. Верный ответ и разбор покажем в конце.</p>${isCur ? '' : '<div class="sticky"><button class="btn block" data-act="qcur">К текущему вопросу</button></div>'}</div>`;
  shell(`<div class="qa"><div class="row sp small muted"><span>${esc(R.title)} · просмотр</span><span>${counter(pos)}</span></div>${navHtml(pos)}
    ${qimg(it && A.ctx.units[it.ix])}<div class="qtext">${esc(u.q)}</div>${opts}${tail}</div>`, 100 * R.cur / R.queue.length);
}
function showQ() {
  const it = R.queue[R.cur]; if (!it) return finish();
  const u = A.ctx.units[it.ix];
  if (R.permFor !== R.cur) { R.perm = R.shuffle ? shuffle(u.a.map((_, i) => i)) : u.a.map((_, i) => i); R.shownAt = Date.now(); R.permFor = R.cur; }
  R.locked = false; R.viewing = null; R.sel = null;
  const total = R.queue.length, label = it.similarTo !== undefined ? 'Похожий вопрос — проверка понимания' : it.rep ? 'Повторим ещё раз' : '';
  shell(`<div class="qa"><div class="row sp small muted"><span>${esc(R.title)}${R.phase === 'extra' ? ' · дополнительные' : ''}</span><span>${counter(R.cur)}</span></div>
    ${navHtml(R.cur)}
    ${R.mode === 'blitz' ? `<div class="qt"><i style="animation-duration:12s"></i></div><div class="row sp"><span class="pill" id="pill">×${R.blitz.combo}</span><span class="pill" id="xpp">${R.blitz.xp} XP</span></div>` : ''}
    ${label ? `<span class="chip on" style="margin-top:8px">${label}</span>` : ''}
    ${qimg(u)}
    <div class="qtext">${esc(u.q)}</div>
    ${R.perm.map((o, i) => `<button class="opt" style="--i:${i}" data-act="ans" data-i="${i}"><span class="n">${i + 1}</span><span>${esc(u.a[o])}</span></button>`).join('')}
    <div id="fb">${A.settings.confirm && R.mode !== 'blitz' ? '<div class="sticky" id="cf"><button class="btn block" data-act="confirm" disabled>Выберите ответ</button></div>' : ''}</div></div>`, 100 * R.cur / total);
  if (R.mode === 'blitz') { clearTimeout(R.qTimer); R.qTimer = setTimeout(blitzTimeout, 12000); }
}
function answer(dp) {
  if (R.locked || R.viewing != null) return; R.locked = true; clearTimeout(R.qTimer);
  const it = R.queue[R.cur], u = A.ctx.units[it.ix], ch = R.perm[dp], ms = Date.now() - R.shownAt;
  const cfb = $('#cf'); if (cfb) cfb.remove();
  const ok = record(it.ix, dp, ch, ms); R.answered++; haptic(ok ? 'ok' : 'bad');
  R.rows.push({ ix: it.ix, ch, ok, ms, phase: R.phase, rep: it.rep, perm: R.perm });
  if (!R.feedback) return next();
  const opts = document.querySelectorAll('.opt');
  opts.forEach((b, i) => { b.disabled = true; const o = R.perm[i]; if (o === u.c) b.classList.add('ok'); else if (i === dp) b.classList.add('bad'); else b.classList.add('dim'); });
  if (R.mode === 'blitz') {
    const b = R.blitz; b.times.push(ms);
    if (ok) { b.combo++; b.best = Math.max(b.best, b.combo); const g = 10 + Math.min(b.combo, 10) * 2 + Math.max(0, Math.round((12000 - ms) / 1000)); b.xp += g; floatGain('+' + g); } else b.combo = 0;
    const pl = $('#pill'); if (pl) { pl.textContent = '×' + b.combo; pl.classList.add('bumpy'); } const xp = $('#xpp'); if (xp) xp.textContent = b.xp + ' XP';
    if (ok) { const cur = R.cur; setTimeout(() => { if (R && R.cur === cur && R.mode === 'blitz') next(); }, 750); return; }
  }
  if (!ok && R.adaptive && R.queue.length < R.mainLen * 1.5) requeue(A.ctx, R.queue, R.cur, it.ix);
  $('#fb').innerHTML = feedback(it.ix, ch, ok, ms);
  $('#fb').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}
function floatGain(t) { const e = document.createElement('div'); e.className = 'gain'; e.textContent = t; document.body.appendChild(e); setTimeout(() => e.remove(), 950); }
function blitzTimeout() {
  if (!R || R.mode !== 'blitz' || R.locked) return; R.locked = true;
  const it = R.queue[R.cur], u = A.ctx.units[it.ix];
  record(it.ix, undefined, undefined, 12000); R.answered++; R.rows.push({ ix: it.ix, ch: undefined, ok: false, ms: 12000, phase: R.phase, rep: 0 });
  R.blitz.combo = 0; R.blitz.times.push(12000);
  document.querySelectorAll('.opt').forEach((b, i) => { b.disabled = true; b.classList.add(R.perm[i] === u.c ? 'ok' : 'dim'); });
  const pl = $('#pill'); if (pl) pl.textContent = '×0';
  $('#fb').innerHTML = feedback(it.ix, -1, false, 12000); $('#fb').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}
const MODAL = new Set(['запрещается', 'запрещено', 'разрешается', 'разрешено', 'обязан', 'обязаны', 'должен', 'должны', 'вправе', 'только', 'нельзя', 'можно', 'всегда', 'никогда', 'любой', 'одновременно', 'допускается', 'запрещает', 'разрешает', 'независимо', 'менее', 'более', 'свыше']);
/** Пояснение с «закрытыми» ключевыми словами: числа, «можно/нельзя», слова из верного ответа. Нажмите — слово откроется. */
function cloze(u) {
  const re = /[А-Яа-яЁё]+|\d+(?:[.,]\d+)?/g, toks = []; let m;
  while ((m = re.exec(u.e))) toks.push({ w: m[0], i: m.index });
  const ans = new Set(tokens(u.a[u.c])), q = new Set(tokens(u.q));
  const sc = toks.map((t) => { const lw = t.w.toLowerCase(), st = tokens(t.w)[0]; return /^\d/.test(t.w) ? 3 : MODAL.has(lw) ? 2.5 : (t.w.length >= 6 && st && ans.has(st) && !q.has(st) ? 2 : 0); });
  const pick = toks.map((_, k) => k).filter((k) => sc[k] > 0).sort((a, b) => sc[b] - sc[a] || a - b).slice(0, 6).sort((a, b) => a - b);
  if (pick.length < 2) return null;
  let out = '', pos = 0;
  pick.forEach((k) => { out += esc(u.e.slice(pos, toks[k].i)) + `<span class="cz" data-act="cz">${esc(toks[k].w)}</span>`; pos = toks[k].i + toks[k].w.length; });
  return out + esc(u.e.slice(pos));
}
function explBlock(u) {
  const refs = [u.r, ...u.cl.map((c) => 'п. ' + c)].filter(Boolean);
  const uniq = [...new Set(refs.length && u.r ? [u.r] : refs)];
  return `<div class="expl">${fmtExpl(u.e)}</div>${uniq.length ? `<div class="refs">${uniq.map((r) => `<span class="chip">${esc(r)}</span>`).join('')}</div>` : ''}`;
}
function feedback(ix, ch, ok, ms, past = false) {
  const u = A.ctx.units[ix], { ctx, st } = A;
  let h = `<div class="fb"><div class="verdict ${ok ? 'ok' : 'bad'}">${ok ? ICON.check.replace('<svg', '<svg width="22" height="22"') + 'Верно' : ICON.cross.replace('<svg', '<svg width="22" height="22"') + 'Ошибка'}</div>`;
  if (!ok) {
    h += `<div class="card"><b>Правильный ответ</b><p>${esc(u.a[u.c])}</p></div>`;
    h += `<div class="card"><h3>Разбор</h3>${explBlock(u)}</div>`;
    const d = ch >= 0 ? diagnose(ctx, st, ix, ch, ms) : ['Время вышло: в блице на ответ даётся 12 секунд.'];
    if (d.length) h += `<div class="card"><h3>Почему так могло получиться</h3><ul class="diag">${d.map((x) => `<li>${esc(x)}</li>`).join('')}</ul></div>`;
    const cz = cloze(u);
    if (cz) h += `<div class="card"><h3>Закрепите</h3><p class="muted small">Нажимайте на скрытые слова и вспоминайте, прежде чем открыть.</p><div class="expl">${cz}</div><button class="btn small ghost mt" data-act="czall">Показать все</button></div>`;
    const nb = neighbors(ctx, ix, 2, 0.35);
    if (nb.length) h += `<div class="card"><h3>Сравните с похожими</h3><p class="muted small">Те же слова — другая ситуация. Именно на этом ловят.</p>${nb.map((n) => { const v = ctx.units[n.ix]; return `<details class="sim"><summary>${esc(v.q)}</summary><p><b>Верно:</b> ${esc(v.a[v.c])}</p><p class="muted small">${esc(v.e.split('\n')[0])}</p></details>`; }).join('')}</div>`;
  } else h += `<div class="card"><details><summary>Разбор</summary><div class="mt">${explBlock(u)}</div></details></div>`;
  if (A.settings.provider !== 'none' && A.settings.key) {
    const c = store.ai()[u.id + ':' + ch];
    h += `<div class="card"><button class="btn small ghost" data-act="ai" data-ix="${ix}" data-ch="${ch}">${ICON.spark.replace('<svg', '<svg width="18" height="18"')} ${c ? 'Подробный разбор (ИИ)' : 'Объяснить подробнее (ИИ)'}</button><div id="aiBox" class="ai mt">${c ? AI.md(c) : ''}</div></div>`;
  }
  if (past) return h + '<div class="sticky"><button class="btn block" data-act="qcur">К текущему вопросу</button></div></div>';
  const last = R.cur + 1 >= R.queue.length;
  return h + `<div class="sticky"><button class="btn block" data-act="next">${last ? 'Завершить' : 'Дальше'}</button></div></div>`;
}
// ───────── карточки ─────────
// Цель — понять правило, а не выучить формулировку: картинка всегда на виду, ответ → суть → «почему» своими словами,
// «не путать с похожим», самооценка из трёх ступеней и проверка на ПОХОЖИХ вопросах.
const qimg = (u, c = '') => (u.im ? `<img class="qimg ${c}" src="${A.imgs[u.im] || ''}" alt="Иллюстрация к вопросу" onerror="this.remove()">` : '');
function gist(u) { const first = u.e.split('\n')[0].replace(/\s*\((?:[^()]*(?:пункт|п\.|раздел|приложени|статья|ст\.)[^()]*)\)?\.?\s*$/i, '').trim(), m = first.match(/^(.+?[.!?])(?=\s|\(|$)/), g = (m ? m[1] : first).replace(/\s*\(.*$/, ''); return g.length > 230 ? g.slice(0, 227) + '…' : g; }
const normA = (t) => tokens(t).join(' ');
function contrast(ix) {
  const { ctx } = A, u = ctx.units[ix], me = normA(u.a[u.c]);
  const n = neighbors(ctx, ix, 4, 0.3).find((x) => { const v = ctx.units[x.ix]; return normA(v.a[v.c]) !== me; });
  if (!n) return '';
  const v = ctx.units[n.ix];
  return `<details class="sim"><summary>Не путать с похожим</summary><p>${esc(v.q)}</p><p><b>Там верно:</b> ${esc(v.a[v.c])}</p><p class="muted small">Сравните: чем эта ситуация отличается от вашей карточки?</p></details>`;
}
function showCard() {
  const it = R.queue[R.cur]; if (!it) return endCards();
  const u = A.ctx.units[it.ix]; R.flipped = false; R.shownAt = Date.now();
  shell(`<div class="qa"><div class="row sp small muted"><span>Карточки</span><span>${R.cur + 1} / ${R.queue.length}</span></div>
    <div class="fc" id="fc" data-act="flip"><div class="row" style="gap:6px;flex-wrap:wrap"><span class="chip">${esc(A.ctx.topics[u.tp[0]])}</span>${it.rep ? '<span class="chip on">Ещё раз: поймите «почему»</span>' : ''}</div>
      ${qimg(u)}
      <div class="qtext">${esc(u.q)}</div>
      <p class="hint">Вспомните ответ и подумайте, почему он такой. Потом откройте карточку.</p></div>
    <div id="fcb"><button class="btn block mt" data-act="flip">Показать ответ</button></div></div>`, 100 * R.cur / R.queue.length);
}
function flipCard() {
  if (R.flipped || R.justSwiped) return; R.flipped = true;
  const it = R.queue[R.cur], u = A.ctx.units[it.ix], fc = $('#fc');
  fc.innerHTML = `<div class="back">${qimg(u, 'sm')}<div class="muted small">${esc(u.q)}</div><div class="ans">${esc(u.a[u.c])}</div>
    <div class="gist"><span class="muted small">Суть</span><div>${esc(gist(u))}</div></div>
    <div id="why"><button class="btn small ghost mt" data-act="why">Почему так? Объясните себе → разбор</button></div>
    ${contrast(it.ix)}</div>`;
  $('#fcb').innerHTML = `<p class="hint">Оцените честно. «Не уверен» — если помните ответ, но не причину.</p><div class="row rates"><button class="btn ghost rate bad" data-act="cknow" data-v="0">Не знал</button><button class="btn ghost rate" data-act="cknow" data-v="1">Не уверен</button><button class="btn rate" data-act="cknow" data-v="2">Понимаю</button></div><p class="hint">или смахните: влево — не знал, вправо — понимаю</p>`;
  let x0 = null, dx = 0;
  fc.onpointerdown = (e) => { if (e.target.closest('button,summary,.cz')) return; x0 = e.clientX; dx = 0; fc.style.transition = 'none'; };
  fc.onpointermove = (e) => { if (x0 === null) return; dx = e.clientX - x0; if (Math.abs(dx) > 8) { try { fc.setPointerCapture(e.pointerId); } catch {} } fc.style.transform = `translateX(${dx}px) rotate(${dx / 20}deg)`; fc.dataset.dir = dx > 45 ? 'r' : dx < -45 ? 'l' : ''; };
  fc.onpointerup = () => { if (x0 === null) return; x0 = null; fc.style.transition = 'transform .25s, border-color .2s'; R.justSwiped = Math.abs(dx) > 8; setTimeout(() => { if (R) R.justSwiped = false; }, 60);
    if (Math.abs(dx) > 90) { const r = dx > 0; fc.style.transform = `translateX(${r ? '130%' : '-130%'}) rotate(${r ? 18 : -18}deg)`; setTimeout(() => cardMark(r ? 2 : 0), 200); } else { fc.style.transform = ''; fc.dataset.dir = ''; } };
}
/** Шаг «объясните себе»: сначала мысленно сформулируйте причину, потом сверьтесь с разбором (ключевые слова скрыты). */
function cardWhy() {
  const u = A.ctx.units[R.queue[R.cur].ix], cz = cloze(u), refs = [...new Set([u.r, ...u.cl.map((c) => 'п. ' + c)].filter(Boolean))];
  $('#why').innerHTML = `<div class="expl mt">${cz || esc(u.e)}</div>${cz ? '<button class="btn small ghost mt" data-act="czall">Показать все слова</button>' : ''}${refs.length ? `<details class="sim"><summary>Где это в ПДД (необязательно)</summary><div class="refs">${refs.map((r) => `<span class="chip">${esc(r)}</span>`).join('')}</div><p class="muted small">Номер пункта знать не нужно, важно понимать правило.</p></details>` : ''}`;
}
function cardMark(v) {
  if (!R || !R.flipped) return; R.flipped = false;
  const it = R.queue[R.cur], ms = Date.now() - R.shownAt;
  if (v === 0) {
    if (!(it.ix in R.cardRes)) { record(it.ix, undefined, undefined, ms); R.answered++; }
    R.cardRes[it.ix] = 0;
    if ((it.rep || 0) < 2) R.queue.splice(Math.min(R.queue.length, R.cur + 5), 0, { ix: it.ix, rep: (it.rep || 0) + 1 });
  } else if (v === 1) {
    R.cardRes[it.ix] = Math.min(R.cardRes[it.ix] ?? 1, 1);
    if (!it.rep) R.queue.splice(Math.min(R.queue.length, R.cur + 6), 0, { ix: it.ix, rep: 1 });
  } else if (!(it.ix in R.cardRes)) R.cardRes[it.ix] = 2;
  R.cur++; showCard();
}
function endCards() {
  const ids = Object.keys(R.cardRes).map(Number), weak = ids.filter((ix) => R.cardRes[ix] < 2), good = ids.filter((ix) => R.cardRes[ix] === 2);
  if (!ids.length) { shell('<h1>Карточки</h1><div class="card"><b>Колода пуста</b></div><button class="btn block mt" data-act="quit">Домой</button>', 100); return; }
  const idset = new Set(ids), known = shuffle(good).slice(0, Math.max(3, Math.ceil(weak.length / 2)));
  // проверяем понимание на ПОХОЖИХ вопросах: заученную формулировку это не спасёт
  const variant = (ix) => { const nb = neighbors(A.ctx, ix, 4, 0.25).filter((n) => !idset.has(n.ix)); return nb.length ? { ix: nb[Math.floor(Math.random() * Math.min(2, nb.length))].ix, rep: 0, similarTo: ix } : { ix, rep: 0 }; };
  const seen = new Set(), test = shuffle([...weak, ...known]).map(variant).filter((q) => !seen.has(q.ix) && seen.add(q.ix)).slice(0, 14);
  Object.assign(R, { mode: 'cardtest', kind: 'mc', title: 'Проверка понимания', queue: test, cur: 0, rows: [], feedback: true, adaptive: false, shuffle: A.settings.shuffle, mainLen: test.length });
  toast(`Проверим понимание на похожих вопросах (${test.length})`, 3200); showQ();
}
function next() { R.cur++; if (R.cur >= R.queue.length) return finish(); showQ(); }

function reviewRows(rows) {
  return rows.map((r) => { const u = A.ctx.units[r.ix]; return `<details class="card"><summary>${esc(u.q)}</summary><div class="mt">${r.ch !== undefined ? `<p class="fail small">Вы ответили: ${esc(u.a[r.ch])}</p>` : '<p class="fail small">Без ответа</p>'}<p class="pass small">Верно: ${esc(u.a[u.c])}</p>${explBlock(u)}</div></details>`; }).join('');
}
function finish(timeout = false) {
  clearInterval(R.timer); clearTimeout(R.qTimer); R.deadline = 0;
  if (R.mode === 'exam') return finishExam(timeout);
  if (R.mode === 'diag100') return finishDiag100();
  const rows = R.rows, ok = rows.filter((r) => r.ok).length, wrong = rows.filter((r) => !r.ok);
  const seenW = new Set(), uniqWrong = wrong.filter((r) => !seenW.has(r.ix) && seenW.add(r.ix));
  const acc = rows.length ? ok / rows.length : 0, now = Date.now();
  let extra = '';
  if (R.mode === 'blitz') { const b = R.blitz, avg = b.times.length ? b.times.reduce((x, y) => x + y, 0) / b.times.length / 1000 : 0; A.settings.xp = (A.settings.xp || 0) + b.xp; store.saveSettings(A.settings); extra = `<div class="card"><div class="row sp"><div><div class="big">${b.xp}</div><span class="muted small">опыта (XP)</span></div><div><div class="big" style="font-size:32px">×${b.best}</div><span class="muted small">лучшее комбо</span></div><div><div class="big" style="font-size:32px">${avg.toFixed(1)} с</div><span class="muted small">среднее время</span></div></div><p class="muted small mt">Уровень ${Math.floor(Math.sqrt(A.settings.xp / 100)) + 1}</p></div>`; }
  if (acc >= 0.9 && rows.length >= 10) setTimeout(confetti, 350);
  if (R.mode !== 'blitz' && rows.length >= 10) grantXP(20);
  checkQuests();
  const sim = examReadiness(A.ctx, computeProbs(A.ctx, A.st, now, A.nn));
  const tcount = {}; uniqWrong.forEach((r) => A.ctx.units[r.ix].tp.forEach((t) => { tcount[t] = (tcount[t] || 0) + 1; }));
  const tops = Object.entries(tcount).sort((a, b) => b[1] - a[1]).slice(0, 3);
  shell(`<h1>${R.title}</h1>
    <div class="card"><div class="row" style="gap:16px">${ring(acc, acc >= 0.9 ? 'var(--lime)' : acc >= 0.7 ? 'var(--orange)' : 'var(--rasp)')}<div class="grow"><b>${ok} из ${rows.length} верно</b><p class="muted small">Шанс сдать теперь: <b>${pct(sim.pass)}%</b></p>${tops.length ? `<p class="small muted">Больше всего ошибок: ${tops.map(([t, n]) => `${esc(A.ctx.topics[t])} (${n})`).join(', ')}</p>` : ''}</div></div></div>
    ${extra}
    <div class="row mt"><button class="btn grow" data-act="again">Ещё</button><button class="btn ghost grow" data-act="quit">Домой</button></div>
    ${uniqWrong.length ? `<h2>Разбор ошибок (${uniqWrong.length})</h2>${reviewRows(uniqWrong)}` : '<div class="card mt"><b>Без ошибок — отлично!</b></div>'}`, 100);
}

async function finishDiag100() {
  const rows = R.rows, ok = rows.filter((r) => r.ok).length, acc = rows.length ? ok / rows.length : 0, ctx = A.ctx;
  const dg = dgState(), before = { sim: R.simBefore, nn: R.nnBefore, n: R.nBefore }, fresh = R.queue.length;
  rows.forEach((r) => { const id = ctx.units[r.ix].id; if (!dg.used.includes(id)) dg.used.push(id); });
  const usedNow = dg.used.length; let cycleMsg = '';
  if (ctx.N - dg.used.length < 100) { dg.used = []; dg.cycle++; cycleMsg = 'Вы прошли почти всю базу: следующий раунд начнётся заново, с самых давних вопросов.'; }
  dg.rounds++; dg.hist.push({ ts: Date.now(), acc, n: rows.length }); dg.hist = dg.hist.slice(-20);
  grantXP(100); checkQuests(); store.flush(A.log); saveSettings();
  const byT = {}; rows.forEach((r) => { const t = ctx.units[r.ix].tp[0], x = byT[t] || (byT[t] = { n: 0, ok: 0 }); x.n++; x.ok += r.ok ? 1 : 0; });
  const weak = Object.entries(byT).filter(([, x]) => x.n >= 3).map(([t, x]) => [t, x.ok / x.n, x.n]).sort((a, b) => a[1] - b[1]).slice(0, 5);
  const wrong = []; const seenW = new Set(); rows.filter((r) => !r.ok).forEach((r) => { if (!seenW.has(r.ix)) { seenW.add(r.ix); wrong.push(r); } });
  const hist = dg.hist.slice(0, -1), prev = hist.length ? hist[hist.length - 1].acc : null;
  const head = `<h1>Диагностика · 100</h1><div class="card"><div class="row" style="gap:16px">${ring(acc, acc >= 0.9 ? 'var(--lime)' : acc >= 0.7 ? 'var(--orange)' : 'var(--rasp)')}<div class="grow"><b>${ok} из ${rows.length} верно</b><p class="muted small">Раунд ${dg.rounds}${prev != null ? ` · прошлый раунд: ${pct(prev)}%` : ''}. Использовано ${usedNow} из ${ctx.N} вопросов${cycleMsg ? '. ' + cycleMsg : ': в следующем раунде они не повторятся.'}</p></div></div></div>`;
  shell(head + '<div class="card"><b>Переобучаю модель…</b><p class="muted small">Пересчитываю оценку каждого вопроса и обучаю нейросеть на всех ваших ответах.</p></div>', 100);
  const mode = R; let r = null;
  A.training = true;
  try { r = await trainNN(ctx, A.log, { yieldFn: () => new Promise((res) => setTimeout(res, 0)) }); } catch (e) { r = null; } finally { A.training = false; }
  if (r) { r.meta.logLen = A.log.length; A.nn = r; store.saveNN(A.settings.cat, { model: r.model.toJSON(), meta: r.meta }); }
  invalidate();
  if (R !== mode) return;
  const simAfter = examReadiness(ctx, probs()), m0 = before.nn, m1 = A.nn?.meta, w0 = nnWeight(m0), w1 = nnWeight(m1);
  const dPass = simAfter.pass - (before.sim?.pass ?? simAfter.pass);
  const nnLine = !m1 ? 'Для нейросети пока мало данных (нужно хотя бы 40 ответов).' : m1.auc == null ? 'Нейросеть обучена, но качество пока не проверить.' :
    `Качество нейросети на отложенных ответах (AUC): ${m0?.auc != null ? m0.auc.toFixed(2) + ' → ' : ''}<b>${m1.auc.toFixed(2)}</b>. Вес в подборе вопросов: ${m0 ? pct(w0) + '% → ' : ''}${pct(w1)}%. ${m1.auc < 0.55 ? 'Пока не лучше угадывания, поэтому вес маленький: данных ещё мало.' : 'Модель уже находит закономерности.'}`;
  if (acc >= 0.9) setTimeout(confetti, 300);
  shell(head + `<div class="card"><b>Модель обновлена</b><p class="mt">Шанс сдать: ${before.sim ? pct(before.sim.pass) + '% → ' : ''}<b>${pct(simAfter.pass)}%</b>${before.sim ? ` <span class="${dPass >= 0 ? 'pass' : 'fail'} small">(${dPass >= 0 ? '+' : ''}${(dPass * 100).toFixed(1)} п.п.)</span>` : ''}</p><p class="small muted">${nnLine}</p>
    <p class="small muted">Если оценка изменилась в меньшую сторону, это нормально: диагностика честно показала, где знаний меньше, чем казалось по тренировкам.</p></div>
    ${weak.length ? `<h2>Где слабее всего</h2><div class="card list" style="padding:6px 14px">${weak.map(([t, a, n]) => `<div class="li"><div class="t">${esc(ctx.topics[t])}<small>${Math.round(a * n)} из ${n} верно</small><div class="bar rasp" style="margin-top:6px"><i style="width:${Math.max(4, 100 * a)}%"></i></div></div></div>`).join('')}</div>` : ''}
    <div class="row mt"><button class="btn grow" data-act="start" data-mode="diag100">Ещё раунд</button><button class="btn ghost grow" data-act="quit">Домой</button></div>
    ${wrong.length ? `<h2>Разбор ошибок (${wrong.length})</h2>${reviewRows(wrong)}` : '<div class="card mt"><b>Без ошибок — отлично!</b></div>'}`, 100);
}
function finishExam(timeout) {
  const main = R.rows.filter((r) => r.phase === 'main');
  const errBlocks = [], answeredMain = main.length;
  for (let i = 0; i < R.mainLen; i++) { const r = main[i]; if (!r || !r.ok) { const b = Math.floor(i / 5); errBlocks.push(b); } }
  const errs = errBlocks.length;
  if (R.phase === 'main' && !timeout && errs >= 1 && errs <= 2) {
    const extra = examExtra(A.ctx, R.ticket, errBlocks);
    R.phase = 'extra'; R.queue = extra.map((ix) => ({ ix, rep: 0 })); R.cur = 0; R.deadline = Date.now() + 5 * 60000 * errs; R.over = false; R.timer = setInterval(tick, 500);
    shell(`<h1>Дополнительные вопросы</h1><div class="card"><p>Допущено ошибок: <b>${errs}</b>. По правилам экзамена добавляется ${extra.length} вопросов: на каждый нужно ответить верно.</p><p class="muted small">Время: ${5 * errs} мин.</p></div><div class="sticky"><button class="btn block" data-act="resume">Продолжить</button></div>`, 100);
    return;
  }
  const extraRows = R.rows.filter((r) => r.phase === 'extra'), extraWrong = extraRows.filter((r) => !r.ok).length + (R.phase === 'extra' ? R.queue.length - extraRows.length : 0);
  const passed = errs === 0 || (errs <= 2 && !timeout && extraWrong === 0 && R.phase === 'extra');
  const wrong = [...main.filter((r) => !r.ok), ...extraRows.filter((r) => !r.ok)];
  const missing = [...Array(R.mainLen).keys()].filter((i) => !main[i]).map((i) => ({ ix: A.ctx.tickets[R.ticket][i] }));
  if (passed) { setTimeout(confetti, 400); grantXP(60); }
  checkQuests();
  const why = passed ? (errs ? 'Дополнительные вопросы решены без ошибок.' : 'Все 20 вопросов верно.') : timeout ? 'Время вышло.' : errs > 2 ? `Допущено ошибок: ${errs} (максимум 2).` : 'Ошибка в дополнительных вопросах.';
  shell(`<h1>Экзамен</h1><div class="card"><div class="big ${passed ? 'pass' : 'fail'}">${passed ? 'Сдал' : 'Не сдал'}</div><p class="mt">${why}</p></div>
    <div class="row mt"><button class="btn grow" data-act="exam">Новый экзамен</button><button class="btn ghost grow" data-act="quit">Домой</button></div>
    ${wrong.length || missing.length ? `<h2>Разбор ошибок</h2>${reviewRows([...wrong, ...missing])}` : ''}`, 100);
}
// ───────── события ─────────
const ACT = {
  start: (d) => start(d.mode, { topic: d.topic !== undefined ? +d.topic : null, t: d.t ? +d.t : null }),
  exam: (d) => start('exam', { t: d.t ? +d.t : null }),
  accent: (d) => { A.settings.accent = d.c || null; store.saveSettings(A.settings); applyStyle(); route(); },
  flip: flipCard,
  cknow: (d) => cardMark(+d.v),
  why: cardWhy,
  qgo: (d) => { const p = +d.p, answered = R.rows.length > R.cur; if (!R.viewing && R.viewing !== 0 && p === R.cur && !answered) return; if (p === R.cur && !answered) { showQ(); return; } viewQ(p); },
  qcur: () => { R.viewing = null; if (R.rows.length > R.cur) viewQ(R.cur); else showQ(); },
  cz: (d, el) => el.classList.toggle('on'),
  czall: (d, el) => { el.closest('.card, .back, .fc')?.querySelectorAll('.cz').forEach((c) => c.classList.add('on')); },
  go: (d) => { location.hash = '#/' + d.to; },
  pick: (d) => { A.sel = A.sel === +d.t ? null : +d.t; route(); },
  quit: () => { if (R && R.rows.length && !$('#run').querySelector('.big,h1') && !confirm('Выйти? Прогресс ответов сохранён.')) return; closeRun(); },
  ans: (d) => {
    if (A.settings.confirm && R && R.mode !== 'blitz' && !R.locked && R.viewing == null) {
      R.sel = +d.i; document.querySelectorAll('.opt').forEach((b, i) => b.classList.toggle('sel', i === R.sel));
      const c = $('#cf .btn'); if (c) { c.disabled = false; c.textContent = 'Ответить'; } haptic('sel'); return;
    }
    answer(+d.i);
  },
  hapt: () => { haptic('done'); toast(navigator.vibrate ? 'Если не вибрирует — проверьте беззвучный режим и системные настройки' : 'Если не чувствуете «тик» — включите системные тактильные сигналы'); },
  custcol: () => { A.custOpen = !A.custOpen; const p = $('#cpanel'); if (p) p.hidden = !A.custOpen; },
  confirm: () => { if (R && R.sel != null && !R.locked) answer(R.sel); },
  next,
  resume: () => showQ(),
  again: () => { const m = R.mode === 'cardtest' ? 'cards' : R.mode, o = { topic: R.topic, t: R.ticket }; closeRun(false); start(m === 'ticket' ? 'smart' : m, o); },
  train: () => { maybeTrain(true); route(); },
  async remon(d) { const c = remCfg(); c.on = d.v === '1'; if (c.on && 'Notification' in window && Notification.permission === 'default') { try { await Notification.requestPermission(); } catch {} } saveSettings(); remTick(); route(); },
  async remperm() { if (!('Notification' in window)) return toast('Браузер не поддерживает уведомления'); try { const r = await Notification.requestPermission(); toast(r === 'granted' ? 'Уведомления разрешены' : 'Уведомления не разрешены'); } catch { toast('Не удалось запросить разрешение'); } route(); },
  remics: () => { remIcs(); toast('Откройте файл, чтобы добавить событие в календарь', 3600); },
  export: () => { const b = new Blob([JSON.stringify(store.exportAll())], { type: 'application/json' }); const a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = 'pdd-progress.json'; a.click(); },
  import: () => $('#imp').click(),
  reset: () => { if (confirm('Удалить весь прогресс на этом устройстве?')) { store.reset(); A.settings = store.settings(); rebuild(); route(); toast('Сброшено'); } },
  async ai(d, btn) {
    const ix = +d.ix, ch = +d.ch, u = A.ctx.units[ix], box = $('#aiBox'), key = u.id + ':' + ch, cache = store.ai();
    if (cache[key]) { box.innerHTML = AI.md(cache[key]); return; }
    btn.disabled = true; box.innerHTML = '<p class="muted">Думаю…</p>';
    try { const t = await AI.explain(A.settings, u, ch); cache[key] = t; store.saveAI(cache); box.innerHTML = AI.md(t); }
    catch (e) { box.innerHTML = `<p class="fail">${esc(e.message)}</p>`; }
    btn.disabled = false;
  },
  async coach(d, btn) {
    const box = $('#coachBox'), an = analyze(A.ctx, A.st), sim = examReadiness(A.ctx, probs()), pg = progress(A.ctx, A.st, Date.now());
    const sum = `Шанс сдать по модели: ${pct(sim.pass)}%. Изучено ${pg.seen} из ${A.ctx.N}, выучено ${pg.mastered}, к повтору ${pg.due}, неисправленных ошибок ${pg.errors}.\nНаблюдения:\n` + an.insights.map((x) => `- ${x.title}: ${x.text}`).join('\n');
    btn.disabled = true; box.innerHTML = '<p class="muted">Составляю план…</p>';
    try { box.innerHTML = AI.md(await AI.coach(A.settings, sum)); } catch (e) { box.innerHTML = `<p class="fail">${esc(e.message)}</p>`; }
    btn.disabled = false;
  },
};
function toggleAcc(d) {
  const body = d.querySelector('.accb'), fast = A.settings.anim === false || matchMedia('(prefers-reduced-motion:reduce)').matches;
  if (body._a) body._a.cancel();
  if (fast) { d.open = !d.open; return; }
  if (!d.open) { d.open = true; const h = body.scrollHeight; body._a = body.animate([{ height: '0px', opacity: 0 }, { height: h + 'px', opacity: 1 }], { duration: 340, easing: 'cubic-bezier(.2,.85,.25,1)' }); }
  else { const h = body.offsetHeight; body._a = body.animate([{ height: h + 'px', opacity: 1 }, { height: '0px', opacity: 0 }], { duration: 240, easing: 'ease-in' }); body._a.onfinish = () => { d.open = false; }; }
}
document.addEventListener('click', (e) => { const sm = e.target.closest('details.acc>summary'); if (sm) { e.preventDefault(); toggleAcc(sm.parentElement); } }, true);
document.addEventListener('click', (e) => {
  if (e.target.closest('.btn,.chip,.tile,.tab,.seg button,.swb,summary,[data-act=go]') && !e.target.closest('[data-act=ans],[data-act=confirm]')) haptic('tap');
  const btn = e.target.closest('.btn');
  if (btn && A.settings.anim !== false) { const r = btn.getBoundingClientRect(); btn.style.setProperty('--x', (e.clientX - r.left) + 'px'); btn.style.setProperty('--y', (e.clientY - r.top) + 'px'); btn.classList.add('rip'); setTimeout(() => btn.classList.remove('rip'), 60); }
  const b = e.target.closest('[data-act]');
  if (b && ACT[b.dataset.act]) { ACT[b.dataset.act](b.dataset, b); return; }
  const sg = e.target.closest('[data-seg] button');
  if (sg) {
    const k = sg.parentElement.dataset.seg; let v = sg.dataset.v;
    if (v === 'true') v = true; else if (v === 'false') v = false;
    A.settings[k] = v; store.saveSettings(A.settings); applyStyle();
    if (k === 'cat') loadCat(v).then(route); else route();
  }
});
document.addEventListener('toggle', (e) => {
  const d = e.target; if (!d.dataset || !d.dataset.acc) return;
  d.open ? A.open.add(d.dataset.acc) : A.open.delete(d.dataset.acc);
  try { sessionStorage.setItem('pdd.open', JSON.stringify([...A.open])); } catch {}
}, true);
document.addEventListener('input', (e) => {
  const t = e.target;
  if (t.dataset.hsl) {
    A.hsl['hsl'.indexOf(t.dataset.hsl)] = +t.value; const hex = hexOf(...A.hsl); A.settings.accent = hex; applyStyle();
    const pv = $('#cprev'), hx = $('#chex'); if (pv) pv.style.background = hex; if (hx) hx.textContent = hex.toUpperCase();
    document.querySelectorAll('.swb').forEach((b) => b.classList.toggle('on', b.classList.contains('custom'))); return;
  }
  if (!t.dataset.range) return;
  A.settings[t.dataset.range] = +t.value; t.nextElementSibling.textContent = t.value + '%'; applyStyle();
});
document.addEventListener('change', async (e) => {
  if (e.target.dataset.range || e.target.dataset.hsl) { store.saveSettings(A.settings); return; }
  const t = e.target;
  if (t.id === 'imp' && t.files[0]) {
    try { store.importAll(JSON.parse(await t.files[0].text())); A.settings = store.settings(); rebuild(); route(); toast('Прогресс загружен'); } catch (err) { toast(err.message); }
    return;
  }
  if (t.dataset.rem) { remCfg()[t.dataset.rem] = t.value || '19:00'; remCfg().last = ''; saveSettings(); return; }
  if (t.dataset.accent !== undefined) { A.settings.accent = t.value; store.saveSettings(A.settings); applyStyle(); return; }
  if (t.dataset.set) {
    let v = t.value; if (v === 'true') v = true; else if (v === 'false') v = false; else if (t.dataset.set === 'goal') v = +v;
    A.settings[t.dataset.set] = v; store.saveSettings(A.settings);
    if (t.dataset.set === 'provider') route();
  }
});
document.addEventListener('keydown', (e) => {
  if (!R || $('#run').hidden) return;
  if (/^[1-5]$/.test(e.key) && !R.locked && R.viewing == null) { const i = +e.key - 1; if (R.perm && i < R.perm.length) ACT.ans({ i }); }
  else if (e.key === 'Enter' && R && R.sel != null && !R.locked && A.settings.confirm) { e.preventDefault(); answer(R.sel); }
  else if ((e.key === 'Enter' || e.key === ' ') && R.locked && R.feedback && $('[data-act=next]')) { e.preventDefault(); next(); }
});
window.addEventListener('pagehide', () => store.flush(A.log));
window.addEventListener('hashchange', route);

(async function boot() {
  applyStyle(); initBg();
  try { await loadCat(A.settings.cat); route(); }
  catch (e) { $('#app').innerHTML = `<div class="card"><b>Не удалось запустить</b><p class="muted">${esc(e.message)}. Откройте сайт через GitHub Pages или локальный сервер (python3 -m http.server), а не как файл.</p></div>`; }
  if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});
  setInterval(remTick, 30000); document.addEventListener('visibilitychange', () => { if (!document.hidden) remTick(); }); remTick();
})();

// ───────── фон: объёмные значки, у каждого своя анимация и глубина (параллакс) ─────────
function initBg() {
  const root = document.querySelector('.bg-icons'); if (!root || root.dataset.ready) return; root.dataset.ready = '1';
  const COL = [['#e4ff9a', '#7fb82a'], ['#ff86ab', '#c4194f'], ['#8dbbff', '#2c5fd6'], ['#ffca72', '#e0750f'], ['#c3aaff', '#6a45d6'], ['#92f2d6', '#15a186']];
  const SH = [(f) => `<path d="M32 9 57 53H7z" fill="${f}" stroke="rgba(255,255,255,.45)" stroke-width="2.5" stroke-linejoin="round"/>`,
    (f) => `<circle cx="32" cy="32" r="24" fill="${f}" stroke="rgba(255,255,255,.45)" stroke-width="2.5"/><rect x="18" y="28" width="28" height="8" rx="4" fill="rgba(255,255,255,.88)"/>`,
    (f) => `<path d="M22 8h20l14 14v20L42 56H22L8 42V22z" fill="${f}" stroke="rgba(255,255,255,.45)" stroke-width="2.5" stroke-linejoin="round"/>`,
    (f) => `<rect x="12" y="12" width="40" height="40" rx="9" transform="rotate(45 32 32)" fill="${f}" stroke="rgba(255,255,255,.45)" stroke-width="2.5"/>`,
    (f) => `<circle cx="32" cy="32" r="22" fill="${f}" stroke="rgba(255,255,255,.45)" stroke-width="2.5"/><circle cx="32" cy="32" r="9" fill="rgba(0,0,0,.28)"/>`];
  const rnd = mulberry32(7), N = 20, items = [], LAY = [{ sz: 34, f: 0.06, cls: 'far' }, { sz: 54, f: 0.16, cls: '' }, { sz: 82, f: 0.32, cls: 'near' }];
  const span = () => innerHeight + 300;
  for (let i = 0; i < N; i++) {
    const L = LAY[i % 3], [c1, c2] = COL[i % COL.length], el = document.createElement('div'), id = 'bg' + i;
    el.className = 'bgi ' + L.cls; el.style.width = el.style.height = L.sz + 'px';
    el.innerHTML = `<i style="--dx:${(6 + rnd() * 12).toFixed(1)}px;--dy:${(8 + rnd() * 14).toFixed(1)}px;--r:${(rnd() * 16 - 8).toFixed(1)}deg;--t:${(7 + rnd() * 8).toFixed(1)}s;--dl:${(-rnd() * 10).toFixed(1)}s"><svg viewBox="0 0 64 64" width="${L.sz}" height="${L.sz}"><defs><linearGradient id="${id}" x1="0" y1="0" x2="0.4" y2="1"><stop offset="0" stop-color="${c1}"/><stop offset="1" stop-color="${c2}"/></linearGradient><linearGradient id="${id}h" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff" stop-opacity=".6"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient></defs>${SH[i % SH.length](`url(#${id})`)}<ellipse cx="32" cy="18" rx="17" ry="9" fill="url(#${id}h)"/></svg></i>`;
    root.appendChild(el); items.push({ el, x: rnd() * 0.92, y0: rnd() * span(), f: L.f, d: i % 3 + 1, sz: L.sz });
  }
  let raf = 0, tx = 0;
  const upd = () => { raf = 0; const sy = window.scrollY || 0, sp = span(), W = innerWidth;
    for (const it of items) { const y = (((it.y0 - sy * it.f) % sp) + sp) % sp - 150; it.el.style.transform = `translate3d(${(it.x * W + tx * it.d).toFixed(1)}px,${y.toFixed(1)}px,0)`; } };
  const q = () => { raf = raf || requestAnimationFrame(upd); };
  addEventListener('scroll', q, { passive: true }); addEventListener('resize', q);
  addEventListener('deviceorientation', (e) => { if (e.gamma == null) return; tx = Math.max(-14, Math.min(14, e.gamma * 0.35)); q(); }, { passive: true });
  upd();
}
