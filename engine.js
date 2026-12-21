// Движок обучения: модель памяти, признаки вопросов, анализ ошибок, подбор вопросов,
// симуляция экзамена. Не зависит от DOM — запускается и в браузере, и в Node (тесты).
import { DAY, clamp, logit, sigm, mulberry32, hash32, shuffle, tokens, median, auc } from './util.js';
import { MLP } from './nn.js';

export const PDD_CHAPTERS = {
  1: 'Общие положения', 2: 'Общие обязанности водителей', 3: 'Специальные сигналы', 4: 'Обязанности пешеходов',
  5: 'Обязанности пассажиров', 6: 'Сигналы светофора и регулировщика', 7: 'Аварийная сигнализация',
  8: 'Начало движения, маневрирование', 9: 'Расположение ТС на проезжей части', 10: 'Скорость движения',
  11: 'Обгон, опережение, встречный разъезд', 12: 'Остановка и стоянка', 13: 'Проезд перекрёстков',
  14: 'Пешеходные переходы и остановки', 15: 'Железнодорожные переезды', 16: 'Автомагистрали',
  17: 'Жилые зоны', 18: 'Приоритет маршрутных ТС', 19: 'Световые приборы и сигналы', 20: 'Буксировка',
  21: 'Учебная езда', 22: 'Перевозка людей', 23: 'Перевозка грузов', 24: 'Велосипедисты и мопеды',
};

export const ARCHETYPES = [
  { k: 'perm', label: 'вопросы «Разрешено ли…?»', re: /(разрешен|можно ли|разрешается|допускается|вправе)/ },
  { k: 'oblig', label: 'вопросы «Обязан ли…? / Что должен…»', re: /(обязан|должен|должны|следует|необходимо)/ },
  { k: 'prio', label: 'вопросы про очерёдность и преимущество', re: /(уступ|очередност|первым|преимуществ|приоритет|в каком порядке|проедете|пропустит)/ },
  { k: 'sign', label: 'вопросы про знаки', re: /знак/ },
  { k: 'mark', label: 'вопросы про разметку', re: /(разметк|линия|линии)/ },
  { k: 'num', label: 'вопросы с числами (скорость, расстояние, время)', re: /(км\/ч|\d+ ?м\b|метр|минут|секунд|градус|\d+ ?%)/ },
  { k: 'forb', label: 'вопросы «Запрещено ли… / Нельзя…»', re: /(запрещ|нельзя)/ },
  { k: 'med', label: 'вопросы про первую помощь', re: /(пострадав|первую помощь|кровотеч|сознани|реанимац|аптечк|перелом|ожог)/ },
  { k: 'act', label: 'ситуации «Как вам следует поступить?»', re: /(как вам следует|как следует поступить|ваши действия|вы должны|что вы должны|как вы должны)/ },
];

const NF_T = 26, NF_C = 26, NF_A = ARCHETYPES.length, NF_F = 8, NF_B = 48, NF_D = 9;
const NF_S = NF_T + NF_C + NF_A + NF_F + NF_B;
export const DIM = NF_S + NF_D;

const PERM_RE = /^(да\b|можно|разрешен|разрешает|вправе|имеете право|допускается|обязан|должен)/i;
const PROH_RE = /^(нет\b|нельзя|запрещен|запрещает|не вправе|не имеете|не допускается|не обязан|не должен|не разрешен|не )/i;

// ───────────────────────── подготовка данных ─────────────────────────
export function prepare(data) {
  const units = [], uid = new Map(), tickets = {};
  for (const q of data.q) {
    let ix = uid.get(q.id);
    if (ix === undefined) { ix = units.length; uid.set(q.id, ix); units.push({ ...q, ix, tickets: [] }); }
    units[ix].tickets.push({ t: q.t, n: q.n });
    (tickets[q.t] ||= [])[q.n - 1] = ix;
  }
  const nT = data.topics.length;
  const ctx = { cat: data.cat, topics: data.topics, units, uid, tickets, nT, N: units.length };
  ctx.chap = units.map((u) => (u.cl.length ? parseInt(u.cl[0], 10) : 0));
  ctx.arche = units.map((u) => {
    const text = u.q.toLowerCase().replace(/ё/g, 'е');
    const r = [];
    ARCHETYPES.forEach((a, i) => { if (a.re.test(text)) r.push(i); });
    return r;
  });
  // ключи групп (для априорных оценок и анализа ошибок)
  ctx.keys = units.map((u, ix) => {
    const k = [];
    u.tp.forEach((t) => k.push(['t:' + t, 0.8 / u.tp.length]));
    if (ctx.chap[ix]) k.push(['c:' + ctx.chap[ix], 0.4]);
    ctx.arche[ix].forEach((a) => k.push(['a:' + a, 0.4 / ctx.arche[ix].length]));
    k.push(['i:' + (u.im ? 1 : 0), 0.25]);
    return k;
  });
  ctx.lkeys = units.map((u, ix) => {
    const k = ctx.keys[ix].map((x) => x[0]);
    if (u.cl[0]) k.push('p:' + u.cl[0]);
    return k;
  });
  // TF-IDF (вопрос + варианты ответов) для поиска похожих вопросов
  const docs = units.map((u) => tokens(u.q + ' ' + u.a.join(' ')));
  const df = new Map();
  docs.forEach((d) => new Set(d).forEach((w) => df.set(w, (df.get(w) || 0) + 1)));
  ctx.vec = docs.map((d) => {
    const tf = new Map();
    d.forEach((w) => tf.set(w, (tf.get(w) || 0) + 1));
    let norm = 0; const v = new Map();
    tf.forEach((c, w) => { const x = (1 + Math.log(c)) * (Math.log(units.length / df.get(w)) + 1); v.set(w, x); norm += x * x; });
    norm = Math.sqrt(norm) || 1;
    v.forEach((x, w) => v.set(w, x / norm));
    return v;
  });
  ctx._nb = new Map();
  // статические признаки для нейросети
  ctx.sf = units.map((u, ix) => staticFeatures(ctx, u, ix));
  return ctx;
}

function staticFeatures(ctx, u, ix) {
  const f = new Float32Array(NF_S);
  let o = 0;
  u.tp.forEach((t) => { if (t < NF_T) f[o + t] = 1; }); o += NF_T;
  f[o + Math.min(ctx.chap[ix], NF_C - 1)] = 1; o += NF_C;
  ctx.arche[ix].forEach((a) => { f[o + a] = 1; }); o += NF_A;
  const lens = u.a.map((x) => x.length);
  const correctLen = lens[u.c];
  f[o++] = u.im ? 1 : 0;
  f[o++] = u.a.length / 5;
  f[o++] = clamp(u.e.length / 600, 0, 1);
  f[o++] = clamp(u.q.length / 200, 0, 1);
  f[o++] = correctLen === Math.max(...lens) ? 1 : 0;
  f[o++] = /(нельзя|запрещ|\bне\b)/i.test(u.a[u.c]) ? 1 : 0;
  f[o++] = /(во всех|все перечисл|оба|все ответы|верны оба)/i.test(u.a[u.c]) ? 1 : 0;
  f[o++] = /\d/.test(u.a.join(' ')) ? 1 : 0;
  tokens(u.q).forEach((w) => { f[o + (hash32(w) % NF_B)] += 0.5; });
  for (let i = o; i < o + NF_B; i++) f[i] = Math.min(f[i], 1);
  return f;
}

// ───────────────────────── память (упрощённый FSRS) ─────────────────────────
/** Личные параметры модели памяти. По умолчанию — типичный ученик; fitParams подбирает их под ваш журнал ответов.
 *  fz — скорость забывания (>1 = забываете медленнее), slip — «ошибся, зная», learn — эффект разбора ошибки,
 *  gf — рост запоминания после верного повтора, s0 — запоминание после первого верного ответа,
 *  lat — вес времени ответа (быстрый верный = знал, медленный верный = мог угадать). */
export const PAR_DEFAULT = { fz: 1, slip: 0.08, learn: 0.3, gf: 1, s0: 1.5, lat: 0 };
export const PAR = { ...PAR_DEFAULT };
export const setParams = (p) => { Object.assign(PAR, PAR_DEFAULT, p || {}); };
export const retr = (S, dtDays) => Math.pow(0.9, Math.max(0, dtDays) / (S * PAR.fz));
const PRIOR_K = 10;

export function newState(ctx) {
  const n = ctx.N;
  return {
    n: new Int32Array(n), ok: new Int32Array(n), lastWrong: new Uint8Array(n), S: new Float32Array(n), L: new Float32Array(n),
    D: new Float32Array(n).fill(5), last: new Float64Array(n), lapses: new Int32Array(n), streak: new Int32Array(n),
    gs: new Map(), gs0: new Map(), glob0: { n: 0, ok: 0 }, glob: { n: 0, ok: 0, ema: 0.65 }, attempts: [], seen: 0, lastTs: 0, cal: { u: [], s: [] }, _cal: null, lms: 0, nms: 0,
  };
}

export function retrievability(st, ix, now) {
  return st.n[ix] === 0 ? 0 : retr(st.S[ix], (now - st.last[ix]) / DAY);
}

function dynFeatures(ctx, st, ix, t, pos) {
  const u = ctx.units[ix], d = new Float32Array(NF_D);
  const n = st.n[ix];
  let tA = 0, tN = 0;
  u.tp.forEach((tp) => { const g = st.gs.get('t:' + tp); if (g) { tA += g[0]; tN += g[1]; } });
  const tAcc = (tA + 0.65 * 4) / (tN + 4);
  d[0] = Math.log1p(n) / 3;
  d[1] = st.lastWrong[ix] ? 1 : 0;
  d[2] = n ? retr(st.S[ix], (t - st.last[ix]) / DAY) : 0;
  d[3] = n ? clamp(Math.log1p((t - st.last[ix]) / DAY) / 5, 0, 1) : 0;
  d[4] = tAcc;
  d[5] = Math.log1p(tN) / 5;
  d[6] = st.glob.ema;
  d[7] = clamp((pos || 0) / 20, 0, 1.5);
  d[8] = n === 0 ? 1 : 0;
  return d;
}

export function makeX(ctx, st, ix, t, pos = 0) {
  const x = new Float32Array(DIM);
  x.set(ctx.sf[ix], 0);
  x.set(dynFeatures(ctx, st, ix, t, pos), NF_S);
  return x;
}

/** Применяет один ответ к состоянию. Возвращает обучающий пример (признаки на момент ответа). */
export function applyAttempt(ctx, st, a, wantSample = false) {
  const ix = ctx.uid.get(a.q);
  if (ix === undefined) return null;
  const ok = a.ok ? 1 : 0, t = a.t;
  const sample = wantSample ? { x: makeX(ctx, st, ix, t, a.p || 0), y: ok ? 0 : 1 } : null;
  const g = 1 / ctx.units[ix].a.length;
  // вероятность того, что вы «знали» ответ до этой попытки (с учётом забывания) и её байесовское обновление
  let L;
  if (st.n[ix] === 0) L = clamp((priorCorrect(ctx, st, ix) - g) / (1 - g), 0.05, 0.9);
  else L = st.L[ix] * retr(st.S[ix], (t - st.last[ix]) / DAY);
  const Lpre = L;
  // время ответа: z>0 — медленнее вашего обычного, z<0 — быстрее
  let z = 0; const ms = a.ms || 0;
  if (ms >= 800 && ms <= 120000) { const lm = Math.log(ms); z = st.nms >= 8 ? clamp((lm - st.lms) / 0.7, -1.5, 1.5) : 0; st.lms = st.nms ? st.lms + (lm - st.lms) * Math.max(0.03, 1 / (st.nms + 1)) : lm; st.nms++; }
  const gE = clamp(g * Math.exp(PAR.lat * z), 0.02, 0.95), slE = clamp(PAR.slip * Math.exp(-PAR.lat * z), 0.01, 0.4);
  L = ok ? (L * (1 - PAR.slip)) / (L * (1 - PAR.slip) + (1 - L) * gE) : (L * slE) / (L * slE + (1 - L) * (1 - g));
  // прогноз, который модель дала бы ПЕРЕД этим ответом: по нему потом калибруем модель под конкретного человека
  { const pPred = st.n[ix] === 0 ? priorCorrect(ctx, st, ix) : g + (1 - g) * Lpre * (1 - PAR.slip), arr = st.n[ix] === 0 ? st.cal.u : st.cal.s;
    arr.push([logit(clamp(pPred, 0.02, 0.98)), ok]); if (arr.length > 2500) arr.shift(); st._cal = null; }
  st.L[ix] = L + (1 - L) * PAR.learn;
  if (st.n[ix] === 0) {
    // первый ответ на вопрос — несмещённая выборка из «ещё не виденных»: по ней оцениваем, как вы ответите на остальные новые
    for (const k of ctx.lkeys[ix]) { let g0 = st.gs0.get(k); if (!g0) { g0 = [0, 0]; st.gs0.set(k, g0); } g0[0] += ok; g0[1]++; }
    st.glob0.n++; st.glob0.ok += ok;
    st.S[ix] = ok ? PAR.s0 : 0.3; st.D[ix] = ok ? 4.5 : 6; st.seen++;
  } else {
    const dt = (t - st.last[ix]) / DAY, R = retr(st.S[ix], dt);
    if (ok) {
      let gr = 1 + 1.3 * PAR.gf * ((11 - st.D[ix]) / 10) * (1.6 - R);
      gr = Math.max(1.15, gr);
      if (dt < 1 / 48) gr = Math.min(gr, 1.15);
      st.S[ix] = Math.min(180, st.S[ix] * gr);
      st.D[ix] = Math.max(1, st.D[ix] - 0.15);
    } else {
      st.S[ix] = Math.max(0.15, st.S[ix] * 0.3);
      st.D[ix] = Math.min(10, st.D[ix] + 0.7);
      st.lapses[ix]++;
    }
  }
  st.streak[ix] = ok ? st.streak[ix] + 1 : 0;
  st.lastWrong[ix] = ok ? 0 : 1;
  st.n[ix]++; st.ok[ix] += ok; st.last[ix] = t; st.lastTs = Math.max(st.lastTs, t);
  for (const k of ctx.lkeys[ix]) {
    let g = st.gs.get(k); if (!g) { g = [0, 0]; st.gs.set(k, g); }
    g[0] += ok; g[1]++;
  }
  st.glob.n++; st.glob.ok += ok; st.glob.ema = 0.93 * st.glob.ema + 0.07 * ok;
  st.attempts.push({ ix, ok, t, ms: a.ms || 0, dp: a.dp, ch: a.ch, s: a.s || 0, p: a.p || 0, m: a.m });
  return sample;
}

export function replay(ctx, log, wantSamples = false) {
  const st = newState(ctx), samples = [];
  for (const a of log) { const s = applyAttempt(ctx, st, a, wantSamples); if (s) samples.push(s); }
  return wantSamples ? { st, samples } : st;
}

// ───────────────────────── вероятности ─────────────────────────
function priorCorrect(ctx, st, ix) {
  const base = (st.glob0.ok + 0.6 * 5) / (st.glob0.n + 5), lb = logit(base);
  let z = lb;
  for (const [k, w] of ctx.keys[ix]) {
    const g = st.gs0.get(k) || [0, 0];
    z += w * (logit((g[0] + base * PRIOR_K) / (g[1] + PRIOR_K)) - lb);
  }
  return sigm(z);
}

export function nnWeight(meta) {
  if (!meta || meta.auc == null || meta.n < 60) return 0;
  return clamp((meta.auc - 0.52) * 2.2, 0, 0.55) * Math.min(1, meta.n / 300);
}

/** Платтовская калибровка: p' = σ(a·logit p + b), подгоняется Ньютоном на ваших же прошлых прогнозах.
 *  Ридж-штраф тянет к тождеству (a=1, b=0), пока данных мало. */
function plattFit(samples, lam = 10) {
  let a = 1, b = 0; const n = samples.length;
  if (n < 25) return { a, b, n };
  for (let it = 0; it < 12; it++) {
    let ga = lam * (a - 1), gb = lam * b, haa = lam, hab = 0, hbb = lam;
    for (const [x, y] of samples) { const p = sigm(a * x + b), w = p * (1 - p), e = p - y; ga += e * x; gb += e; haa += w * x * x; hab += w * x; hbb += w; }
    const det = haa * hbb - hab * hab || 1e-9, da = (ga * hbb - gb * hab) / det, db = (haa * gb - hab * ga) / det;
    a -= da; b -= db; if (Math.abs(da) + Math.abs(db) < 1e-5) break;
  }
  return { a: clamp(a, 0.3, 2.5), b: clamp(b, -2, 2), n };
}
export function calibrator(st) {
  if (!st._cal) st._cal = { u: plattFit(st.cal.u), s: plattFit(st.cal.s) };
  return st._cal;
}

/** Вероятность правильного ответа для каждого вопроса «сейчас». */
export function computeProbs(ctx, st, now, nn = null) {
  const pc = new Float32Array(ctx.N);
  const lam = nn ? nnWeight(nn.meta) : 0, cal = calibrator(st);
  for (let ix = 0; ix < ctx.N; ix++) {
    const n = st.n[ix], g = 1 / ctx.units[ix].a.length;
    let p;
    if (n > 0) p = g + (1 - g) * st.L[ix] * retr(st.S[ix], (now - st.last[ix]) / DAY) * (1 - PAR.slip);
    else p = priorCorrect(ctx, st, ix);
    { const c = n > 0 ? cal.s : cal.u; p = sigm(c.a * logit(clamp(p, 0.02, 0.98)) + c.b); }
    if (lam > 0) p = (1 - lam) * p + lam * (1 - nn.model.predict(makeX(ctx, st, ix, now, 0)));
    pc[ix] = clamp(p, 0.03, 0.99);
  }
  return pc;
}

// ───────────────────────── обучение нейросети ─────────────────────────
export async function trainNN(ctx, log, { epochs = 28, seed = 11, maxN = 2500, onProgress, yieldFn } = {}) {
  const { samples: all } = replay(ctx, log.slice(-maxN), true);
  const n = all.length;
  if (n < 40) return null;
  const rnd = mulberry32(seed);
  const pos = all.filter((s) => s.y === 1).length;
  const wPos = pos ? clamp((n - pos) / pos, 0.5, 4) : 1;
  all.forEach((s) => { s.w = s.y ? wPos : 1; });
  const fit = async (set, label) => {
    const m = new MLP([DIM, 16, 8, 1], seed);
    for (let e = 0; e < epochs; e++) {
      m.trainEpoch(set, { lr: 0.01, l2: 2e-3, batch: 32, rnd });
      if (onProgress) onProgress(label, (e + 1) / epochs);
      if (yieldFn) await yieldFn();
    }
    return m;
  };
  let valAuc = null;
  if (n >= 60) {
    const cut = Math.floor(n * 0.8), tr = all.slice(0, cut), va = all.slice(cut);
    const mA = await fit(tr, 'check');
    valAuc = auc(va.map((s) => mA.predict(s.x)), va.map((s) => s.y));
  }
  const model = await fit(all, 'final');
  return { model, meta: { n, auc: valAuc, ts: Date.now(), pos } };
}

// ───────────────────────── похожие вопросы ─────────────────────────
export function similarity(ctx, a, b) {
  const [x, y] = ctx.vec[a].size < ctx.vec[b].size ? [ctx.vec[a], ctx.vec[b]] : [ctx.vec[b], ctx.vec[a]];
  let s = 0; x.forEach((w, k) => { const v = y.get(k); if (v) s += w * v; });
  return s;
}

export function neighbors(ctx, ix, k = 3, minSim = 0.3) {
  const key = ix + ':' + k + ':' + minSim;
  if (ctx._nb.has(key)) return ctx._nb.get(key);
  const r = [];
  for (let j = 0; j < ctx.N; j++) {
    if (j === ix || ctx.units[j].id === ctx.units[ix].id) continue;
    const s = similarity(ctx, ix, j);
    if (s >= minSim) r.push({ ix: j, s });
  }
  r.sort((a, b) => b.s - a.s);
  const out = r.slice(0, k);
  ctx._nb.set(key, out);
  return out;
}

// ───────────────────────── подбор вопросов ─────────────────────────
/** Вопрос, верно решённый 3 раза подряд, откладывается минимум на неделю (или на срок стабильности памяти). */
export function isDeferred(st, ix, now) {
  return st.streak[ix] >= 3 && !st.lastWrong[ix] && now < st.last[ix] + Math.max(7, st.S[ix]) * DAY;
}

/** Самые «частые» ошибки: сколько раз ошибались, повторные провалы, свежесть, текущая слабость. */
export function frequentErrors(ctx, st, now, pc, k = 20) {
  const rows = [];
  for (let ix = 0; ix < ctx.N; ix++) {
    const wrong = st.n[ix] - st.ok[ix];
    if (!wrong) continue;
    const age = (now - st.last[ix]) / DAY;
    const score = (wrong + 0.7 * st.lapses[ix] + (st.lastWrong[ix] ? 1.2 : 0)) * Math.exp(-age / 45) + 0.8 * (1 - pc[ix]) - (isDeferred(st, ix, now) ? 3 : 0);
    rows.push({ ix, wrong, n: st.n[ix], score });
  }
  rows.sort((a, b) => b.score - a.score);
  const out = [];
  for (const r of rows) {
    if (out.length >= k) break;
    if (out.some((o) => similarity(ctx, o.ix, r.ix) > 0.85)) continue;
    out.push(r);
  }
  return out;
}
export function unresolvedErrors(ctx, st, now, days = 14) {
  const r = [];
  for (let ix = 0; ix < ctx.N; ix++) if (st.n[ix] && st.lastWrong[ix] && now - st.last[ix] < days * DAY) r.push(ix);
  return r;
}

function topicWeakness(ctx, st) {
  // 0..1: насколько тема хуже вашего среднего (по сглаженной доле ошибок)
  const base = (st.glob.ok + 0.65 * 5) / (st.glob.n + 5);
  return Array.from({ length: ctx.nT }, (_, t) => {
    const g = st.gs.get('t:' + t) || [0, 0];
    const r = (g[0] + base * 6) / (g[1] + 6);
    return clamp((base - r) * 3, 0, 1);
  });
}

export function coFailPairs(ctx, st, minShared = 8) {
  const bySess = new Map();
  for (const a of st.attempts) {
    if (!a.s) continue;
    const u = ctx.units[a.ix];
    let m = bySess.get(a.s); if (!m) { m = new Map(); bySess.set(a.s, m); }
    u.tp.forEach((tp) => { const c = m.get(tp) || [0, 0]; c[0]++; if (!a.ok) c[1]++; m.set(tp, c); });
  }
  const vars = new Map(); // topic → [{sess, err}]
  bySess.forEach((m, s) => m.forEach((c, tp) => { if (c[0] >= 2) { if (!vars.has(tp)) vars.set(tp, new Map()); vars.get(tp).set(s, c[1] > 0 ? 1 : 0); } }));
  const out = [], tps = [...vars.keys()];
  for (let i = 0; i < tps.length; i++) for (let j = i + 1; j < tps.length; j++) {
    const A = vars.get(tps[i]), B = vars.get(tps[j]);
    let n11 = 0, n10 = 0, n01 = 0, n00 = 0;
    A.forEach((a, s) => { const b = B.get(s); if (b === undefined) return; if (a && b) n11++; else if (a) n10++; else if (b) n01++; else n00++; });
    const n = n11 + n10 + n01 + n00;
    if (n < minShared || n11 < 3) continue;
    const den = Math.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00));
    if (!den) continue;
    const raw = (n11 * n00 - n10 * n01) / den;
    if (n * raw * raw < 6.63) continue; // χ², p<0.01: отсекаем случайные совпадения на малых выборках
    out.push({ a: tps[i], b: tps[j], phi: raw * n / (n + 4), shared: n, both: n11 });
  }
  return out.sort((x, y) => y.phi - x.phi);
}

/** Строит список индексов вопросов для сессии. */
export function buildSession(ctx, st, opts) {
  const { mode = 'smart', size = 20, now = Date.now(), rnd = Math.random, topic = null, ticket = null } = opts;
  const pc = opts.pc || computeProbs(ctx, st, now, opts.nn);
  if (mode === 'ticket') return ctx.tickets[ticket].slice();
  if (mode === 'diag') return diagnostic(ctx, st, size, rnd);
  if (mode === 'cards') {
    // карточки — для того, что ещё не выучено: новое, недавние ошибки, забываемое
    const base = buildSession(ctx, st, { ...opts, mode: 'smart', size: size * 2, pc });
    const need = base.filter((ix) => !st.n[ix] || st.lastWrong[ix] || retrievability(st, ix, now) < 0.75);
    return (need.length >= Math.min(size, 6) ? need : base).slice(0, size);
  }
  if (mode === 'freq') return interleave(ctx, frequentErrors(ctx, st, now, pc, size).map((r) => r.ix));

  const cand = [];
  for (let ix = 0; ix < ctx.N; ix++) {
    if (topic !== null && !ctx.units[ix].tp.includes(topic)) continue;
    cand.push(ix);
  }
  const R = (ix) => retrievability(st, ix, now);
  if (mode === 'errors') {
    return unresolvedErrors(ctx, st, now, 60).filter((ix) => topic === null || ctx.units[ix].tp.includes(topic))
      .sort((a, b) => (pc[a] - pc[b]) || (st.last[a] - st.last[b])).slice(0, size);
  }
  if (mode === 'review') {
    return cand.filter((ix) => st.n[ix] && R(ix) < 0.85).sort((a, b) => R(a) - R(b)).slice(0, size);
  }
  const weak = topicWeakness(ctx, st);
  // выученное (3 верных подряд) откладываем, если хватает других вопросов
  const active = cand.filter((ix) => !isDeferred(st, ix, now));
  if (active.length >= size * 2) { cand.length = 0; cand.push(...active); }
  const errs = unresolvedErrors(ctx, st, now, 14);
  const cos = coFailPairs(ctx, st);
  const recentFailTopics = new Set();
  st.attempts.slice(-60).forEach((a) => { if (!a.ok) ctx.units[a.ix].tp.forEach((t) => recentFailTopics.add(t)); });
  const linked = new Set();
  cos.filter((p) => p.phi >= 0.35).forEach((p) => { if (recentFailTopics.has(p.a)) linked.add(p.b); if (recentFailTopics.has(p.b)) linked.add(p.a); });
  const coverageNeed = 0.25 + 0.75 * (1 - st.seen / ctx.N);
  const scored = cand.map((ix) => {
    const u = ctx.units[ix], seen = st.n[ix] > 0;
    const perr = seen ? 1 - pc[ix] : Math.max(1 - pc[ix], 0.4); // нетронутый вопрос — всегда риск на экзамене
    const due = seen ? 1 - R(ix) : 0;
    const wk = u.tp.reduce((s, t) => s + weak[t], 0) / u.tp.length;
    const lk = u.tp.some((t) => linked.has(t)) ? 1 : 0;
    let sim = 0;
    if (errs.length) for (const e of errs) if (e !== ix) { const s = similarity(ctx, ix, e); if (s > sim) sim = s; }
    const age = (now - st.last[ix]) / 60000;
    const lw = st.lastWrong[ix] ? 0.4 : 1; // недавнюю ошибку можно повторить раньше
    const pen = seen ? (age < 10 ? -1 : age < 180 ? -0.5 * lw : age < 1440 ? -0.18 * lw : 0) : 0;
    const sc = 0.5 * perr + 0.22 * due + 0.1 * (seen ? 0 : coverageNeed) + 0.08 * wk + 0.05 * lk + 0.05 * (sim > 0.35 ? sim : 0) + pen + (rnd() - 0.5) * 0.06;
    return { ix, sc };
  }).sort((a, b) => b.sc - a.sc);

  // Состав занятия: доля новых вопросов убывает по мере покрытия базы, остальное — слабые и «пора повторить».
  const coverage = st.seen / ctx.N;
  const newShare = topic !== null ? 0.4 : clamp(0.6 - 0.3 * coverage, 0.25, 0.6);
  const fresh = scored.filter((c) => !st.n[c.ix]), old = scored.filter((c) => st.n[c.ix]);
  let nNew = Math.min(fresh.length, Math.round(size * newShare));
  if (old.length < size - nNew) nNew = Math.min(fresh.length, size - old.length);
  const picked = [...mmr(ctx, fresh, nNew), ...mmr(ctx, old, size - nNew)];
  if (picked.length < size) picked.push(...mmr(ctx, scored.filter((c) => !picked.includes(c.ix)), size - picked.length));
  return interleave(ctx, picked);
}

/** Жадный отбор с штрафом за перекос по теме и почти одинаковые вопросы (MMR). */
function mmr(ctx, scored, k) {
  const picked = [], pool = scored.slice(0, 220), topCount = new Map();
  while (picked.length < k && pool.length) {
    let best = -1, bs = -Infinity;
    for (let i = 0; i < pool.length; i++) {
      const c = pool[i], u = ctx.units[c.ix];
      let pen = 0;
      u.tp.forEach((t) => { pen += 0.1 * (topCount.get(t) || 0) / u.tp.length; });
      for (const p of picked) if (similarity(ctx, c.ix, p) > 0.8) { pen += 0.4; break; }
      const v = c.sc - pen;
      if (v > bs) { bs = v; best = i; }
    }
    const c = pool.splice(best, 1)[0];
    picked.push(c.ix);
    ctx.units[c.ix].tp.forEach((t) => topCount.set(t, (topCount.get(t) || 0) + 1));
  }
  return picked;
}

function interleave(ctx, list) {
  const rest = list.slice(), out = [];
  let lastT = -1;
  while (rest.length) {
    let i = rest.findIndex((ix) => ctx.units[ix].tp[0] !== lastT);
    if (i < 0) i = 0;
    const ix = rest.splice(i, 1)[0];
    out.push(ix); lastT = ctx.units[ix].tp[0];
  }
  return out;
}

function diagnostic(ctx, st, size, rnd) {
  const byTopic = Array.from({ length: ctx.nT }, () => []);
  ctx.units.forEach((u, ix) => { if (!st.n[ix]) byTopic[u.tp[0]].push(ix); });
  const keys = byTopic.map((l, t) => ({ t, k: l.length ? Math.pow(rnd(), 1 / l.length) : -1 })).filter((x) => x.k >= 0)
    .sort((a, b) => b.k - a.k).slice(0, size);
  return interleave(ctx, keys.map(({ t }) => byTopic[t][Math.floor(rnd() * byTopic[t].length)]));
}

/** Большая диагностика: size вопросов без повторов, равномерно по темам.
 *  used — id вопросов из прошлых больших диагностик: их берём в последнюю очередь, поэтому раунды не пересекаются,
 *  пока в базе есть свежие вопросы. Внутри темы предпочитаем реже виденные (больше новой информации для модели). */
export function diagnostic100(ctx, st, used = new Set(), rnd = Math.random, size = 100) {
  const key = (ix) => Math.min(st.n[ix] || 0, 6) * 2 + rnd();
  const out = [];
  // два прохода: сначала только свежие вопросы, и лишь если их не хватает — уже использованные
  [false, true].forEach((useUsed) => {
    const lists = Array.from({ length: ctx.nT }, () => []);
    ctx.units.forEach((u, ix) => { if (used.has(u.id) === useUsed) lists[u.tp[0]].push(ix); });
    lists.forEach((l) => l.sort((a, b) => key(a) - key(b)));
    const pos = lists.map(() => 0);
    for (let guard = 0; out.length < size && guard < size * 2 + ctx.nT; guard++) {
      let moved = false;
      for (const t of shuffle([...lists.keys()], rnd)) {
        if (out.length >= size) break;
        if (pos[t] < lists[t].length) { out.push(lists[t][pos[t]++]); moved = true; }
      }
      if (!moved) break;
    }
  });
  const fresh = out.filter((ix) => !used.has(ctx.units[ix].id)).length;
  return { list: interleave(ctx, out), fresh };
}

// ───────────────────────── экзамен ─────────────────────────
/** Доп. вопросы: на каждый блок (по 5 вопросов) с ошибкой — тот же блок из другого билета. */
export function examExtra(ctx, ticket, errBlocks, rnd = Math.random) {
  const others = shuffle(Object.keys(ctx.tickets).map(Number).filter((t) => t !== ticket), rnd);
  const out = [];
  errBlocks.forEach((b, i) => out.push(...ctx.tickets[others[i]].slice(b * 5, b * 5 + 5)));
  return out;
}

export function simulateExam(ctx, pc, rnd = Math.random, sims = 1500) {
  const T = Object.keys(ctx.tickets).map(Number);
  let pass = 0, errSum = 0;
  for (let s = 0; s < sims; s++) {
    const t = T[Math.floor(rnd() * T.length)], list = ctx.tickets[t];
    const eb = [];
    for (let i = 0; i < 20; i++) if (rnd() > pc[list[i]]) eb.push(Math.floor(i / 5));
    errSum += eb.length;
    if (eb.length > 2) continue;
    let ok = true;
    for (const b of eb) {
      let t2 = T[Math.floor(rnd() * T.length)]; if (t2 === t) t2 = T[(T.indexOf(t) + 1) % T.length];
      for (let i = b * 5; i < b * 5 + 5; i++) if (rnd() > pc[ctx.tickets[t2][i]]) ok = false;
    }
    if (ok) pass++;
  }
  return { pass: pass / sims, errors: errSum / sims };
}

/** Точный (детерминированный) расчёт шанса сдать: усредняет по всем 40 билетам, без случайности.
 *  Правила: 0 ошибок — сдал; 1–2 ошибки — на каждую +5 вопросов из того же блока другого билета, все верно; 3+ — не сдал. */
export function examReadiness(ctx, pc) {
  const T = Object.keys(ctx.tickets).map(Number);
  const blockOk = T.map((t) => [0, 1, 2, 3].map((b) => { let q = 1; for (let i = b * 5; i < b * 5 + 5; i++) q *= pc[ctx.tickets[t][i]]; return q; }));
  const sumB = [0, 1, 2, 3].map((b) => blockOk.reduce((a, r) => a + r[b], 0));
  let pass = 0, errors = 0;
  T.forEach((t, k) => {
    const list = ctx.tickets[t], ok = list.map((ix) => pc[ix]), er = ok.map((p) => 1 - p);
    const Q = [0, 1, 2, 3].map((b) => (sumB[b] - blockOk[k][b]) / (T.length - 1));
    const all = ok.reduce((a, p) => a * p, 1);
    let one = 0, two = 0;
    for (let i = 0; i < 20; i++) {
      const wo = ok[i] > 1e-9 ? all / ok[i] : ok.reduce((a, p, j) => (j === i ? a : a * p), 1);
      one += er[i] * wo * Q[Math.floor(i / 5)];
      for (let j = i + 1; j < 20; j++) {
        const w2 = ok.reduce((a, p, m) => (m === i || m === j ? a : a * p), 1);
        two += er[i] * er[j] * w2 * Q[Math.floor(i / 5)] * Q[Math.floor(j / 5)];
      }
    }
    pass += all + one + two; errors += er.reduce((a, b) => a + b, 0);
  });
  return { pass: pass / T.length, errors: errors / T.length };
}

/** Подбор личных параметров по журналу: покоординатный поиск по сетке, цель — лог-потери прогноза ответа
 *  на уже виденных вопросах + штраф за уход от типичных значений (мало данных → параметры почти не меняются). */
const FIT_GRID = { fz: [0.5, 0.7, 1, 1.4, 2, 3, 4.5], slip: [0.03, 0.08, 0.15], learn: [0.15, 0.3, 0.5, 0.7], gf: [0.7, 1, 1.4, 2], s0: [1, 1.5, 2.5], lat: [0, 0.4, 0.8] };
function fitLoss(ctx, log, par) {
  setParams(par); const st = replay(ctx, log); let ll = 0;
  for (const [x, y] of st.cal.s) { const p = clamp(sigm(x), 0.02, 0.98); ll -= Math.log(y ? p : 1 - p); }
  for (const k in par) { const d = Math.log(par[k] / PAR_DEFAULT[k] || 1e-9); if (k === 'lat') { ll += 6 * par[k] * par[k]; } else ll += 10 * d * d; }
  return [ll, st.cal.s.length];
}
export function fitParams(ctx, log, start = null) {
  const keep = { ...PAR };
  try {
    let best = { ...PAR_DEFAULT, ...(start || {}) }, [cur, n] = fitLoss(ctx, log, best);
    if (n < 150) return { par: { ...PAR_DEFAULT }, n, gain: 0 };
    const base = cur;
    for (let pass = 0; pass < 2; pass++) {
      let moved = false;
      for (const k of Object.keys(FIT_GRID)) for (const v of FIT_GRID[k]) {
        if (v === best[k]) continue; const [l] = fitLoss(ctx, log, { ...best, [k]: v });
        if (l < cur - 0.5) { cur = l; best = { ...best, [k]: v }; moved = true; }
      }
      if (!moved) break;
    }
    return { par: best, n, gain: (base - cur) / n };
  } finally { setParams(keep); }
}

/** Диапазон шанса сдать (≈80%-й интервал). Учитывает неопределённость трёх уровней: ваш общий уровень,
 *  уровень в каждой теме и «трудность» каждого конкретного вопроса. Чем больше ответов, тем уже диапазон. */
const UNC = 1.5, MODEL_ERR = 0.03; // MODEL_ERR — систематическая ошибка модели, измеренная стендом (≈3 п.п.)
export function readinessRange(ctx, st, pc, now, K = 48, rnd = mulberry32(12345)) {
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
  const nEff = st.cal.u.length + st.cal.s.length, sdG = UNC / Math.sqrt(0.2 * (nEff + 8));
  const tn = Array.from({ length: ctx.nT }, (_, t) => { const g = st.gs0.get('t:' + t); return g ? g[1] : 0; });
  const lg = Float32Array.from(pc, (p) => logit(clamp(p, 0.02, 0.98))), buf = new Float32Array(ctx.N), res = [];
  for (let k = 0; k < K; k++) {
    const dg = gauss() * sdG, dt = tn.map((n) => gauss() * UNC * 0.8 / Math.sqrt(n + 2));
    for (let ix = 0; ix < ctx.N; ix++) {
      const n = st.n[ix], sdI = UNC * (n === 0 ? 0.7 : 0.5 / Math.sqrt(n));
      buf[ix] = clamp(sigm(lg[ix] + dg + dt[ctx.units[ix].tp[0]] + gauss() * sdI), 0.03, 0.99);
    }
    res.push(examReadiness(ctx, buf).pass);
  }
  res.sort((a, b) => a - b);
  return { lo: Math.max(0, res[Math.floor(K * 0.1)] - MODEL_ERR), hi: Math.min(1, res[Math.ceil(K * 0.9) - 1] + MODEL_ERR), mid: examReadiness(ctx, pc).pass };
}

// ───────────────────────── прогресс ─────────────────────────
export function progress(ctx, st, now) {
  let mastered = 0, learning = 0, due = 0, solid = 0, depth = 0, deferred = 0;
  const topics = Array.from({ length: ctx.nT }, () => ({ n: 0, seen: 0, mastered: 0, a: 0, att: 0 }));
  ctx.units.forEach((u, ix) => {
    const m = topics[u.tp[0]]; m.n++;
    if (!st.n[ix]) return;
    m.seen++; m.a += st.ok[ix]; m.att += st.n[ix];
    const R = retrievability(st, ix, now);
    depth += Math.min(1, st.S[ix] / 21) * (st.lastWrong[ix] ? 0.5 : 1);
    if (st.S[ix] >= 14 && !st.lastWrong[ix]) { mastered++; m.mastered++; if (st.S[ix] >= 45) solid++; } else learning++;
    if (R < 0.85) due++;
    if (isDeferred(st, ix, now)) deferred++;
  });
  const tickets = {};
  for (const t of Object.keys(ctx.tickets)) {
    let a = 0, ok = 0;
    ctx.tickets[t].forEach((ix) => { if (st.n[ix]) { a++; if (!st.lastWrong[ix]) ok++; } });
    tickets[t] = { answered: a, ok };
  }
  return { seen: st.seen, mastered, solid, learning, due, deferred, depth: depth / ctx.N, topics, tickets, errors: unresolvedErrors(ctx, st, now, 60).length };
}

// ───────────────────────── анализ ошибок ─────────────────────────
export function keyLabel(ctx, key) {
  const [k, v] = [key[0], key.slice(2)];
  if (k === 't') return ctx.topics[+v];
  if (k === 'c') return `Раздел ${v} ПДД · ${PDD_CHAPTERS[v] || ''}`.trim();
  if (k === 'a') return ARCHETYPES[+v].label;
  if (k === 'i') return v === '1' ? 'вопросы с картинкой' : 'вопросы без картинки';
  if (k === 'p') return `Пункт ${v} ПДД`;
  return key;
}

export function lift(ctx, st, { minN = 6 } = {}) {
  const tot = st.glob.n;
  if (!tot) return { weak: [], strong: [], base: 0 };
  const p0 = clamp(1 - st.glob.ok / tot, 0.05, 0.95);
  const rows = [];
  st.gs.forEach((g, key) => {
    const n = g[1], e = g[1] - g[0];
    if (n < minN) return;
    const z = (e - n * p0) / Math.sqrt(n * p0 * (1 - p0));
    rows.push({ key, kind: key[0], label: keyLabel(ctx, key), n, e, rate: e / n, lift: (e / n) / p0, z });
  });
  const weak = rows.filter((r) => r.z >= 1.5 && r.rate >= p0 * 1.25 && r.rate >= 0.15 && r.kind !== 'i').sort((a, b) => b.z - a.z);
  const strong = rows.filter((r) => r.z <= -1.5 && r.n >= 8 && r.kind !== 'i').sort((a, b) => a.z - b.z);
  return { weak, strong, base: p0, rows };
}

function permKind(text) { return PERM_RE.test(text.trim()) ? 1 : PROH_RE.test(text.trim()) ? -1 : 0; }

export function analyze(ctx, st, now = Date.now()) {
  const A = st.attempts, out = [];
  if (A.length < 15) return { insights: [], lift: lift(ctx, st), pairs: [], enough: false };
  const L = lift(ctx, st);
  const errs = A.filter((a) => !a.ok), oks = A.filter((a) => a.ok);

  // 1. позиция выбранного ответа
  const wrongWithPos = errs.filter((a) => a.dp !== undefined && ctx.units[a.ix].a.length >= 3);
  if (wrongWithPos.length >= 12) {
    const cnt = {}; wrongWithPos.forEach((a) => { cnt[a.dp] = (cnt[a.dp] || 0) + 1; });
    const [pos, c] = Object.entries(cnt).sort((a, b) => b[1] - a[1])[0];
    const exp = wrongWithPos.reduce((s) => s + 1 / 3, 0);
    const z = (c - exp) / Math.sqrt(wrongWithPos.length * (1 / 3) * (2 / 3));
    if (z >= 2) out.push({ id: 'posbias', level: 'warn', title: 'Тянет к одному месту в списке',
      text: `Среди ошибок вариант №${+pos + 1} выбран в ${Math.round(100 * c / wrongWithPos.length)}% случаев (случайно было бы ≈33%). Вы, вероятно, угадываете «по привычке». Перед ответом сначала сформулируйте правило, потом читайте варианты.` });
  }
  // 2. «разрешающий» уклон
  let permWrong = 0, permAll = 0;
  errs.forEach((a) => {
    const u = ctx.units[a.ix]; if (a.ch === undefined) return;
    const kinds = u.a.map(permKind);
    if (!kinds.includes(1) || !kinds.includes(-1)) return;
    permAll++; if (kinds[a.ch] === 1) permWrong++;
  });
  if (permAll >= 8 && permWrong / permAll >= 0.7) out.push({ id: 'perm', level: 'warn', title: 'Склонность выбирать «можно / разрешено»',
    text: `В ${Math.round(100 * permWrong / permAll)}% ошибок («да/нет», «разрешено/запрещено») вы выбирали разрешающий вариант. Если сомневаетесь — ищите в правиле запрет или исключение: в ПДД их больше, чем кажется.` });
  if (permAll >= 8 && permWrong / permAll <= 0.3) out.push({ id: 'prohib', level: 'warn', title: 'Склонность перестраховываться',
    text: `В ${Math.round(100 * (1 - permWrong / permAll))}% ошибок вы выбирали запрещающий вариант там, где правило разрешает. Проверяйте: нет ли в пункте ПДД явного разрешения или исключения.` });
  // 3. скорость
  const mOk = median(oks.filter((a) => a.ms > 0).map((a) => a.ms));
  const eMs = errs.filter((a) => a.ms > 0);
  if (mOk && eMs.length >= 8) {
    const fast = eMs.filter((a) => a.ms < mOk * 0.5).length / eMs.length;
    const slow = eMs.filter((a) => a.ms > mOk * 1.6).length / eMs.length;
    if (fast >= 0.4) out.push({ id: 'fast', level: 'warn', title: 'Много поспешных ошибок',
      text: `${Math.round(fast * 100)}% ошибок — быстрее половины вашего обычного времени. Это невнимательность, а не незнание: читайте вопрос до конца, особенно слова «не», «только», «всегда».` });
    else if (slow >= 0.45) out.push({ id: 'slow', level: 'info', title: 'Ошибки после долгих раздумий',
      text: `${Math.round(slow * 100)}% ошибок — после долгих сомнений. Значит, тема не уложилась в голове: читайте разбор и возвращайтесь к вопросу — алгоритм повторит его в ближайшие дни.` });
  }
  // 4. усталость
  const sess = new Map();
  A.forEach((a) => { if (a.s) { if (!sess.has(a.s)) sess.set(a.s, []); sess.get(a.s).push(a); } });
  const long = [...sess.values()].filter((l) => l.length >= 15);
  if (long.length >= 3) {
    let f = [0, 0], l = [0, 0];
    long.forEach((s) => { const k = Math.floor(s.length / 3); s.slice(0, k).forEach((a) => { f[0] += a.ok; f[1]++; }); s.slice(-k).forEach((a) => { l[0] += a.ok; l[1]++; }); });
    const d = f[0] / f[1] - l[0] / l[1];
    if (d >= 0.12) out.push({ id: 'fatigue', level: 'info', title: 'К концу сессии точность падает',
      text: `В начале занятия вы отвечаете верно на ${Math.round(100 * f[0] / f[1])}%, в конце — на ${Math.round(100 * l[0] / l[1])}%. Лучше заниматься по 10–15 вопросов, но чаще.` });
  }
  // 5. вопросы-ловушки
  const traps = ctx.units.map((u, ix) => ix).filter((ix) => st.lapses[ix] >= 2);
  if (traps.length >= 2) out.push({ id: 'traps', level: 'warn', title: `Вопросы-ловушки: ${traps.length}`,
    text: 'Вы ошибались в них повторно. Они будут повторяться чаще; прочитайте разбор и сравните с «похожими вопросами» под ним.', action: { type: 'errors' } });
  // 6. слабые зоны и связки
  L.weak.slice(0, 3).forEach((w, i) => out.push({ id: 'weak' + i, level: 'warn', title: `Слабое место: ${w.label}`,
    text: `Ошибок ${Math.round(w.rate * 100)}% (${w.e} из ${w.n}) при вашем среднем ${Math.round(L.base * 100)}% — в ${w.lift.toFixed(1)} раза чаще обычного.`,
    action: w.kind === 't' ? { type: 'topic', topic: +w.key.slice(2) } : undefined }));
  const pairs = coFailPairs(ctx, st).filter((p) => p.phi >= 0.35).slice(0, 4);
  pairs.forEach((p, i) => out.push({ id: 'pair' + i, level: 'info', title: 'Ошибки идут связкой',
    text: `Темы «${ctx.topics[p.a]}» и «${ctx.topics[p.b]}» часто «проваливаются» в одних и тех же занятиях (связь φ=${p.phi.toFixed(2)}, ${p.both} из ${p.shared}). Разбирайте их вместе — алгоритм подмешивает их друг к другу.` }));
  L.strong.slice(0, 2).forEach((w, i) => out.push({ id: 'strong' + i, level: 'good', title: `Сильная сторона: ${w.label}`,
    text: `Всего ${Math.round(w.rate * 100)}% ошибок на ${w.n} ответах. Такие вопросы будут появляться реже.` }));
  return { insights: out, lift: L, pairs, enough: true };
}

/** Персональный разбор конкретной ошибки (без нейросети, по вашей истории). */
export function diagnose(ctx, st, ix, chosen, ms, now = Date.now()) {
  const u = ctx.units[ix], out = [];
  const ch = u.a[chosen], ok = u.a[u.c];
  const qt = new Set(tokens(u.q));
  const overlap = tokens(ch).filter((w) => qt.has(w)).length;
  if (overlap >= 2 && overlap > tokens(ok).filter((w) => qt.has(w)).length)
    out.push('Выбранный вариант повторяет слова из вопроса — это самая частая ловушка: звучит знакомо, но отвечает на другое.');
  const kc = permKind(ch), ko = permKind(ok);
  if (kc === 1 && ko === -1) out.push('Вы выбрали разрешающий ответ, а правило здесь запрещает.');
  if (kc === -1 && ko === 1) out.push('Вы выбрали запрещающий ответ, а правило здесь разрешает.');
  const nums = (s) => (s.match(/\d+([.,]\d+)?/g) || []).join('|');
  if (nums(ch) && nums(ch) !== nums(ok)) out.push('Варианты различаются числами. Такие значения нужно просто выучить — запишите это число рядом с пунктом ПДД.');
  const medOk = median(st.attempts.filter((a) => a.ok && a.ms > 0).map((a) => a.ms));
  if (ms && medOk && ms < medOk * 0.5) out.push(`Вы ответили за ${(ms / 1000).toFixed(1)} с — вдвое быстрее обычного. Похоже, поспешили.`);
  if (ms && medOk && ms > medOk * 2) out.push(`Вы думали ${(ms / 1000).toFixed(0)} с — это дольше обычного: тема пока не «сидит».`);
  if (st.lapses[ix] >= 1) out.push(`Это ${st.lapses[ix] + 1}-я ошибка в этом вопросе. Он вернётся скоро и будет повторяться чаще.`);
  const g = st.gs.get('t:' + u.tp[0]);
  if (g && g[1] >= 5) out.push(`В теме «${ctx.topics[u.tp[0]]}» вы ошибаетесь в ${Math.round(100 * (1 - g[0] / g[1]))}% ответов (${g[1] - g[0]} из ${g[1]}).`);
  return out;
}

/** После ошибки вопрос возвращается через несколько шагов; рядом ставится похожий вопрос (проверка переноса). */
export function requeue(ctx, queue, cur, wrongIx, { gap = 3, maxRepeats = 2 } = {}) {
  const item = queue[cur];
  if ((item.rep || 0) < maxRepeats) queue.splice(Math.min(queue.length, cur + 1 + gap), 0, { ix: wrongIx, rep: (item.rep || 0) + 1 });
  if (!item.rep) {
    const inQ = new Set(queue.map((x) => x.ix));
    const nb = neighbors(ctx, wrongIx, 3, 0.4).find((n) => !inQ.has(n.ix));
    if (nb) queue.splice(Math.min(queue.length, cur + 1 + gap + 4), 0, { ix: nb.ix, rep: 0, similarTo: wrongIx });
  }
  return queue;
}
