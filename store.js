// Хранение в localStorage: история ответов, настройки, нейросеть, кэш ИИ-разборов.
const K = { log: 'pdd.log', set: 'pdd.settings', nn: 'pdd.nn', ai: 'pdd.ai', sid: 'pdd.sid' };
const get = (k, d) => { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch { return d; } };
const put = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); return true; } catch { return false; } };

export const DEFAULTS = { cat: 'ab', theme: 'dark', accent: null, vol: 70, glass: null, btngrad: true, xp: 0, ico: 'color', font: 'norms', pattern: true, radius: 'm', fs: 'm', anim: true, shuffle: true, goal: 40, haptic: true, confirm: false, rem: { on: false, time: '19:00', last: '' }, provider: 'none', key: '', model: 'claude-haiku-5-5', base: 'https://api.openai.com/v1' };

export const store = {
  settings: () => ({ ...DEFAULTS, ...get(K.set, {}) }),
  saveSettings: (s) => put(K.set, s),
  log: () => get(K.log, []),
  _t: 0,
  saveLog(log) { clearTimeout(this._t); this._t = setTimeout(() => put(K.log, log), 300); },
  flush(log) { clearTimeout(this._t); put(K.log, log); },
  nn: (c) => get(K.nn + '.' + c, null),
  saveNN: (c, o) => put(K.nn + '.' + c, o),
  ai: () => get(K.ai, {}),
  saveAI(m) { const keys = Object.keys(m); if (keys.length > 300) keys.slice(0, keys.length - 300).forEach((k) => delete m[k]); put(K.ai, m); },
  nextSid() { const n = get(K.sid, 0) + 1; put(K.sid, n); return n; },
  exportAll() { return { v: 1, ts: Date.now(), log: get(K.log, []), nn: { ab: get(K.nn + '.ab', null), cd: get(K.nn + '.cd', null) }, sid: get(K.sid, 0), settings: { ...get(K.set, {}), key: '' } }; },
  importAll(o) {
    if (!o || o.v !== 1 || !Array.isArray(o.log)) throw new Error('Неверный файл');
    put(K.log, o.log); put(K.nn + '.ab', o.nn?.ab || null); put(K.nn + '.cd', o.nn?.cd || null); put(K.sid, o.sid || 0);
    put(K.set, { ...DEFAULTS, ...(o.settings || {}), key: this.settings().key });
  },
  reset() { Object.values(K).forEach((k) => localStorage.removeItem(k)); ['ab', 'cd'].forEach((c) => localStorage.removeItem(K.nn + '.' + c)); },
};
