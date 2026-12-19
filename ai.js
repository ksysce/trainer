// Необязательные ИИ-разборы. Ключ хранится только в вашем браузере и отправляется напрямую провайдеру.
const SYS = `Ты — опытный преподаватель ПДД РФ. Объясняй просто и по делу, на русском.
Опирайся ТОЛЬКО на официальное пояснение из запроса; не выдумывай номера пунктов и цифры, которых там нет.
Если вопрос с картинкой — картинки ты не видишь: опирайся на пояснение и не описывай детали рисунка.
Формат (коротко, суммарно до 180 слов, без вступлений):
**Правило простыми словами** — 1–2 предложения.
**Почему верный ответ верен** — 1–2 предложения.
**Почему ваш вариант неверен** — 1–2 предложения (если пользователь ошибся).
**Почему остальные неверны** — по одной фразе.
**Как запомнить** — приём или мнемоника.
**Пример из жизни** — одна ситуация на дороге.`;

async function call(cfg, system, user, max = 700) {
  if (!cfg.key) throw new Error('Не указан API-ключ (Настройки → ИИ-помощник).');
  if (cfg.provider === 'anthropic') {
    const r = await fetch('https://api.anthropic.com/v1/messages', {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-api-key': cfg.key, 'anthropic-version': '2023-06-01', 'anthropic-dangerous-direct-browser-access': 'true' },
      body: JSON.stringify({ model: cfg.model, max_tokens: max, system, messages: [{ role: 'user', content: user }] }),
    });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error?.message || 'Ошибка ' + r.status);
    return (j.content || []).map((c) => c.text || '').join('');
  }
  const r = await fetch(cfg.base.replace(/\/$/, '') + '/chat/completions', {
    method: 'POST',
    headers: { 'content-type': 'application/json', authorization: 'Bearer ' + cfg.key },
    body: JSON.stringify({ model: cfg.model, max_tokens: max, messages: [{ role: 'system', content: system }, { role: 'user', content: user }] }),
  });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error?.message || 'Ошибка ' + r.status);
  return j.choices?.[0]?.message?.content || '';
}

export function explain(cfg, u, chosen) {
  const opts = u.a.map((a, i) => `${i + 1}. ${a}${i === u.c ? '  ← ВЕРНЫЙ' : ''}${i === chosen ? '  ← ВЫБРАЛ ПОЛЬЗОВАТЕЛЬ' : ''}`).join('\n');
  const msg = `Вопрос: ${u.q}\n${u.im ? '(к вопросу есть картинка)\n' : ''}Варианты:\n${opts}\n\nОфициальное пояснение: ${u.e}${u.r ? ` (${u.r})` : ''}\n\n${chosen === u.c ? 'Пользователь ответил верно, но хочет разобраться глубже.' : 'Пользователь ошибся.'}`;
  return call(cfg, SYS, msg);
}

export function coach(cfg, summary) {
  const sys = 'Ты — тренер по подготовке к теоретическому экзамену ГИБДД. По сводке статистики составь план на 7 дней: по дням, коротко (1–2 строки на день), с упором на слабые места и повторение. В конце — 2 совета по технике ответа. Не выдумывай цифр, которых нет в сводке. Русский язык.';
  return call(cfg, sys, summary, 900);
}

/** Мини-разметка: **жирный**, переносы строк. Весь текст экранируется. */
export function md(t) {
  const esc = t.replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
  return esc.split(/\n{2,}|\n/).filter(Boolean).map((p) => `<p>${p.replace(/\*\*(.+?)\*\*/g, '<b>$1</b>')}</p>`).join('');
}
