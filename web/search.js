'use strict';

const el = id => document.getElementById(id);
const question = el('q');
const form = el('ask');
const mode = form.elements.scope;
const wiki = mode[1];
let health = null;
let busy = false;
let copyTimer;

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text != null) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function icon(name) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  const use = document.createElementNS(ns, 'use');
  svg.setAttribute('class', 'icon');
  svg.setAttribute('aria-hidden', 'true');
  use.setAttribute('href', '#' + name);
  svg.append(use);
  return svg;
}

function message(id, text) {
  el(id).textContent = text;
  el(id).hidden = !text;
}

function controls() {
  const ready = health?.index_ready;
  el('send').disabled = busy || !ready;
  el('clear').hidden = !question.value;
  el('clear').disabled = busy;
  question.readOnly = busy;
  mode[0].disabled = busy;
  wiki.disabled = busy || !health?.external_enabled;
  el('index').disabled = busy;
  el('privacy').hidden = !wiki.checked;
  el('suggestions').hidden = busy || !ready || !el('result').hidden || !el('examples').childElementCount;
}

function edit() {
  question.style.height = 'auto';
  question.style.height = Math.min(200, question.scrollHeight + 2) + 'px';
  if (!busy) {
    el('result').hidden = true;
    document.body.classList.remove('has-result');
    if (health?.index_ready) message('notice', '');
    controls();
  }
}

function examples() {
  const items = [];
  if (health.corpus === 'Dataset_C') {
    items.push(['doc', 'Как подтвердить бронь переговорной «Контур»?'],
               ['clock', 'До какого времени подают заявку на разовый пропуск для посетителя?'],
               ['compare', 'Сколько человек помещается в зале «Маяк» и в переговорной «Контур»?']);
  } else if (health.corpus === 'Dataset_A') {
    items.push(['doc', 'Как создать корпоративную подпись в Thunderbird?'],
               ['clock', 'В какие дни выплачивается заработная плата?'],
               ['compare', 'Чем отличаются адаптация и модификация программы по регламенту создания ПО?']);
  }
  if (health.external_enabled) items.push(['world', 'Что такое RAG?', true]);
  if (items.length === 3 && health.corpus === 'Dataset_C') items.push(['doc', 'Сколько стоит аренда зала «Маяк»?']);
  el('examples').replaceChildren();
  for (const [symbol, text, external] of items) {
    const button = node('button', null, 'example');
    button.append(icon(symbol), node('span', text), icon('out'));
    if (external) button.title = 'Выбрать режим «Документы и Википедия»';
    button.onclick = () => {
      question.value = text;
      mode.value = external ? 'local_plus_external' : 'local_only';
      edit();
      question.focus();
    };
    el('examples').append(button);
  }
}

function showHealth(data) {
  health = data;
  const ready = data.index_ready;
  const corpus = data.corpus?.replace(/^Dataset_/, 'Dataset ');
  const qty = data.documents_indexed;
  const ending = new Intl.PluralRules('ru').select(qty);
  const docs = qty + ' ' + ({one:'документ',few:'документа',many:'документов'}[ending] || 'документов');
  el('health').textContent = ready ? [corpus, docs].filter(Boolean).join(' · ') : 'Нет индекса';
  el('status').classList.toggle('ready', ready);
  const details = el('details');
  details.replaceChildren();
  for (const [name, value] of [
    ['Индекс', ready ? 'Готов' : 'Требуется сборка'],
    ['Документов', qty], ['Фрагментов', data.chunks_indexed],
    ['Модель', data.model || 'Режим выдержек'],
    ['Википедия', data.external_enabled ? 'Включена' : 'Отключена']
  ]) details.append(node('dt', name), node('dd', value));
  if (!data.external_enabled) mode.value = 'local_only';
  el('index').hidden = ready;
  if (!ready) message('notice', 'Для поиска создайте индекс документов из папки DATA_DIR.');
  examples();
  controls();
}

async function request(path, body) {
  const options = body === undefined ? {} : {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)
  };
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) {
    const detail = typeof data.detail === 'string' && data.detail;
    throw new Error(data.error_message || detail || 'Не удалось обработать запрос.');
  }
  return data;
}

async function refresh() {
  try {
    showHealth(await request('/health'));
  } catch {
    message('health', 'Нет соединения');
    message('notice', 'Проверьте запуск сервиса и обновите страницу.');
  }
}

function begin(text) {
  busy = true;
  el('result').hidden = true;
  document.body.classList.add('has-result');
  message('notice', '');
  message('progress', text);
  controls();
}

function finish() {
  busy = false;
  message('progress', '');
  if (el('result').hidden) document.body.classList.remove('has-result');
  controls();
}

function citation(item, index, candidate = false) {
  const entry = document.createElement('details');
  const external = item.source_type === 'external';
  entry.open = !candidate && index < 2;
  const summary = document.createElement('summary');
  const badge = icon(external ? 'world' : 'doc');
  badge.classList.add('badge');
  const title = node('span', item.title || item.doc_id);
  const parts = [external ? 'Википедия' : item.doc_id, item.location];
  if (candidate) parts.unshift('№ ' + item.rank, 'Оценка ' + item.score.toFixed(3));
  title.append(node('small', parts.filter(Boolean).join(' · ')));
  summary.append(badge, title, icon('down'));
  summary.lastChild.classList.add('caret');
  entry.append(summary, node('blockquote', item.quote || item.excerpt));
  if (item.quote && item.quote !== item.excerpt) {
    const more = node('button', 'Показать весь фрагмент', 'plain expand');
    more.type = 'button';
    more.setAttribute('aria-expanded', 'false');
    more.onclick = () => {
      const open = more.getAttribute('aria-expanded') === 'true';
      entry.querySelector('blockquote').textContent = open ? item.quote : item.excerpt;
      more.textContent = open ? 'Показать весь фрагмент' : 'Свернуть фрагмент';
      more.setAttribute('aria-expanded', String(!open));
    };
    entry.append(more);
  }
  if (external && /^https?:\/\//i.test(item.url)) {
    const link = node('a', 'Открыть статью', 'link');
    link.href = item.url;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    link.append(icon('out'));
    entry.append(link);
  }
  if (!candidate && !external && /^\/documents\/[a-f0-9]{64}$/.test(item.download_url)) {
    const link = node('a', 'Скачать ' + item.doc_id + '.docx', 'link');
    link.href = item.download_url;
    link.download = item.doc_id + '.docx';
    link.append(icon('out'));
    entry.append(link);
  }
  if (!candidate) {
    entry.id = 'source-' + (index + 1);
    title.prepend(document.createTextNode((index + 1) + '. '));
  }
  return entry;
}

function renderAnswer(data, target, content) {
  const references = new Map(data.sources.map((item, i) => [item.reference, i + 1]));
  const answer = el(target);
  answer.replaceChildren();
  // Translate the model's internal references only when backed by a real citation.
  const pattern = /(?:chunk_id\s*:\s*)?["«]?\b(S\d+)\b["»]?/g;
  let start = 0;
  for (const match of content.matchAll(pattern)) {
    const n = references.get(match[1]);
    if (!n) continue;
    const link = node('a', '[' + n + ']', 'ref');
    link.href = '#source-' + n;
    link.title = 'К источнику ' + n;
    link.onclick = () => { el('source-' + n).open = true; };
    answer.append(content.slice(start, match.index), link);
    start = match.index + match[0].length;
  }
  answer.append(content.slice(start));
}

function result(data, seconds) {
  const answered = data.status === 'answered';
  el('result-title').hidden = answered;
  el('result-title').textContent = answered ? 'Ответ' : 'Недостаточно данных';
  el('time').textContent = seconds.toLocaleString('ru', {maximumFractionDigits:2}) + ' с';
  el('copy').hidden = !answered;
  el('copy').querySelector('span').textContent = 'Копировать';
  const short = data.short_answer || data.answer;
  renderAnswer(data, 'answer', short);
  let detail = data.detailed_answer || '';
  if (detail.startsWith(short)) detail = detail.slice(short.length).trim();
  if (answered && !detail && data.sources.length) {
    detail = data.sources.map(item => '«' + (item.quote || item.excerpt) + '»').join('\n\n');
  }
  el('detail-section').hidden = !answered || !detail;
  renderAnswer(data, 'detail-text', detail);
  const target = el(detail ? 'detail-text' : 'answer');
  if (answered) data.sources.forEach((source, i) => {
    const id = 'source-' + (i + 1);
    if (target.querySelector('a[href="#' + id + '"]')) return;
    const link = node('a', '[' + (i + 1) + ']', 'ref');
    link.href = '#' + id;
    link.title = 'Перейти к цитате ' + (i + 1);
    link.onclick = () => { el(id).open = true; };
    target.append(' ', link);
  });
  el('retry').hidden = answered || !health.external_enabled || wiki.checked;
  const status = data.external_source;
  const notes = {
    timeout:'Википедия не ответила за отведённое время. Использован локальный поиск.',
    unavailable:'Википедия недоступна. Поиск выполнен по документам.',
    error:'Ошибка обращения к Википедии. Поиск выполнен по документам.',
    disabled:'Внешний поиск отключён.',
    ok:status.used ? 'Использованы материалы Википедии.' : 'Поиск в Википедии не дал подтверждающих цитат.'
  };
  message('external', wiki.checked ? data.external_note || notes[status.status] : '');
  el('evidence').hidden = !data.sources.length;
  el('count').textContent = data.sources.length;
  el('sources').replaceChildren(...data.sources.map((item,i) => citation(item,i)));
  el('total').textContent = data.retrieved.length;
  el('ranking').open = false;
  el('ranking').hidden = !data.retrieved.length;
  el('hits').replaceChildren(...data.retrieved.map((item,i) => citation(item,i,true)));
  el('result').hidden = false;
}

form.onsubmit = async event => {
  event.preventDefault();
  if (busy || !health?.index_ready) return;
  const text = question.value.trim();
  if (!text) {
    message('notice', 'Введите вопрос или выберите пример.');
    question.focus();
    return;
  }
  begin(wiki.checked ? 'Ищем в документах и Википедии…' : 'Ищем в документах…');
  const start = performance.now();
  try {
    const data = await request('/ask', {question:text, mode:mode.value, top_k:5});
    result(data, (performance.now()-start)/1000);
  } catch (error) {
    message('notice', error.message || 'Проверьте доступность сервиса.');
  } finally {
    finish();
  }
};

el('index').onclick = async () => {
  begin('Создаём индекс…');
  try {
    const data = await request('/index', {});
    await refresh();
    if (data.errors.length) message('notice', 'Ошибок чтения при индексации: ' + data.errors.length);
  } catch (error) {
    message('notice', error.message);
  } finally {
    finish();
  }
};

question.oninput = edit;
question.onkeydown = event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
};
form.onchange = event => { if (event.target.name === 'scope') edit(); };
el('clear').onclick = () => { question.value = ''; edit(); question.focus(); };
el('retry').onclick = () => { mode.value='local_plus_external'; edit(); question.focus(); };
el('status').onclick = async () => { await refresh(); el('about').showModal(); };
el('copy').onclick = async () => {
  const label = el('copy').querySelector('span');
  try {
    await navigator.clipboard.writeText([el('answer').innerText, el('detail-text').innerText,
      ...Array.from(el('sources').querySelectorAll('details'), (entry, i) =>
        '[' + (i + 1) + '] ' + entry.querySelector('blockquote').textContent + '\n' +
        (entry.querySelector('a')?.href || ''))].filter(Boolean).join('\n\n'));
    label.textContent = 'Скопировано';
  } catch {
    message('notice', 'Браузер запретил копирование. Выделите текст ответа вручную.');
  }
  clearTimeout(copyTimer);
  copyTimer = setTimeout(() => { label.textContent = 'Копировать'; }, 2000);
};
refresh();
