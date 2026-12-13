import { rankPassages, highlightPassage } from './knowledge-index.js';

// The full directory stays readable with ordinary anchors when scripts are off.
const directory = document.querySelector('[data-directory]');
const scopes = [...document.querySelectorAll('[data-scope]')];
const groups = [...directory.querySelectorAll('[data-group]')];
const topics = [...directory.querySelectorAll('[data-topic]')];
const search = directory.querySelector('.catalog-query input');
const domain = directory.querySelector('select');
const status = directory.querySelector('[role=status]');
const reset = directory.querySelector('.catalog-result [data-reset]');
const empty = directory.querySelector('.directory-empty');
const normalize = value => value.normalize('NFKC').toLowerCase().replace(/\s/g, '');
const entries = [...directory.querySelectorAll('[data-entry]')].map(node => {
  const topic = node.closest('[data-topic]')?.dataset.topic;
  const text = [node.textContent, node.dataset.domain, node.dataset.keywords, topic].join(' ');
  // Treat short technical terms as word prefixes. "RAG" must not match "localStorage".
  const tokens = (text + ' ' + text.replace(/([a-z])([A-Z])/g, '$1 $2'))
    .toLowerCase().match(/[a-z0-9][a-z0-9+#*]*/g) || [];
  const index = normalize(text);
  const matches = term => /^[a-z0-9+#*]{1,3}$/.test(term)
    ? tokens.some(token => token.startsWith(term))
    : index.includes(term);
  return {node, group: node.closest('[data-group]').id, domain: node.dataset.domain, matches};
});
let scope = 'all';

function filterDirectory() {
  const terms = search.value.trim().split(/\s+/).map(normalize);
  const counts = new Map(groups.map(section => [section.id, 0]));
  let total = 0;
  for (const entry of entries) {
    const matches = (!domain.value || domain.value === entry.domain) &&
      terms.every(entry.matches);
    if (matches) {
      total++;
      counts.set(entry.group, counts.get(entry.group) + 1);
    }
    entry.node.hidden = !matches || (scope !== 'all' && scope !== entry.group);
  }
  groups.forEach(section => {
    section.hidden = !counts.get(section.id) || (scope !== 'all' && scope !== section.id);
  });
  topics.forEach(topic => {
    topic.hidden = !topic.querySelector('[data-entry]:not([hidden])');
  });
  counts.set('all', total);
  for (const link of scopes) {
    const key = link.dataset.scope;
    if (key === scope) link.setAttribute('aria-current', 'true');
    else link.removeAttribute('aria-current');
    link.querySelector('.scope-count').textContent = counts.get(key);
  }
  const matches = counts.get(scope);
  const filtered = scope !== 'all' || search.value.trim() || domain.value;
  status.textContent = filtered ? '找到 ' + matches + ' 个条目' : '';
  reset.hidden = !filtered;
  empty.hidden = matches > 0;
}

function writeState(push = false) {
  const url = new URL(location.href);
  for (const [key, value] of [['q', search.value.trim()], ['domain', domain.value]]) {
    if (value) url.searchParams.set(key, value);
    else url.searchParams.delete(key);
  }
  if (scope === 'all') url.searchParams.delete('group');
  else url.searchParams.set('group', scope);
  url.hash = '';
  if (url.href !== location.href) history[push ? 'pushState' : 'replaceState'](null, '', url);
}

function restore() {
  const url = new URL(location.href);
  search.value = (url.searchParams.get('q') || '').slice(0, search.maxLength);
  const selected = url.searchParams.get('domain');
  domain.value = [...domain.options].some(option => option.value === selected) ? selected : '';
  const key = url.searchParams.get('group') || url.hash.slice(1);
  scope = groups.some(section => section.id === key) ? key : 'all';
  filterDirectory();
}

function toTop() {
  if (directory.getBoundingClientRect().top < 60) {
    directory.scrollIntoView({block: 'start', behavior: 'instant'});
  }
}
scopes.forEach(link => link.addEventListener('click', event => {
  if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) return;
  event.preventDefault();
  scope = link.dataset.scope;
  filterDirectory();
  writeState(true);
  toTop();
}));
for (const node of directory.querySelectorAll('[data-reset]')) {
  node.addEventListener('click', () => {
    search.value = '';
    domain.value = '';
    scope = 'all';
    filterDirectory();
    writeState(true);
    toTop();
    search.focus({preventScroll: true});
  });
}
function onQueryChange() {
  filterDirectory();
  writeState();
}
search.addEventListener('input', onQueryChange);
domain.addEventListener('change', onQueryChange);
window.addEventListener('popstate', restore);
window.addEventListener('pageshow', restore);
directory.querySelector('.directory-controls').hidden = false;
restore();

// Use the same palette and cell indices as PixelKnit, including its sample picker.
async function loadSample(folder, item) {
  const response = await fetch(folder + item.file);
  if (!response.ok) throw new Error('Missing pattern');
  const {grid_data: rows, color_map: colors} = await response.json();
  if (!rows.length || !rows[0].length ||
      !rows.every(row => row.length === rows[0].length && row.every(cell => colors[cell]?.length === 3))) {
    throw new Error('Invalid pattern');
  }
  return {rows, colors, name: item.name, title: item.displayName};
}

async function previewPatterns(figure) {
  const folder = figure.dataset.samples;
  const canvas = figure.querySelector('canvas');
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  // Older PixelKnit releases cached a manifest without preview entries.
  const response = await fetch(folder + 'maps_list.json', { cache: 'no-cache' });
  if (!response.ok) return;
  const {maps} = await response.json();
  const results = await Promise.allSettled(maps.filter(item => item.preview).map(item => loadSample(folder, item)));
  const samples = results.filter(result => result.status === 'fulfilled').map(result => result.value);
  if (!samples.length) return;
  const link = directory.querySelector('.open-app');
  const url = new URL(link.href);
  const label = figure.querySelector('figcaption span');
  const stepButtons = figure.querySelectorAll('button');
  const yarn = directory.querySelector('.yarn');
  const palette = yarn.querySelector('[role=group]');
  const quantity = yarn.querySelector('output');
  let current = 0;
  let locked = null;
  function draw(code = null) {
    const {rows, colors} = samples[current];
    const selected = colors[code];
    const dark = selected && selected[0] + selected[1]*2 + selected[2] > 505;
    const faded = dark ? '#1e354d' : '#e6edf4';
    const cell = 12;
    let count = 0;
    for (const [y, row] of rows.entries()) {
      for (const [x, value] of row.entries()) {
        if (value === code) count++;
        ctx.fillStyle = code !== null && value !== code ? faded : 'rgb(' + colors[value].join(',') + ')';
        ctx.fillRect(x * cell, y * cell, cell, cell);
      }
    }
    ctx.fillStyle = 'rgba(255,255,255,0.19)';
    for (let x=0; x<canvas.width; x+=cell) ctx.fillRect(x, 0, 1, canvas.height);
    for (let y=0; y<canvas.height; y+=cell) ctx.fillRect(0, y, canvas.width, 1);
    quantity.textContent = code !== null
      ? hex(selected) + ' · ' + count + ' 格' + (locked === code ? '，再点一次还原' : '')
      : palette.childElementCount + ' 色，选色查看格数';
    for (const button of palette.children) {
      button.setAttribute('aria-pressed', String(Number(button.value) === locked));
      button.classList.toggle('inspecting', Number(button.value) === code);
    }
  }
  const hex = rgb => '#' + rgb.map(v => v.toString(16).padStart(2, '0')).join('').toUpperCase();
  palette.addEventListener('pointerleave', () => draw(locked));
  // Tab passes through the palette once. Arrow keys inspect individual colors.
  palette.addEventListener('focusin', event => {
    for (const swatch of palette.children) swatch.tabIndex = swatch === event.target ? 0 : -1;
    if (locked === null && event.target.matches(':focus-visible')) draw(Number(event.target.value));
  });
  palette.addEventListener('focusout', event => {
    if (!palette.contains(event.relatedTarget)) draw(locked);
  });
  palette.addEventListener('keydown', event => {
    if (event.key === 'Escape') { locked = null; draw(); }
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      const next = event.key === 'ArrowLeft'
        ? event.target.previousElementSibling || palette.lastElementChild
        : event.target.nextElementSibling || palette.firstElementChild;
      next.focus();
    }
  });
  function show(index) {
    current = (index + samples.length) % samples.length;
    const {rows, colors, title, name} = samples[current];
    canvas.width = rows[0].length * 12;
    canvas.height = rows.length * 12;
    locked = null;
    palette.replaceChildren();
    const codes = new Set(rows.flat());
    for (const code of [...codes].sort((a,b) => a - b)) {
      const button = document.createElement('button');
      button.type = 'button';
      button.value = code;
      button.tabIndex = palette.childElementCount === 0 ? 0 : -1;
      const color = hex(colors[code]);
      button.setAttribute('aria-label', '查看颜色 ' + color);
      button.style.setProperty('--thread', color);
      button.onpointerenter = event => { if (event.pointerType === 'mouse' && locked === null) draw(code); };
      button.onclick = () => { locked = locked === code ? null : code; draw(locked); };
      palette.append(button);
    }
    draw();
    yarn.hidden = false;
    canvas.setAttribute('aria-label', title + '，编织和拼豆图样');
    label.textContent = title + '　' + rows[0].length + ' × ' + rows.length + ' 格';
    url.searchParams.set('pattern', name);
    link.href = url.href;
    link.setAttribute('aria-label', '打开应用，使用' + title + '图样');
  }
  function step(direction) {
    show(current + direction);
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
      canvas.animate?.([{opacity: .65}, {opacity: 1}], {duration: 180, easing: 'ease-out'});
    }
  }
  stepButtons.forEach(button => {
    button.hidden = samples.length === 1;
    button.addEventListener('click', () => step(Number(button.dataset.step)));
  });
  figure.addEventListener('keydown', event => {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault();
    step(event.key === 'ArrowLeft' ? -1 : 1);
  });
  // Leave ordinary vertical scrolling and pinch-to-zoom to the browser.
  let start = null;
  canvas.addEventListener('pointerdown', event => {
    start = event.isPrimary && event.pointerType !== 'mouse' ? event : null;
  });
  canvas.addEventListener('pointercancel', () => { start = null; });
  canvas.addEventListener('pointerup', event => {
    if (start?.pointerId !== event.pointerId || samples.length < 2) return;
    const dx = event.clientX - start.clientX;
    const dy = event.clientY - start.clientY;
    start = null;
    if (Math.abs(dx) > Math.max(42, Math.abs(dy) * 1.5)) step(dx > 0 ? -1 : 1);
  });
  show(0);
  figure.querySelector('img').hidden = true;
  figure.querySelector('figcaption').hidden = canvas.hidden = false;
}

const samples = directory.querySelector('[data-samples]');
if (samples) previewPatterns(samples).catch(() => {
  // Leave the workspace screenshot and the unmodified app URL as a fallback.
});

// Small, independent previews use the same static exports as the project page.
const media = new URL(directory.dataset.media, location.href);
async function example(key, file, create) {
  const panel = directory.querySelector('[data-example="' + key + '"]');
  if (!panel) return;
  try {
    const response = await fetch(new URL(file, media));
    if (!response.ok) return;
    const link = panel.closest('[data-entry]').querySelector('.entry-action');
    const url = new URL(link.href);
    const anchor = url.hash;
    // A fragment keeps the current example (including a search) off the server.
    function continueWith(value) {
      url.hash = value ? anchor + '?sample=' + encodeURIComponent(value) : anchor;
      link.href = url.href;
    }
    create(panel, await response.json(), continueWith);
    panel.hidden = false;
  } catch {
    // Keep the full project link available if a sample can't be loaded.
    panel.hidden = true;
  }
}

function press(buttons, selected) {
  for (const button of buttons) button.setAttribute('aria-pressed', String(button === selected));
}

example('voice', 'voice/sessions.json', (panel, sessions, continueWith) => {
  const choices = panel.querySelectorAll('[data-sound]');
  const audio = panel.querySelector('audio');
  const play = panel.querySelector('.audio-strip button');
  const time = panel.querySelector('time');
  const canvas = panel.querySelector('canvas');
  const ctx = canvas.getContext('2d');
  const prompt = panel.querySelector('.utterance');
  let session;
  let request;
  function paint() {
    const t = audio.currentTime / session.askSeconds;
    const w = canvas.width / session.ask.length;
    ctx.clearRect(0,0,canvas.width,canvas.height);
    session.ask.forEach((value, i) => {
      const height = Math.max(5, value * 1.42);
      ctx.fillStyle = i < t * session.ask.length ? '#ffc671' : '#9bdeff';
      ctx.fillRect(i*w, (canvas.height-height)/2, w*.62, height);
    });
    time.textContent = (audio.currentTime && !audio.ended ? audio.currentTime : session.askSeconds).toFixed(1) + ' s';
  }
  function update() {
    paint();
    if (!audio.paused) request = requestAnimationFrame(update);
  }
  function onPause() {
    cancelAnimationFrame(request);
    play.classList.remove('playing');
    play.setAttribute('aria-label','试听提问');
    paint();
  }
  function select(choice) {
    audio.pause();
    session = sessions.find(item => item.key === choice.dataset.sound);
    prompt.textContent = session.asr + '？';
    audio.src = new URL('voice/ask-' + session.key + '.wav', media).href;
    press(choices, choice);
    continueWith(session.key === 'lung' ? '' : session.key);
    onPause();
  }
  select(panel.querySelector('[data-sound="lung"]'));
  choices.forEach(button => button.onclick = () => select(button));
  audio.onplaying = () => {
    play.classList.add('playing');
    play.setAttribute('aria-label','暂停提问');
    cancelAnimationFrame(request);
    update();
  };
  audio.onpause = onPause;
  play.onclick = async () => {
    if (!audio.paused) { audio.pause(); return; }
    prompt.textContent = session.asr + '？';
    try { await audio.play(); } catch (error) {
      if (error.name !== 'AbortError') prompt.textContent = '音频未载入，点播放重试。';
    }
  };
  window.addEventListener('pagehide', () => audio.pause());
  const group = panel.closest('[data-group]');
  const entry = panel.closest('[data-entry]');
  const stopWhenHidden = new MutationObserver(() => {
    if (group.hidden || entry.hidden) audio.pause();
  });
  for (const node of [group, entry]) stopWhenHidden.observe(node, {attributeFilter:['hidden']});
});

example('plan', 'labs/plans.json', (panel, plans, continueWith) => {
  const buttons = panel.querySelectorAll('[data-target]');
  const routes = panel.querySelector('.routes');
  const output = panel.querySelector('output');
  function select(button) {
    press(buttons, button);
    const targetName = button.dataset.target;
    const plan = plans['ts_total:lung:' + targetName];
    continueWith(targetName === 'all' ? '' : 'lung:' + targetName);
    routes.replaceChildren();
    for (const key of plan.groups[1]) {
      const {crop} = plan.models[key];
      const target = key === 'ts_lung_nodules' ? '肺结节' : button.dataset.target === 'all' ? '肺血管' : '肺动脉';
      const source = crop.from === 'ts_total' ? '五肺叶' : '左右肺';
      const branch = document.createElement('div');
      for (const text of [source, '外扩 ' + crop.margin_mm + ' mm', target]) {
        const node = document.createElement('span');
        node.textContent = text;
        branch.append(node);
      }
      routes.append(branch);
    }
    output.textContent = plan.modelCount + ' 个模型，' + plan.structureCount + ' 项输出';
  }
  buttons.forEach(button => button.onclick = () => select(button));
  select(buttons[2]);
});

example('kb', 'labs/passages.json', (panel, {docs,terms}, continueWith) => {
  const input = panel.querySelector('input');
  const hit = panel.querySelector('.passage-hit');
  const state = panel.querySelector('output');
  function searchPassages() {
    const query = input.value.trim();
    const {tokens, order} = rankPassages(query, terms);
    continueWith(query === input.defaultValue ? '' : query);
    const result = order[0];
    hit.hidden = !result;
    if (!result) {
      state.textContent = '试试「语音助手」或「BM25」';
      return;
    }
    const [id, score] = result;
    const [url, title, paragraph, anchor] = docs[id];
    const head = document.createElement('strong');
    const text = document.createElement('span');
    head.textContent = title;
    highlightPassage(text, paragraph, tokens);
    hit.href = url + '#' + encodeURIComponent(anchor);
    hit.replaceChildren(head,text);
    state.textContent = '命中 ' + order.length + ' 段 · 首条 BM25 得分 ' + score.toFixed(2);
  }
  input.oninput = searchPassages;
  input.onkeydown = event => { if (event.key === 'Enter' && !event.isComposing && !hit.hidden) hit.click(); };
  searchPassages();
});
