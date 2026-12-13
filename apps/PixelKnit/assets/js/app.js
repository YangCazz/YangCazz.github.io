import { Guide, BeadGuide, blankPattern, colorCounts, hex, ink } from './pattern.js';
import { Chart } from './chart.js';
import { Editor } from './editor.js';
import { Library, progressKey, backupKey, readJSON, writeJSON } from './library.js';
import { bindImport, bindExport } from './files.js';
import { raster } from './raster.js';
import { cardName, codeFor, emptyId } from './mard.js';
import { bindMaterials, bindPicker, renderPicker } from './bead-tools.js';
import { Algorithms } from './utils/Algorithms.js';
import { Helpers } from './utils/Helpers.js';

const $ = id => document.getElementById(id);
const text = (id, value) => { $(id).textContent = value; };
const pressed = (button, on) => button.setAttribute('aria-pressed', String(on));
const count = value => value.toLocaleString('zh-CN');
const percent = (done, size) => !done ? '0%' : done === size ? '100%' :
    done / size < .001 ? '<0.1%' : (Math.min(99.9, Math.round(done / size * 1000) / 10)) + '%';
function node(tag, label, className) {
    const el = document.createElement(tag);
    if (label != null) el.textContent = label;
    if (className) el.className = className;
    return el;
}
function chip(id, rgb) {
    const piece = node('span', id, 'chip');
    piece.style.backgroundColor = hex(rgb);
    piece.style.color = ink(rgb);
    return piece;
}
let toastTimer;
function notify(message) {
    text('toast', message);
    $('toast').hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => $('toast').hidden = true, 3200);
}
function notice(message) {
    text('notice', message);
    $('notice').hidden = !message;
}
function ask(title, explanation, ok, danger = false) {
    const dialog = $('confirm-dialog');
    text('confirm-title', title);
    text('confirm-body', explanation);
    text('confirm-ok', ok);
    $('confirm-ok').className = danger ? 'destructive' : 'primary';
    dialog.returnValue = 'cancel';
    dialog.showModal();
    return new Promise(resolve =>
        dialog.addEventListener('close', () => resolve(dialog.returnValue === 'ok'), {once:true}));
}

const library = new Library();
let current = null, pattern = null, editor = null, guides = null;
let craft = 'knit', yarn = null, run = null, ticket = 0, movement = null;
let chart, delayedSave;
const unsaved = new Map();
const viewData = () => editor?.pattern || pattern;
const title = () => editor?.title || current?.displayName;
const active = () => guides[craft];
const inBeads = () => craft === 'beads';
const historyKey = () => progressKey(current.name, craft);
const progressData = () => ({knit: guides.knit.serialize(), beads: guides.beads.serialize()});

function persist() {
    clearTimeout(delayedSave);
    delayedSave = null;
    if (!current || editor) return;
    const key = historyKey();
    const data = active().serialize();
    if (writeJSON(key, data)) {
        unsaved.delete(key);
        text('saved-status', '已自动保存到本机');
    } else {
        unsaved.set(key, data);
        text('saved-status', '仅本次有效，请导出 JSON');
    }
    $('saved-status').classList.toggle('error', unsaved.has(key));
}

function flush() {
    if (delayedSave) persist();
}

function savePosition() {
    clearTimeout(delayedSave);
    delayedSave = setTimeout(persist, 180);
}

function remember() {
    if (!current) return;
    writeJSON('pixelknit_recent', current.name);
    writeJSON('pixelknit_craft', craft);
    const url = new URL(location.href);
    // Only public example IDs go into shareable URLs.
    if (current.type === 'example') url.searchParams.set('pattern', current.name);
    else url.searchParams.delete('pattern');
    if (inBeads()) url.searchParams.set('mode', 'beads');
    else url.searchParams.delete('mode');
    if (location.href !== url.href) history.replaceState(history.state, '', url);
}

function stored(id, mode) {
    const key = progressKey(id, mode);
    return unsaved.get(key) || readJSON(key);
}

function showThumbnail(button, data) {
    const canvas = button.querySelector('canvas');
    raster(canvas, data);
    button.dataset.dimensions = canvas.width + ' × ' + canvas.height;
    button.dataset.size = canvas.width * canvas.height;
}

function updateLibraryStatus() {
    for (const button of document.querySelectorAll('.map-item')) {
        const id = button.dataset.mapName;
        const isCurrent = current && current.name === id && current.type === button.dataset.kind;
        button.classList.toggle('active', Boolean(isCurrent));
        pressed(button, Boolean(isCurrent));
        // A failed preview can be retried from the page or the library.
        if (isCurrent && !button.dataset.size) showThumbnail(button, pattern);
        if (!button.dataset.size) continue;
        if (!isCurrent && button.dataset.craft === craft) continue;
        const data = isCurrent ? active().progress() : stored(id, craft);
        const done = data?.completed ?? (data?.completedSquares?.length ||
            (Array.isArray(data?.completedRanges) ? data.completedRanges.reduce((n, r) => n + (r?.[1] - r?.[0] + 1 || 0), 0) : 0));
        button.dataset.craft = craft;
        button.querySelector('small').textContent = button.dataset.dimensions +
            (done ? ' · ' + percent(done, data?.total ?? Number(button.dataset.size)) : '');
    }
}

function mapButton(item) {
    const button = node('button', null, 'map-item');
    button.dataset.mapName = item.name;
    button.dataset.kind = item.type;
    const canvas = node('canvas');
    canvas.setAttribute('aria-hidden', 'true');
    const name = node('strong', item.displayName);
    button.title = item.displayName;
    const info = node('span');
    info.append(name, node('small', '载入中…'));
    const picture = node('span', null, 'thumbnail');
    picture.append(canvas);
    button.append(picture, info);
    button.onclick = async () => {
        if (!(await abandonDraft())) return;
        $('library-dialog').close();
        await switchMap(item);
    };
    library.load(item).then(data => {
        if (!button.isConnected) return;
        showThumbnail(button, data);
        updateLibraryStatus();
    }).catch(() => {
        info.querySelector('small').textContent = '加载失败，点击重试';
    });
    return button;
}

function refreshLibrary() {
    text('library-count', library.items.length + ' 幅');
    $('maps-list-container').replaceChildren(...library.items.map(mapButton));
    updateLibraryStatus();
}

function manageMaps() {
    const list = $('library-content');
    list.replaceChildren();
    for (const entry of library.items) {
        const row = node('div', null, 'manage-row');
        const copy = node('button', '复制', 'minor');
        copy.setAttribute('aria-label', '复制 ' + entry.displayName);
        copy.onclick = async () => {
            if (!(await abandonDraft())) return;
            try {
                const data = await library.load(entry);
                $('library-dialog').close();
                beginEdit({pattern: data, title: entry.displayName + ' 副本', fresh: true});
            } catch { notify('无法复制图样，请确认文件完整。'); }
        };
        row.append(mapButton(entry), copy);
        if (entry.type === 'user') {
            const remove = node('button', '删除', 'danger');
            remove.setAttribute('aria-label', '删除 ' + entry.displayName);
            remove.onclick = async () => {
                if (editor && current?.name === entry.name) {
                    await ask('图样正在编辑', '请先保存或退出编辑，再删除这幅图样。', '知道了');
                    return;
                }
                if (!await ask('删除「' + entry.displayName + '」？', '会同时删除这幅图样的编织、拼豆进度和备份。', '删除', true)) return;
                const selected = current?.name === entry.name && current?.type === 'user';
                try { library.remove(entry); } catch { notify('未能删除，请检查浏览器存储权限。'); return; }
                for (const mode of ['knit', 'beads']) unsaved.delete(progressKey(entry.name, mode));
                if (selected) {
                    clearTimeout(delayedSave);
                    delayedSave = null;
                    current = null;
                    const next = library.items.find(m => m.preview) || library.items[0];
                    await switchMap(next);
                }
                refreshLibrary();
                manageMaps();
            };
            row.append(remove);
        } else row.append(node('span', '示例'));
        list.append(row);
    }
    updateLibraryStatus();
    if (!$('library-dialog').open) $('library-dialog').showModal();
}

async function switchMap(item) {
    if (!item) return;
    const version = ++ticket;
    if (!current && !editor) {
        $('workspace').setAttribute('aria-busy', 'true');
        text('load-state', '正在打开「' + item.displayName + '」…');
    }
    try {
        const data = await library.load(item);
        if (version !== ticket) return;
        flush();
        editor = null;
        current = item;
        pattern = data;
        guides = {
            knit: new Guide(pattern, stored(item.name, 'knit')),
            beads: new BeadGuide(pattern, stored(item.name, 'beads'))
        };
        run = yarn = null;
        $('work-area').hidden = false;
        $('load-state').hidden = true;
        $('export-btn').disabled = false;
        chart.setPattern(pattern);
        remember();
        renderMode();
        updateLibraryStatus();
        if (window.scrollY > 80) $('workspace').scrollIntoView({block:'start'});
    } catch (error) {
        if (version !== ticket) return;
        const message = error.name === 'AbortError' ? '加载「' + item.displayName + '」超时。' :
            '未能打开「' + item.displayName + '」，请重试或选择其他图样。';
        if (current || editor) notify(message);
        else {
            text('load-state', message);
            const retry = node('button', '重试');
            retry.onclick = () => switchMap(item);
            $('load-state').append(' ', retry);
        }
        console.warn(message, error);
    } finally {
        if (version === ticket) $('workspace').setAttribute('aria-busy', 'false');
    }
}

function renderMode() {
    const edit = Boolean(editor);
    $('workspace').classList.toggle('editing', edit);
    $('workspace').classList.toggle('beading', !edit && inBeads());
    $('edit-controls').hidden = !edit;
    $('tracking').hidden = edit;
    $('browse-controls').hidden = edit || inBeads();
    $('bead-controls').hidden = edit || !inBeads();
    $('threads').hidden = edit;
    $('blank-field').hidden = edit || !inBeads() ||
        guides.beads.fullCounts.size - Number(guides.beads.fullCounts.has(guides.beads.empty)) <= 1;
    document.querySelector('.craft-switch').hidden = edit;
    $('exit-edit-mode-btn').hidden = !edit;
    pressed($('knit-mode'), !edit && !inBeads());
    pressed($('bead-mode'), !edit && inBeads());
    $('work-area').hidden = false;
    $('load-state').hidden = true;
    $('export-btn').disabled = false;
    text('section-title-text', title());
    $('section-title-text').title = title();
    if (edit) renderEdit();
    else {
        text('saved-status', unsaved.has(historyKey()) ? '仅本次有效，请导出 JSON' :
            stored(current.name, craft) ? '已恢复本机进度' : '进度自动保存到本机');
        $('saved-status').classList.toggle('error', unsaved.has(historyKey()));
        renderYarns();
        renderProgress();
    }
    chart.setPan(false);
}

function refreshChart() {
    const beads = !editor && inBeads() ? active() : null;
    const data = beads?.face || viewData();
    if (data !== chart.pattern) chart.setPattern(data);
    const path = !editor && !inBeads() ? active().line() : [];
    const selected = !editor && run !== null ? active().segments(path)[run]?.cells : null;
    const desc = title() + '，' + data.grid_data[0].length + ' 列 ' + data.grid_data.length + ' 行';
    $('main-grid-canvas').setAttribute('aria-label', desc);
    chart.update({
        done: editor ? null : beads ? beads.visibleDone() : active().done, path, active: selected,
        useCodes: !!(editor || beads) && !!data.bead_palette,
        draw: Boolean(editor || beads || active().mode === 'manual'),
        filter: editor ? null : beads ? (beads.isolate ? beads.color : null) : yarn,
        mirror: beads?.mirror, board: beads?.area.panel ? 0 : beads?.board, bead: Boolean(beads), area: beads?.area, blank: beads?.blank
    });
}

function dimensions(counts) {
    const data = viewData();
    const rows = data.grid_data;
    const empty = editor || inBeads() ? emptyId(data) : null;
    const n = counts.size - Number(counts.has(empty)) - Number(!editor && inBeads() && counts.has(active().blank));
    text('dimensions', rows[0].length + ' × ' + rows.length + ' 格 · ' + n + ' 色');
}

function renderYarns() {
    const beads = inBeads();
    const counts = beads ? active().counts : guides.beads.fullCounts;
    dimensions(guides.beads.fullCounts);
    $('threads').querySelector('h3').textContent = beads ? (active().area.panel ? '本板配色' : '拼豆配色') : '用线配色';
    const selected = beads ? active().color : yarn;
    const host = $('all-yarns');
    const code = id => beads ? codeFor(pattern, id) : id;
    const detail = id => id == null ? '点选色号查看用量' :
        code(id) + ' 号 · ' + hex(pattern.color_map[id]) + ' · ' + count(counts.get(id)) + (beads ? ' 颗' : ' 格');
    text('yarn-detail', detail(selected));
    const scrollLeft = host.scrollLeft;
    const focus = host.contains(document.activeElement) ? document.activeElement.value : null;
    host.replaceChildren();
    for (const id of [...counts.keys()].sort((a,b) => a-b)) {
        const choice = node('button');
        choice.value = id;
        choice.setAttribute('aria-label', detail(id));
        choice.title = detail(id);
        choice.append(chip(code(id), pattern.color_map[id]));
        pressed(choice, selected === id);
        choice.onpointerenter = () => text('yarn-detail', detail(id));
        choice.onpointerleave = () => text('yarn-detail', detail(selected));
        choice.onclick = () => {
            if (beads) selectBead(id);
            else {
                yarn = id === yarn ? null : id;
                renderYarns();
                refreshChart();
            }
        };
        host.append(choice);
        if (focus === String(id)) choice.focus({preventScroll: true});
    }
    host.scrollLeft = scrollLeft;
}

function renderProgress() {
    const guide = active();
    const {completed: done, total} = guide.progress();
    const display = percent(done, total);
    text('stitch-count', count(done) + ' / ' + count(total) + (inBeads() ? ' 颗' : ' 格'));
    text('progress-text', display);
    $('progress-bar-fill').max = total || 1;
    $('progress-bar-fill').value = done;
    $('progress-bar-fill').setAttribute('aria-label', inBeads() ? '拼豆进度' : '编织进度');
    document.querySelector('.progress-section h3').textContent = inBeads() ? '拼豆进度' : '编织进度';
    $('undo-progress').disabled = !guide.undo.length;
    $('mark-completed-btn').disabled = false;
    if (inBeads()) renderBeads();
    else renderLine();
    refreshChart();
}

function renderLine() {
    const guide = active();
    const manual = guide.mode === 'manual';
    const path = guide.line();
    const runs = guide.segments(path);
    const ready = path.filter(cell => guide.done.has(guide.key(cell))).length;
    $('mode').value = guide.mode;
    $('manual-help').hidden = !manual;
    $('row-controls').hidden = manual;
    $('prev-diagonal-btn').disabled = !guide.step;
    $('next-diagonal-btn').disabled = guide.step >= guide.total - 1;
    for (const id of ['row-number', 'row-progress']) {
        $(id).max = guide.total;
        $(id).value = guide.step + 1;
    }
    $('row-progress').style.setProperty('--position', 100 * guide.step / (guide.total - 1) + '%');
    text('row-total', ' / ' + guide.total);
    text('sequence-label', manual ? '选区顺序' : '本排顺序');
    text('path-total-squares', path.length ? path.length + ' 格 · ' + new Set(runs.map(r => r.id)).size + ' 色' : '');
    const sequence = $('path-color-sequence');
    const scroll = sequence.scrollTop;
    const scrollX = sequence.scrollLeft;
    const focus = sequence.contains(document.activeElement);
    sequence.replaceChildren();
    for (const [i, part] of runs.entries()) {
        const {id, cells} = part;
        const finished = cells.every(cell => guide.done.has(guide.key(cell)));
        const button = node('button', null, 'segment');
        const label = id + ' 号线，' + cells.length + ' 格' + (finished ? '，已完成' : '');
        button.setAttribute('aria-label', '第 ' + (i + 1) + ' 段，' + label);
        button.title = label;
        button.classList.toggle('finished', finished);
        pressed(button, i === run);
        button.append(chip(id, pattern.color_map[id]), node('span', cells.length + ' 格'));
        button.onclick = () => {
            run = run === i ? null : i;
            if (yarn !== null) { yarn = null; renderYarns(); }
            renderProgress();
            if (run !== null) chart.reveal(cells[0]);
        };
        sequence.append(button);
        if (focus && run === i) button.focus({preventScroll:true});
    }
    sequence.scrollTop = run !== null ? scroll : 0;
    sequence.scrollLeft = run !== null ? scrollX : 0;
    $('next-preview').hidden = manual || guide.step + 1 >= guide.total;
    if (!$('next-preview').hidden) {
        const next = guide.line(guide.step + 1);
        const parts = guide.segments(next);
        const label = next.length + ' 格 · ' + new Set(parts.map(part => part.id)).size + ' 色';
        text('next-count', label);
        $('next-preview').setAttribute('aria-label', '查看下一排，第 ' + (guide.step + 2) + ' 排，' + label);
        const strip = $('next-strip');
        strip.replaceChildren(...parts.map(part => {
            const bar = node('i');
            bar.style.backgroundColor = hex(pattern.color_map[part.id]);
            bar.style.flex = part.cells.length;
            bar.title = part.id + ' 号线 ' + part.cells.length + ' 格';
            return bar;
        }));
    }
    const selected = runs[run];
    let hint;
    if (!path.length) hint = '还未选格';
    else if (selected) hint = '第 ' + (run + 1) + ' / ' + runs.length + ' 段 · ' + selected.id + ' 号线 · 再点回到' + (manual ? '选区' : '整排');
    else if (ready === path.length) hint = guide.done.size === guide.size ? '整幅图样已完成' : '这一排已完成';
    else if (ready) hint = '本排已织 ' + ready + ' 格，还剩 ' + (path.length - ready) + ' 格';
    else if (runs.length === 1) hint = '使用 ' + runs[0].id + ' 号线，连续织 ' + path.length + ' 格';
    else hint = '共 ' + runs.length + ' 段，从左往右读。点选可逐段完成';
    text('stitch-detail', hint);
    const target = selected?.cells || path;
    const completed = target.length && target.every(cell => guide.done.has(guide.key(cell)));
    const unit = selected ? '此段' : manual ? '选区' : '本排';
    $('mark-completed-btn').querySelector('span').textContent = completed ? '取消' + unit + '完成标记' : '完成' + unit;
    $('mark-completed-btn').disabled = !target.length;
    const direction = guide.mode === 'diagonal' ? '从右下角起排，每排由左下向右上织' :
        '从底部向上，本排从' + (guide.step % 2 ? '左往右' : '右往左') + '织';
    text('canvas-hint', manual ? '点按选单格，拖动选择直线。' : direction + '。点图跳排，翻排不打卡。');
}

function selectBead(id) {
    active().color = id;
    renderYarns();
    renderProgress();
    savePosition();
}

function renderBeads() {
    const guide = active();
    const colors = $('bead-colors');
    const code = id => codeFor(pattern, id);
    const card = pattern.bead_palette;
    $('bead-materials').querySelector('span').textContent = card ? cardName(card) + ' · 用量' : '色卡与用量';
    const selected = guide.color;
    const board = guide.board;
    $('board').value = board;
    $('isolate').checked = guide.isolate;
    $('mirror').checked = guide.mirror;
    const {across, down, panel} = guide.area;
    const picker = $('board-panel');
    $('board-count').hidden = !board || across * down < 2;
    if (picker.dataset.layout !== across + 'x' + down) {
        picker.dataset.layout = across + 'x' + down;
        picker.replaceChildren(new Option('整图 · ' + across + '×' + down + ' 板', '0'));
        for (let i = 0; i < across * down; i++) {
            picker.append(new Option('第 ' + (Math.floor(i / across) + 1) + ' 行 ' + (i % across + 1) + ' 列', i + 1));
        }
    }
    picker.value = panel;
    const blank = $('bead-blank');
    if (blank.dataset.pattern !== current.name) {
        blank.replaceChildren(new Option('无', ''));
        for (const id of [...guide.fullCounts.keys()].sort((a, b) => a - b)) {
            if (id !== guide.empty) blank.append(new Option(code(id) + ' 号 · ' + hex(pattern.color_map[id]), id));
        }
        blank.dataset.pattern = current.name;
    }
    blank.value = guide.blank ?? '';
    const signature = [current.name, board, panel, guide.mirror, guide.blank].join(':');
    if (colors.dataset.pattern !== signature || colors.children.length !== guide.order.length) {
        colors.replaceChildren();
        colors.dataset.pattern = signature;
        for (const id of guide.order) {
            const rgb = pattern.color_map[id];
            const button = node('button');
            button.append(chip(code(id), rgb), node('span', hex(rgb)), node('strong'));
            button.title = code(id) + ' 号 · RGB(' + rgb.join(', ') + ')';
            button.onclick = () => selectBead(id);
            colors.append(button);
        }
    }
    for (const [i, id] of guide.order.entries()) {
        const button = colors.children[i];
        const remaining = guide.pending.get(id);
        const amount = count(remaining) + ' / ' + count(guide.counts.get(id));
        button.lastElementChild.textContent = amount;
        button.lastElementChild.classList.toggle('long-count', amount.length > 13);
        button.setAttribute('aria-label', code(id) + ' 号，剩余 ' + remaining + ' 颗，共 ' + guide.counts.get(id) + ' 颗');
        button.classList.toggle('finished', !remaining);
        pressed(button, id === selected);
        if (id === selected) {
            const y = button.offsetTop;
            if (y < colors.scrollTop) colors.scrollTop = y;
            else if (y + button.offsetHeight > colors.scrollTop + colors.clientHeight) {
                colors.scrollTop = y + button.offsetHeight - colors.clientHeight;
            }
        }
    }
    const pending = guide.pending.get(selected);
    const boardDone = panel && ![...guide.pending.values()].some(n => n > 0);
    const {completed, total} = guide.progress();
    text('bead-detail', !total ? '图样全部留空。编辑图样后即可开始拼豆。' : completed === total ? '整幅图样已完成' :
        boardDone ? '本板已完成，可以切换到其他板' :
        code(selected) + ' 号豆' + (pending ? '还需 ' + count(pending) + ' 颗，点按或划过同色格子' : '已摆完，选择下一个色号'));
    $('mark-completed-btn').querySelector('span').textContent = pending ?
        '完成' + (panel ? '本板 ' : ' ') + code(selected) + ' 号豆' : '取消此色完成标记';
    if (selected == null) {
        $('mark-completed-btn').disabled = true;
        $('mark-completed-btn').querySelector('span').textContent = '无需摆放';
        text('yarn-detail', '本板无需用豆');
    }
    text('canvas-hint', (guide.mirror ? '已左右镜像。' : '') +
        (guide.blank != null ? code(guide.blank) + ' 号留空，不计入用量。' :
            card ? '按色号备豆，请对照实物。' : '点“色卡与用量”可匹配 MARD。') +
        (panel ? '用量仅含本板。' : board && across * down > 1 ? '可从“整图”逐板查看。' : ''));
}

function showRow(index) {
    const guide = active();
    guide.step = Math.max(0, Math.min(guide.total - 1, Math.round(index)));
    run = null;
    renderProgress();
    chart.reveal(guide.line()[0]);
    savePosition();
}

function changed(nextRun = null) {
    run = nextRun;
    persist();
    if (inBeads()) renderYarns();
    renderProgress();
    updateLibraryStatus();
    if (!inBeads()) {
        const segment = $('path-color-sequence').children[run];
        if (segment) {
            const host = segment.parentElement;
            const box = segment.getBoundingClientRect(), frame = host.getBoundingClientRect();
            if (box.left < frame.left || box.right > frame.right) host.scrollLeft += box.left - frame.left - 3;
            if (box.top < frame.top || box.bottom > frame.bottom) host.scrollTop += box.top - frame.top - 3;
        }
        chart.reveal(active().segments()[run]?.cells[0] || active().line()[0]);
    }
}

function bindProgress() {
    $('knit-mode').onclick = () => changeCraft('knit');
    $('bead-mode').onclick = () => changeCraft('beads');
    $('mode').onchange = e => {
        active().switchMode(e.target.value);
        run = yarn = null;
        renderMode();
        persist();
    };
    $('row-progress').oninput = event => showRow(event.target.valueAsNumber - 1);
    $('row-number').onchange = event => showRow(Number.isFinite(event.target.valueAsNumber) ?
        event.target.valueAsNumber - 1 : active().step);
    $('row-number').onkeydown = event => { if (event.key === 'Enter') event.target.blur(); };
    $('prev-diagonal-btn').onclick = () => showRow(active().step - 1);
    $('next-preview').onclick = $('next-diagonal-btn').onclick = () => showRow(active().step + 1);
    $('mark-completed-btn').onclick = () => {
        const guide = active();
        let nextRun = null;
        if (inBeads()) guide.markColor();
        else if (run === null) guide.mark(guide.line());
        else {
            const segments = guide.segments();
            const part = segments[run];
            const open = segment => segment.cells.some(cell => !guide.done.has(guide.key(cell)));
            const completing = open(part);
            guide.mark(part.cells);
            if (completing) {
                const next = segments.findIndex((segment, i) => i > run && open(segment));
                const index = next >= 0 ? next : segments.findIndex(open);
                if (index >= 0) nextRun = index;
            }
        }
        changed(nextRun);
    };
    $('undo-progress').onclick = () => { active().undoMark(); changed(); };
    for (const key of ['board', 'board-panel', 'mirror']) $(key).onchange = () => {
        const board = Number($('board').value);
        const panel = key === 'board' ? 0 : Number($('board-panel').value);
        active().configure(board, panel, $('mirror').checked);
        chart.fit();
        renderYarns();
        renderProgress();
        persist();
    };
    $('bead-blank').onchange = event => {
        const value = event.target.value;
        active().omit(value ? Number(value) : null);
        changed();
    };
    $('isolate').onchange = event => {
        active().isolate = event.target.checked;
        renderProgress();
        persist();
    };
    const dialog = $('progress-dialog');
    const key = () => backupKey(current.name, craft);
    $('manage-progress').onclick = () => {
        const saved = readJSON(key());
        $('load-progress-btn').disabled = !saved;
        $('reset-progress-btn').disabled = !active().done.size;
        $('resume-btn').hidden = inBeads() || active().mode === 'manual' || active().done.size === active().size;
        text('snapshot-note', saved ? '上次备份 ' + new Date(saved.time).toLocaleString('zh-CN') : '每幅图的编织与拼豆备份分开保存');
        dialog.showModal();
    };
    $('save-progress-btn').onclick = async () => {
        if (readJSON(key()) && !await ask('替换已有备份？', '之前的这份备份将由当前进度替换。', '替换')) return;
        const ok = writeJSON(key(), {time: Date.now(), data: active().serialize()});
        dialog.close();
        notify(ok ? '已在本机备份当前进度' : '本机空间不足，请导出带进度的 JSON。');
    };
    $('load-progress-btn').onclick = async () => {
        const saved = readJSON(key())?.data;
        if (!saved || !await ask('恢复备份？', '当前进度将替换为这幅图样的上次备份。', '恢复')) return;
        guides[craft] = inBeads() ? new BeadGuide(pattern, saved) : new Guide(pattern, saved);
        dialog.close();
        changed();
        notify('已恢复备份');
    };
    $('reset-progress-btn').onclick = async () => {
        if (!await ask('要重新开始吗？', '只重置当前图样的' + (inBeads() ? '拼豆' : '编织') + '进度，保留图样和手动备份。', '重置进度', true)) return;
        active().reset();
        dialog.close();
        changed();
        notify('已重置，可撤销');
    };
    $('resume-btn').onclick = () => { dialog.close(); active().nextOpen(0); showRow(active().step); };
}

function changeCraft(next) {
    if (editor || next === craft) return;
    flush();
    craft = next;
    run = yarn = null;
    chart.fit();
    remember();
    renderMode();
    updateLibraryStatus();
}

async function abandonDraft() {
    return !editor?.dirty || await ask('放弃当前编辑？', '尚未保存的改动将丢失。若要保留，请先取消并保存图样。', '放弃编辑', true);
}

function beginEdit(data) {
    flush();
    ticket++;
    $('workspace').setAttribute('aria-busy', 'false');
    editor = new Editor(data);
    run = yarn = null;
    chart.setPattern(editor.pattern);
    renderMode();
}

function exitEditor() {
    editor = null;
    if (!current) {
        $('work-area').hidden = true;
        $('load-state').hidden = false;
        $('export-btn').disabled = true;
        return;
    }
    chart.setPattern(pattern);
    renderMode();
}

function renderEdit() {
    const {pattern: draft, color, tool, original} = editor;
    const counts = colorCounts(draft);
    dimensions(counts);
    for (const button of document.querySelectorAll('[data-tool]')) pressed(button, button.dataset.tool === tool);
    $('undo-btn').disabled = !editor.history.canUndo();
    $('redo-btn').disabled = !editor.history.canRedo();
    const palette = $('color-palette');
    const y = palette.scrollTop;
    const focused = palette.contains(document.activeElement);
    palette.replaceChildren();
    for (const [key, rgb] of Object.entries(draft.color_map)) {
        const id = Number(key);
        const choice = node('button');
        const label = codeFor(draft, id);
        choice.append(chip(label, rgb));
        choice.title = (id === emptyId(draft) ? '留空' : label + ' 号 · ' + hex(rgb)) + ' · ' + (counts.get(id) || 0) + ' 格';
        choice.setAttribute('aria-label', choice.title);
        pressed(choice, id === color);
        choice.onclick = () => {
            editor.color = id;
            if (editor.tool === 'pick') editor.tool = 'pen';
            chart.setPan(false);
            renderEdit();
        };
        palette.append(choice);
        if (focused && color === id) choice.focus({preventScroll:true});
    }
    palette.scrollTop = y;
    const rgb = draft.color_map[color];
    $('custom-color-input').value = hex(rgb);
    renderPicker(draft, color);
    const shade = color === emptyId(draft) ? '留空' : codeFor(draft, color) + ' 号 · ' + hex(rgb);
    text('current-color-text', shade + ' · ' + count(counts.get(color) || 0) + ' 格');
    $('current-color-text').title = 'RGB(' + rgb.join(', ') + ')';
    text('canvas-hint', {pen: '按住拖动连续绘制，切换移动工具可拖动画布。',
        pick: '点选图样中的颜色，取色后自动回到画笔。',
        fill: '点击一个格子，填满与它上下左右相连的同色区域。'}[tool]);
    text('draft-info', draft.bead_palette ? cardName(draft.bead_palette) + ' · 点色号查色，保存后按板拼豆。' :
        original?.type === 'example' ? '编辑的是副本，示例图样保持原样。' :
        editor.progress ? '导入的进度随原尺寸保存。改尺寸后从头开始。' :
        editor.dirty ? '改动尚未保存。' : '可用 Ctrl / ⌘ + Z 撤销。');
    refreshChart();
}

function changedDrawing(fit = false) {
    chart.setPattern(editor.pattern, fit);
    renderEdit();
}

function openSize(resize) {
    const form = $('size-form');
    form.dataset.mode = resize ? 'resize' : 'new';
    text('size-title', resize ? '调整图样尺寸' : '新建图样');
    text('apply-size-btn', resize ? '应用尺寸' : '开始绘制');
    text('size-help', resize ? '从左上角保留原图样。缩小会裁去右侧或底部，可撤销。' : '每个方向支持 10 至 500 格。');
    $('new-name-field').hidden = $('new-name').disabled = resize;
    $('new-name').value = '新图样 ' + (library.users.length + 1);
    $('edit-width-input').value = resize ? editor.pattern.grid_data[0].length : 32;
    $('edit-height-input').value = resize ? editor.pattern.grid_data.length : 32;
    $('size-dialog').showModal();
}

function saveOptions() {
    const canUpdate = editor.original?.type === 'user';
    const protect = canUpdate && (['knit','beads'].some(mode => guides[mode].done.size ||
        readJSON(backupKey(current.name, mode))));
    $('as-copy-field').hidden = !canUpdate;
    $('as-copy').disabled = !!protect;
    $('as-copy').checked = !canUpdate || !!protect;
    $('save-name').value = (editor.title + (editor.original && $('as-copy').checked ? ' 副本' : '')).slice(0,64);
    $('save-error').hidden = true;
    text('save-help', protect ? '原图已有进度或备份，将保存为新图样，原图与进度会保留。' :
        '保存到当前浏览器。需要换设备时，可再导出 JSON 文件。');
    $('save-dialog').showModal();
    $('save-name').select();
}

function bindEditing() {
    $('edit-map-btn').onclick = () => beginEdit({pattern, title: title(), original: current});
    $('new-map-btn').onclick = () => openSize(false);
    $('picker-new').onclick = () => { $('library-dialog').close(); openSize(false); };
    $('exit-edit-mode-btn').onclick = async () => { if (await abandonDraft()) exitEditor(); };
    for (const button of document.querySelectorAll('[data-tool]')) {
        button.onclick = () => {
            editor.tool = button.dataset.tool;
            chart.setPan(false);
            renderEdit();
        };
    }
    for (const action of ['undo', 'redo']) {
        $(action + '-btn').onclick = () => {
            const rows = editor.pattern.grid_data;
            editor[action]();
            const after = editor.pattern.grid_data;
            changedDrawing(after.length !== rows.length || after[0].length !== rows[0].length);
        };
    }
    const selectedRGB = () => Object.values(Helpers.hexToRgb($('custom-color-input').value));
    $('add-color-btn').onclick = () => {
        editor.add(selectedRGB());
        changedDrawing();
        $('color-palette').querySelector('[aria-pressed=true]')?.scrollIntoView({block:'nearest'});
    };
    $('replace-color').onclick = () => {
        editor.replace(selectedRGB());
        changedDrawing();
    };
    $('clear-map-btn').onclick = async () => {
        const fill = emptyId(editor.pattern) === null ? '填为白色' : '留空';
        if (!await ask('清空画布？', '所有格子将' + fill + '，尺寸和调色板保留。保存前可撤销。', '清空', true)) return;
        editor.resize(editor.pattern.grid_data[0].length, editor.pattern.grid_data.length, true);
        changedDrawing();
    };
    $('resize-map').onclick = () => openSize(true);
    $('size-form').onsubmit = async event => {
        event.preventDefault();
        const resize = event.currentTarget.dataset.mode === 'resize';
        const w = $('edit-width-input').valueAsNumber, h = $('edit-height-input').valueAsNumber;
        if (!resize && !await abandonDraft()) return;
        $('size-dialog').close();
        if (resize) {
            editor.resize(w, h);
            changedDrawing(true);
        } else beginEdit({pattern: blankPattern(w, h), title: $('new-name').value.trim() || '新图样', fresh: true});
    };
    $('save-map-btn').onclick = saveOptions;
    $('save-form').onsubmit = async event => {
        event.preventDefault();
        const name = $('save-name').value.trim();
        if (!name) {
            text('save-error', '请填写图样名称。');
            $('save-error').hidden = false;
            return;
        }
        const source = $('as-copy').checked ? null : editor.original;
        const incoming = editor.progress;
        const data = editor.pattern;
        let progress;
        if (incoming && incoming.knit?.width === data.grid_data[0].length && incoming.knit.height === data.grid_data.length) {
            progress = {knit: new Guide(data, incoming.knit).serialize(), beads: new BeadGuide(data, incoming.beads).serialize()};
        }
        try {
            const saved = library.save(name, data, source, progress);
            $('save-dialog').close();
            $('bead-colors').removeAttribute('data-pattern');
            $('bead-blank').removeAttribute('data-pattern');
            if (progress && ['knit','beads'].includes(incoming.craft)) craft = incoming.craft;
            else if (data.bead_palette) craft = 'beads';
            refreshLibrary();
            await switchMap(saved);
            notify('已保存「' + name + '」');
        } catch (error) {
            text('save-error', error.name === 'QuotaExceededError' || error.name === 'SecurityError'
                ? '浏览器无法写入。请取消后导出 JSON，保留编辑成果。'
                : '保存失败，请先导出 JSON，并检查浏览器中的图样库。');
            $('save-error').hidden = false;
        }
    };
    window.addEventListener('beforeunload', event => {
        if (editor?.dirty || unsaved.size) { event.preventDefault(); event.returnValue = true; }
    });
}

function addBeads(point) {
    const guide = active();
    for (const cell of Algorithms.calculatePath(movement.last, point)) {
        const key = guide.globalKey(cell);
        if (guide.idAt(key) !== guide.color || movement.keys.has(key)) continue;
        const done = guide.done.has(key);
        if (movement.complete === undefined) movement.complete = !done;
        if (done === movement.complete) continue;
        movement.keys.add(key);
        if (movement.complete) guide.done.add(key);
        else guide.done.delete(key);
    }
    movement.last = point;
    refreshChart();
}

function trace(point) {
    if (editor) {
        editor.move(point);
        if (editor.changed) chart.setPattern(editor.pattern, false);
    } else if (inBeads()) addBeads(point);
    else if (active().mode === 'manual') {
        active().select(movement.start, point);
        refreshChart();
    } else {
        active().step = active().lineAt(point);
        refreshChart();
    }
}

const gestures = {
    start(point) {
        movement = {start: point, last: point, keys: new Set()};
        if (editor) {
            editor.start(point);
            if (editor.changed) chart.setPattern(editor.pattern, false);
            return;
        }
        movement.previous = {step: active().step, manual: active().manual, run};
        run = null;
        trace(point);
    },
    move(point) {
        if (movement) trace(point);
    },
    finish(accepted) {
        if (!movement) return;
        const stroke = movement;
        movement = null;
        if (editor) {
            editor.finish(accepted);
            changedDrawing();
        } else if (inBeads()) {
            const guide = active();
            // Undo the live stroke first so the whole drag becomes one history entry.
            for (const key of stroke.keys) {
                if (stroke.complete) guide.done.delete(key);
                else guide.done.add(key);
            }
            if (accepted && stroke.keys.size) {
                guide.change([...stroke.keys], stroke.complete);
                changed();
            } else {
                if (accepted) notify(guide.color == null ? '这块板全部留空。' :
                    '当前选中 ' + codeFor(pattern, guide.color) + ' 号，请点同色格子。');
                refreshChart();
            }
        } else {
            if (accepted) savePosition();
            else {
                active().step = stroke.previous.step;
                active().manual = stroke.previous.manual;
                run = stroke.previous.run;
            }
            renderProgress();
        }
    }
};

function toggleFocus() {
    const focused = document.body.classList.toggle('focused');
    pressed($('focus-mode'), focused);
    $('focus-mode').title = focused ? '退出专注模式' : '专注模式';
    window.scrollTo(0, 0);
}

function bindKeys() {
    document.addEventListener('keydown', event => {
        if (event.isComposing || document.querySelector('dialog[open]')) return;
        if (event.key === 'Escape' && document.body.classList.contains('focused')) toggleFocus();
        if (event.target.matches('input, select, textarea') || movement) return;
        if (editor && (event.ctrlKey || event.metaKey)) {
            const key = event.key.toLowerCase();
            if (key === 'z' || key === 'y' || key === 's') {
                event.preventDefault();
                if (key === 's') saveOptions();
                else $(key === 'z' && !event.shiftKey ? 'undo-btn' : 'redo-btn').click();
            }
        }
    });
}

export async function start() {
    const query = new URL(location.href).searchParams.get('mode');
    craft = (query || readJSON('pixelknit_craft')) === 'beads' ? 'beads' : 'knit';
    $('export-btn').disabled = true;
    chart = new Chart(gestures);
    for (const button of document.querySelectorAll('[data-close]')) {
        button.onclick = () => button.closest('dialog').close();
    }
    $('manage-library').onclick = $('choose-map').onclick = manageMaps;
    $('library-dialog').addEventListener('close', () => $('library-content').replaceChildren());
    $('focus-mode').onclick = toggleFocus;
    $('help-btn').onclick = () => $('help-dialog').showModal();
    const openImport = bindImport(async data => {
        if (await abandonDraft()) beginEdit({...data, fresh: true});
    }, () => inBeads() ? viewData()?.bead_palette || 'mard-221' : '');
    $('import-image-btn').onclick = openImport;
    $('picker-import').onclick = () => { $('library-dialog').close(); openImport(); };
    const output = () => {
        if (!viewData()) return null;
        const guide = !editor && inBeads() ? guides.beads : null;
        return {title: title(), pattern: viewData(), editing: !!editor, bead: !!guide || !!editor?.pattern.bead_palette,
            board: guide?.board || 0, area: guide?.area, mirror: !!guide?.mirror,
            blank: guide?.blank ?? (editor?.progress?.beads?.blank ?? null)};
    };
    bindExport(() => {
        const data = output();
        return data && {...data, progress: editor ? editor.progress : {...progressData(), craft}};
    }, notify);
    bindMaterials(output, beginEdit);
    bindPicker(() => editor.pattern);
    bindProgress();
    bindEditing();
    bindKeys();
    window.addEventListener('pagehide', flush);
    document.addEventListener('visibilitychange', () => { if (document.hidden) flush(); });
    const first = await library.start();
    if (library.unavailable) notice('本机图样库不可用，请用导出功能备份图样。');
    else if (library.listError) notice('示例目录加载失败，可刷新重试或导入本机图样。');
    refreshLibrary();
    if (!editor) await switchMap(first);
}
