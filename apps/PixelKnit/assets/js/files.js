import { boardArea, colorCounts, hex, ink, readPattern } from './pattern.js';
import { raster, samplePhoto, fromPixels } from './raster.js';
import { cards, cardName, codeFor, emptyId } from './mard.js';
import { materials, materialCsv, renderMaterials } from './materials.js';

const el = id => document.getElementById(id);
const ratioBound = n => Math.min(500, Math.max(10, Math.round(n)));

export function bindImport(openDraft, defaultCard) {
    const dialog = el('import-dialog');
    const picker = el('image-input');
    const settings = el('import-settings');
    const confirm = el('confirm-import');
    const thumb = el('import-preview');
    const width = el('photo-width'), height = el('photo-height'), colors = el('photo-colors');
    const lock = el('keep-ratio');
    const card = el('photo-card'), transparent = el('skip-transparent');
    const bill = el('import-materials');
    let source, draft, list, token = 0, timer, worker;
    function stopJob() {
        clearTimeout(timer);
        worker?.terminate();
        worker = null;
        el('import-status').hidden = true;
    }
    function syncCard() {
        colors.max = cards.get(card.value)?.length ?? 48;
        if (colors.valueAsNumber > Number(colors.max)) colors.value = colors.max;
        el('transparent-field').hidden = !card.value;
        el('import-tip').textContent = card.value ?
            '图片仅在本机处理。选择手头的色卡，可按需减少用色。' : '图片仅在当前浏览器处理，导入后可继续编辑。';
    }
    const error = message => {
        el('import-error').textContent = message;
        el('import-error').hidden = !message;
    };
    function clear() {
        token++;
        stopJob();
        source?.close?.();
        source = draft = list = null;
        confirm.disabled = settings.hidden = thumb.hidden = bill.hidden = true;
        el('photo-card-field').hidden = false;
        dialog.classList.remove('has-image', 'with-bill');
        settings.querySelectorAll('input').forEach(field => field.disabled = true);
        picker.value = '';
        error('');
    }
    dialog.addEventListener('close', () => { if (!dialog.open) clear(); });
    function finish(pattern) {
        draft.pattern = pattern;
        const key = pattern.bead_palette;
        bill.hidden = !key;
        dialog.classList.toggle('with-bill', !!key);
        if (key) {
            const blank = draft.progress?.beads?.blank;
            list = materials(pattern, blank);
            renderMaterials(bill, list);
            el('import-csv').disabled = !list.total;
        }
        raster(thumb.querySelector('canvas'), pattern);
        const rows = pattern.grid_data;
        thumb.querySelector('figcaption').textContent = rows[0].length + ' × ' + rows.length + ' 格 · ' +
            (key ? cardName(key) : colorCounts(pattern).size + ' 色') + (draft.progress ? ' · 含进度' : '');
        thumb.hidden = confirm.disabled = false;
        error('');
    }
    function failed(message) {
        error(message);
        thumb.hidden = bill.hidden = confirm.disabled = true;
        dialog.classList.remove('with-bill');
    }
    function refresh() {
        clearTimeout(timer);
        if (!source) return finish(draft.pattern);
        try {
            const w = width.valueAsNumber, h = height.valueAsNumber;
            const args = [samplePhoto(source, w, h), w, h, colors.valueAsNumber, card.value, transparent.checked];
            function local() {
                try { finish(fromPixels(...args)); }
                catch (e) { failed(e.message); }
            }
            if (w * h < 40000 || !window.Worker) return local();
            // Copy at most 1 MB of RGBA. Keep the buffer available in case a
            // browser policy blocks workers or the helper fails to load.
            const url = new URL('./photo-worker.js' + new URL(import.meta.url).search, import.meta.url);
            try { worker = new Worker(url); } catch { return local(); }
            const job = worker;
            el('import-status').hidden = false;
            const complete = data => {
                if (worker !== job) return;
                stopJob();
                if (data.fallback) local();
                else if (data.error) failed(data.error);
                else finish(data.pattern);
            };
            job.onmessage = event => complete(event.data);
            job.onerror = event => { event.preventDefault(); complete({fallback: true}); };
            timer = setTimeout(() => complete({fallback: true}), 8000);
            job.postMessage(args);
        } catch (e) {
            stopJob();
            failed(e.message);
        }
    }
    async function load(file) {
        if (!file) return;
        clear();
        const current = token;
        const title = file.name.replace(/\.[^.]+$/, '').trim().slice(0, 64) || '导入图样';
        el('file-name').textContent = '正在读取…';
        try {
            if (file.name.toLowerCase().endsWith('.json')) {
                const json = JSON.parse(await file.text());
                if (current !== token) return;
                draft = {title, pattern: readPattern(json), progress: json.pixelknit?.progress};
                el('photo-card-field').hidden = true;
                el('import-tip').textContent = '保留文件中的配色和色号。保存时创建一份新图样。';
            } else {
                if (!['image/jpeg','image/png','image/webp','image/gif'].includes(file.type)) {
                    throw new Error('请使用 PNG、JPG、WebP、GIF 图片或图样 JSON。');
                }
                const decoded = await createImageBitmap(file);
                if (current !== token) { decoded.close(); return; }
                source = decoded;
                draft = {title};
                const ratio = source.width / source.height;
                width.value = ratioBound(Math.min(96, 96 * ratio));
                height.value = ratioBound(Math.min(96, 96 / ratio));
                settings.hidden = false;
                settings.querySelectorAll('input').forEach(field => field.disabled = false);
                lock.checked = true;
                colors.value = card.value ? 24 : 12;
                syncCard();
            }
            dialog.classList.add('has-image');
            el('file-name').textContent = file.name;
            refresh();
        } catch (e) {
            if (current !== token) return;
            el('file-name').textContent = '重新选择文件';
            error(e instanceof SyntaxError ? '无法解析 JSON，请选择正确的图样文件。' :
                e.name === 'InvalidStateError' ? '无法读取图片，请换一个文件。' : e.message);
        }
    }
    function change(sourceField) {
        if (!source) return;
        if (lock.checked && [width, height, lock].includes(sourceField) && sourceField.validity.valid) {
            if (sourceField === height) width.value = ratioBound(height.valueAsNumber * source.width / source.height);
            else height.value = ratioBound(width.valueAsNumber * source.height / source.width);
        }
        confirm.disabled = el('import-csv').disabled = true;
        stopJob();
        timer = setTimeout(refresh, 120);
    }
    for (const field of [width, height, colors, lock, transparent]) field.oninput = () => change(field);
    card.onchange = () => { syncCard(); change(card); };
    el('import-csv').onclick = () => downloadMaterials(list, draft.title);
    picker.onchange = () => load(picker.files[0]);
    const drop = el('drop-zone');
    drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
    drop.ondragleave = () => drop.classList.remove('over');
    drop.ondrop = e => {
        e.preventDefault();
        drop.classList.remove('over');
        load(e.dataTransfer.files[0]);
    };
    el('import-form').onsubmit = event => {
        event.preventDefault();
        if (confirm.disabled || !draft?.pattern) return;
        const incoming = draft;
        dialog.close();
        openDraft(incoming);
    };
    return () => {
        clear();
        card.value = defaultCard();
        transparent.checked = true;
        syncCard();
        el('file-name').textContent = '选择文件或拖放到这里';
        dialog.showModal();
    };
}

function saveBlob(blob, filename) {
    if (!blob) throw new Error('图像过大，请先导出 JSON 保存图样。');
    const link = document.createElement('a');
    const url = URL.createObjectURL(blob);
    link.href = url;
    link.download = filename.replace(/[\\/:*?"<>|]/g, '_');
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
}

export function downloadMaterials(list, title, sort) {
    const blob = new Blob([materialCsv(list, sort)], {type: 'text/csv;charset=utf-8'});
    saveBlob(blob, title + '-' + list.name + '-备豆清单.csv');
}

// Screen, exported chart and per-board printout all use the same 1-based visual
// coordinates. A mirrored chart never mutates the underlying JSON or progress.
function sheet(canvas, data, panel = 0, overview = null) {
    const {pattern, title, mirror, bead, board, blank} = data;
    const rows = pattern.grid_data, map = pattern.color_map;
    const empty = bead ? emptyId(pattern) : null;
    const label = id => bead ? codeFor(pattern, id) : id;
    const width = rows[0].length, height = rows.length;
    const {x: x0, top: y0, left, width: cols, height: lines} = boardArea(width, height, board, panel, mirror);
    const idAt = (c, r) => rows[y0 + r][left + (mirror ? cols - 1 - c : c)];
    const counts = new Map();
    for (let r = 0; r < lines; r++) for (let c = 0; c < cols; c++) {
        const id = idAt(c, r);
        if (id !== blank && id !== empty) counts.set(id, (counts.get(id) || 0) + 1);
    }
    const labels = new Map([...counts.keys()].map(id => [id, ink(map[id])]));
    const scale = Math.min(34, Math.floor(5000 / Math.max(width, height)));
    const unit = panel ? 32 : scale;
    const w = Math.max(820, unit * (panel ? board : cols) + 100);
    const across = Math.floor((w - 65) / 190);
    const dx = 58, dy = 111, legendY = dy + unit * lines + 38;
    const legendEnd = legendY + 32 * Math.ceil(counts.size / across);
    const h = legendEnd + (overview ? 190 : 32);
    if (w * h > 32000000) throw new Error('图纸较大，请改用分板打印或导出 JSON。');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = '#163355';
    ctx.textBaseline = 'middle';
    ctx.font = 'bold 25px system-ui';
    ctx.fillText(title + (mirror ? ' · 镜像' : ''), 28, 28, w - 240);
    ctx.textAlign = 'right';
    const mark = el('brand-mark');
    if (mark.complete && mark.naturalWidth) {
        ctx.drawImage(mark, Math.round(w - 70 - ctx.measureText('PixelKnit').width), 11, 34, 34);
    }
    ctx.fillText('PixelKnit', w - 28, 28);
    ctx.textAlign = 'left';
    ctx.font = '17px system-ui';
    const area = panel ? '第 ' + (Math.floor(y0 / board) + 1) + ' 行第 ' +
        (Math.floor(x0 / board) + 1) + ' 列  ·  本板 ' : '';
    ctx.fillText(area + cols + ' × ' + lines + ' 格  ·  ' + counts.size + ' 色  ·  ' +
        (bead ? '拼豆 · ' + cardName(pattern.bead_palette) : '编织') +
        (blank != null ? '  ·  ' + label(blank) + ' 号留空' : '') + '  ·  色号 / HEX / 用量', 28, 62, w - 60);
    ctx.textAlign = 'center';
    ctx.font = Math.min(14, Math.max(9, unit * .52)) + 'px system-ui';
    for (let c = 0; c < cols; c++) {
        if (unit >= 22 || !(c % 5)) ctx.fillText(x0 + c + 1, dx + (c + .5) * unit, dy - 16);
    }
    for (let r = 0; r < lines; r++) {
        if (unit >= 15 || !(r % 5)) ctx.fillText(y0 + r + 1, dx - 23, dy + (r + .5) * unit);
    }
    ctx.font = '600 ' + Math.min(15, Math.max(8, unit * .48)) + 'px system-ui';
    for (let r = 0; r < lines; r++) for (let c = 0; c < cols; c++) {
        const x = dx + unit * c, y = dy + unit * r;
        const id = idAt(c, r), color = map[id];
        ctx.fillStyle = id === blank || id === empty ? '#fff' : hex(color);
        ctx.fillRect(x, y, unit, unit);
        ctx.strokeStyle = 'rgba(22,48,77,.34)';
        ctx.strokeRect(x, y, unit, unit);
        if (id === blank || id === empty) continue;
        ctx.fillStyle = labels.get(id);
        ctx.fillText(label(id), x + unit / 2, y + unit / 2, unit - 2);
    }
    if (bead && board && !panel) {
        ctx.beginPath();
        for (let c = board; c < width; c += board) {
            ctx.moveTo(dx + c * unit, dy);
            ctx.lineTo(dx + c * unit, dy + height * unit);
        }
        for (let r = board; r < height; r += board) {
            ctx.moveTo(dx, dy + r * unit);
            ctx.lineTo(dx + width * unit, dy + r * unit);
        }
        ctx.lineWidth = 4;
        ctx.strokeStyle = 'white';
        ctx.stroke();
        ctx.setLineDash([8, 6]);
        ctx.lineWidth = 2;
        ctx.strokeStyle = '#163355';
        ctx.stroke();
        ctx.setLineDash([]);
    }
    ctx.textAlign = 'left';
    ctx.font = '16px system-ui';
    let i = 0;
    for (const id of [...counts.keys()].sort((a,b) => a - b)) {
        const x = 32 + (i % across) * 190, y = legendY + Math.floor(i / across) * 32;
        ctx.fillStyle = hex(map[id]);
        ctx.fillRect(x, y - 10, 20, 20);
        ctx.strokeStyle = '#94a7b9';
        ctx.lineWidth = 1;
        ctx.strokeRect(x, y - 10, 20, 20);
        ctx.fillStyle = '#163355';
        ctx.fillText(label(id) + '  ' + hex(map[id]) + '  ' + counts.get(id) + (bead ? '颗' : '格'), x + 26, y, 156);
        i++;
    }
    if (!overview) return;

    // A small locator stays with each sheet even if printouts get separated.
    const scaleMap = Math.min(248 / width, 132 / height);
    const posX = 32, posY = legendEnd + 28;
    const pages = Math.ceil(width / board) * Math.ceil(height / board);
    const quantity = [...counts.values()].reduce((sum, value) => sum + value, 0);
    ctx.fillStyle = '#c9d6df';
    ctx.fillRect(32, legendEnd + 3, w - 64, 1);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(overview, posX, posY, width * scaleMap, height * scaleMap);
    const rect = [posX + x0 * scaleMap, posY + y0 * scaleMap, cols * scaleMap, lines * scaleMap];
    ctx.strokeStyle = 'white';
    ctx.lineWidth = 6;
    ctx.strokeRect(...rect);
    ctx.strokeStyle = '#153450';
    ctx.lineWidth = 3;
    ctx.strokeRect(...rect);
    const labelX = posX + width * scaleMap + 33;
    ctx.fillStyle = '#163355';
    ctx.font = 'bold 23px system-ui';
    ctx.fillText('第 ' + panel + ' / ' + pages + ' 板      本板 ' + quantity + ' 颗', labelX, posY + 21);
    ctx.font = '18px system-ui';
    ctx.fillText('整图 ' + width + ' × ' + height + ' 格    ·    每板上限 ' + board + ' × ' + board + ' 格', labelX, posY + 62);
    ctx.fillText('第 ' + (y0 + 1) + '–' + (y0 + lines) + ' 行    ·    第 ' + (x0 + 1) + '–' + (x0 + cols) + ' 列', labelX, posY + 102);
}

function printOptions(data) {
    const field = el('print-scope-field');
    const select = el('print-scope');
    const print = el('print-boards');
    const rows = data.pattern.grid_data;
    field.hidden = true;
    print.hidden = !data.bead || !data.board;
    if (print.hidden) return;
    const across = Math.ceil(rows[0].length / data.board);
    const pages = Math.ceil(rows.length / data.board) * across;
    const total = '共 ' + pages + ' 页';
    select.replaceChildren();
    if (data.panel) {
        const row = Math.ceil(data.panel / across);
        const col = (data.panel - 1) % across + 1;
        select.append(new Option('当前板 · 第 ' + row + ' 行 ' + col + ' 列', data.panel));
    }
    // Offer batches for very large patterns to keep printing practical on phones.
    if (pages > 24) {
        for (let i = 1; i <= pages; i += 24) {
            const end = Math.min(i + 23, pages);
            select.append(new Option('第 ' + i + '–' + end + ' 页 / ' + total, i + '-' + end));
        }
    } else select.append(new Option('全部 · ' + total, '1-' + pages));
    field.hidden = select.options.length < 2;
    print.querySelector('small').textContent = '整图' + total + '，每板一页，可另存为 PDF';
}

async function printBoards(data) {
    const host = el('print-pages');
    const scratch = document.createElement('canvas');
    const [first, last = first] = el('print-scope').value.split('-').map(Number);
    const overview = document.createElement('canvas');
    const map = {...data.pattern.color_map};
    if (data.blank != null) map[data.blank] = [255, 255, 255];
    const rows = data.pattern.grid_data;
    raster(overview, {color_map: map, grid_data: data.mirror ? rows.map(row => [...row].reverse()) : rows});
    host.replaceChildren();
    for (let panel = first; panel <= last; panel++) {
        sheet(scratch, data, panel, overview);
        const image = new Image();
        image.alt = data.title + ' · 第 ' + panel + ' 板';
        image.src = scratch.toDataURL('image/png');
        const page = document.createElement('div');
        page.append(image);
        host.append(page);
        if ((panel - first + 1) % 4 === 0) await new Promise(resolve => requestAnimationFrame(resolve));
    }
    await Promise.all([...host.querySelectorAll('img')].map(img => img.decode()));
    window.addEventListener('afterprint', () => host.replaceChildren(), {once: true});
    window.print();
}

export function bindExport(getData, notify) {
    const dialog = el('export-dialog');
    const include = el('include-progress');
    const print = el('print-boards');
    el('export-btn').onclick = () => {
        const data = getData();
        if (!data) return;
        el('export-info').textContent = data.title +
            (data.mirror ? ' · 图纸按镜像出图，原图和 JSON 保留原方向。' : '') +
            (data.bead && data.pattern.bead_palette ? ' · ' + cardName(data.pattern.bead_palette) : '') +
            (data.blank != null ? ' · 图纸将 ' + codeFor(data.pattern, data.blank) + ' 号留空，像素画保留原色。' : '');
        el('export-csv').hidden = !data.bead;
        el('include-field').hidden = !data.progress;
        printOptions(data);
        dialog.showModal();
    };
    el('export-csv').onclick = () => {
        const data = getData();
        downloadMaterials(materials(data.pattern, data.blank, data.area), data.title);
        dialog.close();
    };
    el('export-json').onclick = () => {
        const data = getData();
        const json = {...data.pattern};
        if (data.progress && include.checked) json.pixelknit = {version: 1, progress: data.progress};
        saveBlob(new Blob([JSON.stringify(json)], {type: 'application/json'}), data.title + '.json');
        dialog.close();
    };
    for (const type of ['chart', 'png']) {
        el('export-' + type).onclick = async () => {
            const data = getData();
            const canvas = document.createElement('canvas');
            dialog.close();
            try {
                if (type === 'chart') sheet(canvas, data);
                else {
                    const source = document.createElement('canvas');
                    raster(source, data.pattern);
                    const factor = Math.min(16, Math.floor(4096 / Math.max(source.width, source.height)));
                    canvas.width = source.width * factor;
                    canvas.height = source.height * factor;
                    const ctx = canvas.getContext('2d');
                    ctx.imageSmoothingEnabled = false;
                    ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
                }
                const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
                saveBlob(blob, data.title + (type === 'chart' ? '-图纸' : '') + '.png');
            } catch (e) {
                notify(e.message);
            }
        };
    }
    print.onclick = async () => {
        const data = getData();
        if (print.disabled || !data.board) return;
        print.disabled = true;
        dialog.close();
        try {
            await printBoards(data);
        } catch {
            el('print-pages').replaceChildren();
            notify('无法生成分板图纸，请尝试导出 PNG。');
        } finally { print.disabled = false; }
    };
}
