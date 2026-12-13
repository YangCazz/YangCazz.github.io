import { hex, ink } from './pattern.js';
import { cards, cardName, emptyId, matchPattern } from './mard.js';
import { materials, renderMaterials } from './materials.js';
import { downloadMaterials } from './files.js';

const el = id => document.getElementById(id);

export function bindMaterials(getData, openCopy) {
    const dialog = el('material-dialog');
    const select = el('material-card');
    const sort = el('material-sort');
    const apply = el('apply-card');
    const download = el('materials-csv');
    let source, mapped, list;

    const display = () => renderMaterials(el('material-list'), list, sort.value);
    function update() {
        const {pattern, blank, area} = source;
        const convert = select.value && select.value !== pattern.bead_palette;
        mapped = convert ? matchPattern(pattern, select.value, blank) : pattern;
        list = materials(mapped, convert ? null : blank, area);
        apply.hidden = !convert;
        apply.disabled = download.disabled = !list.total;
        el('material-tip').textContent = convert ?
            '已合并相同色号。使用新配色会创建副本，原图和进度保留。' :
            (pattern.bead_palette ? list.name + '，色值供屏幕参考。' : '选一套 MARD 色卡，将原图编号换成拼豆色号。') +
            '用量按整图统计，不扣除已摆放的豆子。';
        display();
    }
    el('bead-materials').onclick = el('edit-materials').onclick = () => {
        source = getData();
        select.value = source.pattern.bead_palette || '';
        select.options[0].hidden = !!select.value;
        el('material-card-field').hidden = source.editing;
        update();
        dialog.showModal();
    };
    select.onchange = update;
    sort.onchange = display;
    download.onclick = () => downloadMaterials(list, source.title, sort.value);
    apply.onclick = () => {
        dialog.close();
        openCopy({pattern: mapped, title: source.title.slice(0, 48) + ' · ' + list.name, fresh: true});
    };
    dialog.addEventListener('close', () => {
        if (!dialog.open) source = mapped = list = null;
    });
}

// The color input remains the single value consumed by the editor. In MARD
// mode it is controlled by the searchable catalogue instead of a free picker.
function choose(entry) {
    const button = el('pick-bead');
    const value = hex(entry.rgb);
    el('custom-color-input').value = value;
    button.querySelector('i').style.backgroundColor = value;
    button.querySelector('span').textContent = entry.code;
    button.title = '选择拼豆色号 · ' + entry.code + ' ' + value;
    button.setAttribute('aria-label', button.title);
}

export function renderPicker(pattern, id) {
    const key = pattern.bead_palette;
    const empty = id === emptyId(pattern);
    el('custom-color-input').hidden = !!key;
    el('pick-bead').hidden = el('edit-materials').hidden = !key;
    el('replace-color').disabled = empty;
    if (!key) return;
    const card = cards.get(key);
    choose(card.find(entry => entry.code === pattern.bead_codes[id]) || card[0]);
}

export function bindPicker(getPattern) {
    const dialog = el('swatch-dialog');
    const field = el('swatch-search');
    const grid = el('swatch-grid');
    function filter() {
        const raw = field.value.trim().toUpperCase();
        const query = raw.replace(/^#/, '');
        const current = el('custom-color-input').value.toUpperCase();
        const card = cards.get(getPattern().bead_palette);
        // A code prefix like A1 should not also list unrelated shades with #A1… RGB.
        const byCode = !raw.startsWith('#') && card.some(entry => entry.code.startsWith(query));
        grid.replaceChildren();
        for (const entry of card) {
            const value = hex(entry.rgb);
            const label = byCode ? entry.code : value.slice(1);
            if (!label.startsWith(query)) continue;
            const button = document.createElement('button');
            button.textContent = entry.code;
            button.style.backgroundColor = value;
            button.style.color = ink(entry.rgb);
            button.setAttribute('aria-pressed', String(value === current));
            button.title = entry.code + ' · ' + value;
            button.onclick = () => { choose(entry); dialog.close(); };
            if (byCode && entry.code === query) grid.prepend(button);
            else grid.append(button);
        }
        grid.scrollTop = 0;
    }
    el('pick-bead').onclick = () => {
        el('swatch-title').textContent = cardName(getPattern().bead_palette);
        field.value = '';
        filter();
        dialog.showModal();
        field.focus();
        grid.querySelector('[aria-pressed=true]')?.scrollIntoView({block: 'center'});
    };
    field.oninput = filter;
    field.onkeydown = event => {
        if (event.key !== 'Enter' || event.isComposing) return;
        // Closing restores focus to the picker. Don't activate it a second time.
        event.preventDefault();
        grid.querySelector('button')?.click();
    };
}
