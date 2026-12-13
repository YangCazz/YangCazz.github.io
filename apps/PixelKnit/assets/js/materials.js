import { hex } from './pattern.js';
import { cardName, codeFor, emptyId } from './mard.js';

// Use original grid coordinates even when the visible panel is mirrored.
// Quantities are for sourcing beads. Completion changes remaining work only.
export function materials(pattern, blank = null, area = null) {
    const empty = emptyId(pattern);
    const counts = new Map();
    const panel = area?.panel || 0;
    const rows = pattern.grid_data;
    let total = 0, local = 0;
    for (let r = 0; r < rows.length; r++) {
        const onRow = panel && r >= area.top && r < area.top + area.height;
        for (let c = 0; c < rows[r].length; c++) {
            const id = rows[r][c];
            if (id === blank || id === empty) continue;
            if (!counts.has(id)) counts.set(id, {
                id, code: codeFor(pattern, id), hex: hex(pattern.color_map[id]), total: 0, local: 0
            });
            const item = counts.get(id);
            item.total++;
            total++;
            if (onRow && c >= area.left && c < area.left + area.width) {
                item.local++;
                local++;
            }
        }
    }
    const items = [...counts.values()].sort((a,b) => b.total - a.total || a.id - b.id);
    const skipped = rows.length * rows[0].length - total;
    return {name: cardName(pattern.bead_palette), items, total, local, skipped, panel};
}

const byCode = new Intl.Collator('en', {numeric: true});

function orderedItems({items}, sort) {
    return sort === 'code' ? items.slice().sort((a,b) => byCode.compare(a.code, b.code)) : items;
}

export function materialCsv(list, sort = 'amount') {
    const rows = [['色卡', '色号', 'HEX', '整图用量（颗）']];
    if (list.panel) rows[0].push('第 ' + list.panel + ' 板用量（颗）');
    for (const item of orderedItems(list, sort)) {
        const fields = [list.name, item.code, item.hex, item.total];
        if (list.panel) fields.push(item.local);
        rows.push(fields);
    }
    // The fields are validated codes, hex, counts and fixed labels only.
    return '\uFEFF' + rows.map(row => row.join(',')).join('\r\n') + '\r\n';
}

const count = n => n.toLocaleString('zh-CN');

export function renderMaterials(host, list, sort = 'amount') {
    const {items, total, skipped, panel, local} = list;
    host.querySelector('output').textContent = items.length + ' 色 · ' + count(total) + ' 颗' +
        (panel ? ' · 本板 ' + count(local) + ' 颗' : '') + (skipped ? ' · 留空 ' + count(skipped) + ' 格' : '');
    const table = host.querySelector('table');
    table.replaceChildren();
    const head = table.createTHead().insertRow();
    for (const name of ['色号', '色值', ...(panel ? ['本板'] : []), '整图']) {
        const cell = document.createElement('th');
        cell.scope = 'col';
        cell.textContent = name;
        head.append(cell);
    }
    const body = table.createTBody();
    for (const item of orderedItems(list, sort)) {
        const row = body.insertRow();
        const label = document.createElement('th');
        label.scope = 'row';
        const dot = document.createElement('i');
        dot.style.backgroundColor = item.hex;
        label.append(dot, item.code);
        row.append(label);
        row.insertCell().textContent = item.hex;
        if (panel) row.insertCell().textContent = count(item.local);
        row.insertCell().textContent = count(item.total);
    }
    table.parentElement.scrollTop = 0;
}
