import { standard, extended } from './mard-data.js';

// The source palette is small enough to ship with the application. Color
// matching never depends on a network request, the screen profile or a server.
const linear = Float64Array.from({length: 256}, (_, n) => {
    const x = n / 255;
    return x <= .04045 ? x / 12.92 : ((x + .055) / 1.055) ** 2.4;
});

// Linear sRGB to OKLab (D65), https://bottosson.github.io/posts/oklab/
function lab(rgb) {
    const r = linear[rgb[0]], g = linear[rgb[1]], b = linear[rgb[2]];
    const l = Math.cbrt(.4122214708 * r + .5363325363 * g + .0514459929 * b);
    const m = Math.cbrt(.2119034982 * r + .6806995451 * g + .1073969566 * b);
    const s = Math.cbrt(.0883024619 * r + .2817188376 * g + .6299787005 * b);
    return [
        .2104542553 * l + .793617785 * m - .0040720468 * s,
        1.9779984951 * l - 2.428592205 * m + .4505937099 * s,
        .0259040371 * l + .7827717662 * m - .808675766 * s
    ];
}

function swatches(table) {
    return Object.entries(table).map(([code, value]) => {
        const rgb = [value >> 16, (value >> 8) & 255, value & 255];
        return {code, rgb, lab: lab(rgb)};
    });
}

const base = swatches(standard);
const full = base.concat(swatches(extended));
const byRGB = new Map(full.map(entry => [entry.rgb.join(','), entry]));
const baseSet = new Set(base);
export const cards = new Map([['mard-221', base], ['mard-291', full]]);
export const cardName = key => key ? 'MARD ' + cards.get(key).length + ' 色' : '图样编号';
export const emptyId = pattern => pattern.bead_palette && pattern.color_map[0] ? 0 : null;
export const codeFor = (pattern, id) => id === emptyId(pattern) ? '空' : pattern.bead_codes?.[id] ?? String(id);

// IDs remain numeric for old files and knitting. A separate map records real
// catalogue codes. In MARD files only, zero is reserved for a transparent hole.
export function identify(pattern, supplied) {
    const key = pattern.bead_palette;
    if (!cards.has(key)) throw new Error('无法识别拼豆色卡，请检查文件中的色卡版本。');
    const codes = {};
    const seen = new Set();
    for (const [id, rgb] of Object.entries(pattern.color_map)) {
        if (id === '0') {
            if (rgb.join(',') !== '255,255,255' || supplied?.[id] != null) throw new Error('拼豆留空格的定义无效。');
            continue;
        }
        const entry = byRGB.get(rgb.join(','));
        if (!entry || (key === 'mard-221' && !baseSet.has(entry)) ||
            (supplied != null && supplied[id] !== entry.code) || seen.has(entry.code)) {
            throw new Error('拼豆色号和色卡不一致，请核对图样文件。');
        }
        seen.add(entry.code);
        codes[id] = entry.code;
    }
    pattern.bead_codes = codes;
    return pattern;
}

const distance = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2;
function nearest(point, list) {
    let best = Infinity, chosen;
    for (let i = 0; i < list.length; i++) {
        const d = distance(point, list[i].lab);
        if (d < best) {
            best = d;
            chosen = list[i];
            if (!d) break;
        }
    }
    return chosen;
}

export function nearestBead(rgb, key) {
    return nearest(lab(rgb), cards.get(key));
}

// Limit the shopping list, not the range searched. First match all pixels.
// Merge the least costly pair (frequency × squared perceptual distance),
// then rematch the original samples to the surviving real swatches.
function reduce(weights, limit, card) {
    // A merge changes a shade's weight, never its coordinates. Reuse each
    // nearest neighbor until that neighbor is removed from the palette.
    const neighbors = new Map();
    const list = card.filter(entry => weights.has(entry));
    while (list.length > limit) {
        let best = Infinity, remove, keep;
        for (const a of list) {
            let pair = neighbors.get(a);
            if (!pair || !weights.has(pair.entry)) {
                pair = {distance: Infinity};
                for (const b of list) {
                    if (a === b) continue;
                    const score = distance(a.lab, b.lab);
                    if (score < pair.distance) pair = {entry: b, distance: score};
                }
                neighbors.set(a, pair);
            }
            const cost = weights.get(a) * pair.distance;
            if (cost <= best) {
                best = cost;
                remove = a;
                keep = pair.entry;
            }
        }
        weights.set(keep, weights.get(keep) + weights.get(remove));
        weights.delete(remove);
        list.splice(list.indexOf(remove), 1);
    }
    return list;
}

// One entry per RGB in photos or per source ID in existing patterns.
export function matchColors(histogram, key, limit) {
    const card = cards.get(key);
    if (!card) throw new Error('请选择拼豆色卡。');
    if (!Number.isInteger(limit) || limit < 2 || limit > card.length) {
        throw new Error('请将颜色数设为 2 至 ' + card.length + '。');
    }
    const weights = new Map();
    for (const item of histogram.values()) {
        const entry = nearestBead(item.rgb, key);
        weights.set(entry, (weights.get(entry) || 0) + item.count);
        item.entry = entry;
    }
    if (weights.size > limit) {
        const kept = reduce(weights, limit, card);
        const included = new Set(kept);
        for (const item of histogram.values()) {
            if (!included.has(item.entry)) item.entry = nearest(lab(item.rgb), kept);
        }
    }
    const selected = new Set();
    for (const item of histogram.values()) selected.add(item.entry);
    const ids = new Map(), colors = {};
    for (const entry of card) {
        if (!selected.has(entry)) continue;
        const id = ids.size + 1;
        ids.set(entry, id);
        colors[id] = entry.rgb.slice();
    }
    for (const item of histogram.values()) item.id = ids.get(item.entry);
    return colors;
}

// A conversion is always a new pattern. The source, both sets of progress
// and the original knitting palette stay intact, even when colors merge.
export function matchPattern(pattern, key, blank = null) {
    const histogram = new Map();
    const empty = emptyId(pattern);
    let holes = false;
    for (const row of pattern.grid_data) for (const id of row) {
        if (id === empty || id === blank) { holes = true; continue; }
        const item = histogram.get(id);
        if (item) item.count++;
        else histogram.set(id, {rgb: pattern.color_map[id], count: 1});
    }
    const color_map = matchColors(histogram, key, cards.get(key)?.length);
    if (holes) color_map[0] = [255, 255, 255];
    const grid_data = pattern.grid_data.map(row => row.map(id => histogram.get(id)?.id ?? 0));
    return identify({grid_data, color_map, bead_palette: key});
}
