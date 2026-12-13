import { checkDimensions } from './pattern.js';
import { identify, matchColors } from './mard.js';

// Downsample before quantizing. Keep the original RGB frequencies for
// both the free-color quantizer and the constrained MARD match.
export function fromPixels(rgba, width, height, limit, card = '', transparent = true) {
    checkDimensions(width, height);
    if (rgba.length !== width * height * 4) throw new Error('图像像素数量与尺寸不符。');
    if (!card && (!Number.isInteger(limit) || limit < 2 || limit > 48)) {
        throw new Error('请将颜色数设为 2 至 48。');
    }
    const histogram = new Map();
    const pixels = new Int32Array(width * height);
    let holes = false;
    for (let p = 0, i = 0; p < pixels.length; p++, i += 4) {
        if (card && transparent && rgba[i + 3] < 128) {
            pixels[p] = -1;
            holes = true;
            continue;
        }
        const alpha = rgba[i + 3] / 255;
        const blend = channel => Math.round(rgba[i + channel] * alpha + 255 * (1 - alpha));
        const r = blend(0), g = blend(1), b = blend(2);
        const key = (r << 16) | (g << 8) | b;
        pixels[p] = key;
        const entry = histogram.get(key);
        if (entry) entry.count++;
        else histogram.set(key, {rgb: [r, g, b], count: 1});
    }

    if (!histogram.size) throw new Error('图中没有可摆放的格子，请取消“透明处留空”或更换图片。');
    const color_map = card ? matchColors(histogram, card, limit) : freeColors(histogram, limit);
    if (holes) color_map[0] = [255, 255, 255];
    const grid_data = Array.from({length: height}, (_, row) =>
        Array.from({length: width}, (_, col) => {
            const key = pixels[row * width + col];
            return key === -1 ? 0 : histogram.get(key).id;
        }));
    return card ? identify({grid_data, color_map, bead_palette: card}) : {grid_data, color_map};
}

function freeColors(histogram, limit) {
    function box(entries) {
        const low = [255, 255, 255], high = [0, 0, 0], sums = [0, 0, 0];
        let weight = 0;
        for (const {rgb, count} of entries) {
            weight += count;
            for (let c = 0; c < 3; c++) {
                low[c] = Math.min(low[c], rgb[c]);
                high[c] = Math.max(high[c], rgb[c]);
                sums[c] += rgb[c] * count;
            }
        }
        const ranges = high.map((x, c) => x - low[c]);
        const span = Math.max(...ranges);
        return {entries, weight, priority: span * Math.sqrt(weight), axis: ranges.indexOf(span),
            shade: sums.map(sum => Math.round(sum / weight))};
    }

    const groups = [box([...histogram.values()])];
    while (groups.length < limit) {
        groups.sort((a, b) => b.priority - a.priority);
        if (!groups[0].priority) break;
        const {entries, weight, axis} = groups.shift();
        entries.sort((a, b) => a.rgb[axis] - b.rgb[axis]);
        let split = 0, tally = 0;
        while (split < entries.length - 1 && tally < weight / 2) tally += entries[split++].count;
        groups.push(box(entries.slice(0, split)), box(entries.slice(split)));
    }
    const shades = groups.sort((a, b) => b.weight - a.weight).map(group => group.shade);
    const used = new Map();
    const color_map = {};
    for (const item of histogram.values()) {
        let best = Infinity, nearest = 0;
        const [red, green, blue] = item.rgb;
        for (let i = 0; i < shades.length; i++) {
            const [r, g, b] = shades[i];
            const distance = 3 * (red - r) ** 2 + 4 * (green - g) ** 2 + 2 * (blue - b) ** 2;
            if (distance < best) { best = distance; nearest = i; }
        }
        if (!used.has(nearest)) {
            used.set(nearest, used.size + 1);
            color_map[used.size] = shades[nearest];
        }
        item.id = used.get(nearest);
    }
    return color_map;
}

// One source pixel per stitch keeps previews and exports independent of screen zoom.
export function raster(canvas, pattern) {
    const rows = pattern.grid_data;
    canvas.width = rows[0].length;
    canvas.height = rows.length;
    const ctx = canvas.getContext('2d');
    const image = ctx.createImageData(canvas.width, canvas.height);
    let i = 0;
    for (const row of rows) {
        for (const id of row) {
            const rgb = pattern.color_map[id];
            image.data[i++] = rgb[0];
            image.data[i++] = rgb[1];
            image.data[i++] = rgb[2];
            image.data[i++] = pattern.bead_palette && id === 0 ? 0 : 255;
        }
    }
    ctx.putImageData(image, 0, 0);
}

export function samplePhoto(photo, width, height) {
    checkDimensions(width, height);
    const sample = document.createElement('canvas');
    sample.width = width;
    sample.height = height;
    const ctx = sample.getContext('2d', {willReadFrequently: true});
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(photo, 0, 0, width, height);
    return ctx.getImageData(0, 0, width, height).data;
}
