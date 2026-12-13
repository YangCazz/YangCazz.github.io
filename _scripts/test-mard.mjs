import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { BeadGuide, Guide, readPattern } from '../apps/PixelKnit/assets/js/pattern.js';
import { Editor } from '../apps/PixelKnit/assets/js/editor.js';
import { fromPixels } from '../apps/PixelKnit/assets/js/raster.js';
import { cards, codeFor, matchPattern, nearestBead } from '../apps/PixelKnit/assets/js/mard.js';
import { materialCsv, materials } from '../apps/PixelKnit/assets/js/materials.js';

const pixels = (w, h, sample) => Uint8ClampedArray.from(
    Array.from({length: w * h}, (_, i) => sample(i % w, Math.floor(i / w))).flat());
const basic = 'mard-221', large = 'mard-291';

test('MARD snapshots match the upstream code and HEX pairs including every extension', () => {
    // HansBug/pindou-color-data @ 178dafbc9e77d3de556550dbd058270200129186
    // SHA-256 of source colors.json: each code + space + uppercase HEX, joined with LF.
    const digests = [
        [basic, 221, 'c190960743f56cf57b40db4a3348fd9e5956bab1d778ca486ac011591ac8370d'],
        [large, 291, 'ea9b36417e287bb2eaaaadf410086bee0dc53708842812afdaf818f6f8e91e4d']
    ];
    for (const [key, count, digest] of digests) {
        const list = cards.get(key);
        assert.equal(list.length, count);
        const codes = list.map(item => item.code);
        assert.equal(new Set(codes).size, count);
        const raw = list.map(({code, rgb}) => code + ' #' +
            rgb.map(c => c.toString(16).padStart(2,'0')).join('').toUpperCase()).join('\n');
        assert.equal(createHash('sha256').update(raw).digest('hex'), digest);
        const source = pixels(count, 10, x => [...list[x].rgb, 255]);
        const pattern = fromPixels(source, count, 10, count, key);
        assert.deepEqual(pattern.grid_data[0].map(id => codeFor(pattern, id)), codes);
        assert.ok(materials(pattern).items.every(color => color.total === 10));
        assert.deepEqual(readPattern(JSON.parse(JSON.stringify(pattern))), pattern);
    }
    const extra = cards.get(large).find(c => c.code === 'ZG8');
    assert.equal(nearestBead(extra.rgb, large).code, 'ZG8');
    assert.notEqual(nearestBead(extra.rgb, basic).code, 'ZG8');
});

test('two blacks merge, transparent holes and white beads remain distinct through editing and CSV', () => {
    const rgba = pixels(40, 10, x => x < 10 ? [10, 10, 10, 0] : x < 20 ? [255, 255, 255, 255] :
        x < 30 ? [0, 0, 0, 255] : [1, 1, 1, 255]);
    const p = fromPixels(rgba, 40, 10, 12, basic);
    const list = materials(p);
    assert.deepEqual([list.total, list.skipped], [300, 100]);
    assert.deepEqual(list.items.map(item => [item.code, item.total]), [['H7', 200], ['H2', 100]]);
    assert.equal(materials(fromPixels(rgba, 40, 10, 12, basic, false)).skipped, 0);
    const guide = new BeadGuide(p);
    guide.configure(29, 1, false);
    const csv = materialCsv(materials(p, null, guide.area));
    assert.ok(csv.startsWith('\uFEFF色卡,色号,HEX,整图用量（颗）,第 1 板用量（颗）'));
    assert.ok(csv.includes('MARD 221 色,H7,#010101,200,90\r\n'));
    assert.ok(csv.includes('MARD 221 色,H2,#FFFFFF,100,100\r\n'));
    guide.markColor();
    assert.deepEqual(guide.progress(), {completed: 100, total: 300});
    assert.equal(materialCsv(materials(p, null, guide.area)), csv);
    assert.equal(new Guide(p).size, 400);
    const editor = new Editor({pattern: p, title: '透明'});
    editor.add([255,255,255]);
    assert.equal(codeFor(editor.pattern, editor.color), 'H2');
    editor.replace([0,0,0]);
    assert.deepEqual(materials(editor.pattern).items.map(i => [i.code, i.total]), [['H7', 300]]);
    editor.undo();
    assert.deepEqual(editor.pattern, p);
    editor.redo();
    editor.add([255,255,255]);
    assert.notEqual(editor.color, 0);
    editor.resize(41, 10);
    assert.equal(materials(editor.pattern).skipped, 110);
});

test('CSV follows the selected ordering and preserves natural code order and counts', () => {
    const colors = cards.get(basic);
    const source = pixels(10, 10, x => [...colors[x < 2 ? 0 : x < 5 ? 1 : 9].rgb, 255]);
    const list = materials(fromPixels(source, 10, 10, 24, basic));
    const rows = sort => materialCsv(list, sort).trim().split('\r\n').slice(1)
        .map(line => line.split(',')).map(([, code, , total]) => [code, Number(total)]);
    assert.deepEqual(rows('code'), [['A1',20], ['A2',30], ['A10',50]]);
    assert.deepEqual(rows(), [['A10',50], ['A2',30], ['A1',20]]);
});

test('the color limit selects real codes and rematches all pixels to the reduced set', () => {
    const rgba = pixels(60, 37, (x,y) => [(x * 7 + y) % 256, y * 6, (x * 17) % 256, 255]);
    for (const size of [2, 8, 24]) {
        const p = fromPixels(rgba, 60, 37, size, large);
        const list = materials(p);
        assert.equal(list.items.length, size);
        assert.equal(list.total, 2220);
        assert.ok(list.items.every(i => cards.get(large).some(entry => entry.code === i.code)));
        assert.deepEqual(fromPixels(rgba, 60, 37, size, large), p);
    }
    assert.throws(() => fromPixels(rgba, 60, 37, 222, basic));
    assert.throws(() => fromPixels(rgba, 60, 37, 292, large));
    assert.throws(() => fromPixels(rgba, 60, 37, 7, 'unknown'));
    assert.throws(() => fromPixels(new Uint8ClampedArray(400), 10, 10, 6, basic), /留空/);
});

test('MARD uses the same coordinates for partial boards, mirrored layouts, progress and shopping totals', () => {
    const rgba = pixels(72,38,(x,y) => [x * 3, y * 6, (x + y) * 2, x < 8 ? 0 : 255]);
    const p = fromPixels(rgba, 72, 38, 12, basic);
    const guide = new BeadGuide(p);
    const omit = guide.order[1];
    guide.omit(omit);
    const whole = materials(p, omit);
    assert.ok(whole.skipped > 8 * 38);
    for (const board of [29, 32, 50]) for (const mirror of [true, false]) {
        guide.configure(board, 0, mirror);
        const perCode = new Map();
        const {across, down} = guide.area;
        for (let panel = 1; panel <= across * down; panel++) {
            guide.configure(board, panel, mirror);
            const part = materials(p, omit, guide.area);
            assert.equal(part.total, guide.progress().total);
            for (const item of part.items) {
                assert.equal(item.local, guide.counts.get(item.id) || 0);
                perCode.set(item.code, (perCode.get(item.code) || 0) + item.local);
            }
        }
        for (const item of whole.items) assert.equal(perCode.get(item.code), item.total);
    }
    guide.configure(29, 0, false);
    for (let i = 0; i < guide.order.length; i++) guide.markColor();
    assert.deepEqual(guide.progress(), {completed: whole.total, total: whole.total});
    const restored = new BeadGuide(p, guide.serialize());
    assert.deepEqual(restored.progress(), guide.progress());
    restored.omit(null);
    assert.deepEqual(restored.progress(), {completed: whole.total, total: 64 * 38});
});

test('converting legacy files preserves the original and validates imported brand codes', () => {
    const source = {color_map: {0:[0,0,0], 9:[1,1,1], 7:[255,255,255]},
        grid_data: Array.from({length:10}, () => [0, 7, 7, 7, 9, 0, 7, 9, 0, 7])};
    const before = structuredClone(source);
    const p = matchPattern(source, basic);
    assert.deepEqual(source, before);
    assert.deepEqual(materials(p).items.map(item => item.total), [50, 50]);
    assert.equal(materials(source).items.length, 3);
    assert.equal(materials(matchPattern(source, basic, 0)).skipped, 30);
    assert.deepEqual(readPattern(source), before);
    assert.throws(() => readPattern({...p, bead_palette: 'mard-999'}), /色卡/);
    assert.throws(() => readPattern({...p, bead_codes: {1:'H7', 2:'H2'}}), /不一致/);
    assert.throws(() => readPattern({...p, color_map: {...p.color_map, 1:[100,100,100]}}), /不一致/);
});
