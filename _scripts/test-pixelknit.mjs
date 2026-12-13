import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Guide, BeadGuide, blankPattern, colorCounts, readPattern } from '../apps/PixelKnit/assets/js/pattern.js';
import { Editor } from '../apps/PixelKnit/assets/js/editor.js';
import { fromPixels } from '../apps/PixelKnit/assets/js/raster.js';
import { Algorithms } from '../apps/PixelKnit/assets/js/utils/Algorithms.js';

const read = file => JSON.parse(readFileSync(new URL('../apps/PixelKnit/data/json/' + file, import.meta.url), 'utf8'));

test('every pattern covers each cell once in the original diagonal order and in horizontal rows', () => {
    for (const entry of read('maps_list.json').maps) {
        const pattern = readPattern(read(entry.file));
        const {diagonalPaths} = Algorithms.calculateAllDiagonalPaths(pattern.grid_data, pattern.color_map);
        const guide = new Guide(pattern);
        assert.equal(guide.total, diagonalPaths.length);
        for (const mode of ['diagonal', 'rows']) {
            guide.switchMode(mode);
            const visited = new Set();
            for (let i = 0; i < guide.total; i++) {
                const line = guide.line(i);
                if (mode === 'diagonal') assert.deepEqual(line, diagonalPaths[i].path);
                for (const cell of line) {
                    assert.equal(guide.lineAt(cell), i);
                    visited.add(guide.key(cell));
                }
                assert.deepEqual(guide.segments(line).flatMap(run => run.cells), line);
            }
            assert.equal(visited.size, guide.size);
        }
        assert.equal([...colorCounts(pattern).values()].reduce((a, b) => a + b), guide.size);
    }
});

test('opening a saved row, browsing, marking and undoing preserve earlier stitches', () => {
    const pattern = readPattern(read('alpine.json'));
    const first = {row: 37, col: 70};
    const guide = new Guide(pattern, {isDiagonalMode: true, currentDiagonalIndex: 1,
        completedSquares: [first, first, null, {col: 72, row: 0}, {col: 0, row: -1}]});
    assert.equal(guide.step, 1);
    assert.equal(guide.done.size, 1);
    guide.step++;
    guide.step--;
    assert.equal(guide.done.size, 1);
    guide.mark(guide.line());
    assert.equal(guide.step, 2);
    assert.equal(guide.done.size, 2);
    guide.undoMark();
    assert.equal(guide.step, 1);
    assert.deepEqual(guide.done, new Set([guide.key(first)]));
    guide.switchMode('manual');
    guide.select({row: 0, col: 3}, {row: 9, col: 12});
    const restored = new Guide(pattern, guide.serialize());
    assert.equal(restored.mode, 'manual');
    assert.deepEqual(restored.line(), guide.line());
    restored.mark(restored.line());
    assert.equal(restored.done.size, 11);
    restored.reset();
    assert.equal(restored.done.size, 0);
    restored.undoMark();
    assert.equal(restored.done.size, 11);
});

test('a partially finished row advances to the next unfinished row only after its last run', () => {
    const data = blankPattern(12, 11);
    data.grid_data[10][2] = 2;
    const guide = new Guide(data);
    guide.switchMode('rows');
    const runs = guide.segments();
    assert.deepEqual(runs.map(run => run.cells.length), [9, 1, 2]);
    guide.mark(runs[0].cells);
    assert.equal(guide.step, 0);
    guide.mark(guide.line());
    assert.equal(guide.step, 1);
    assert.equal(guide.done.size, 12);
    guide.step = 10;
    guide.mark(guide.line());
    assert.equal(guide.step, 1);
    for (let n = 0; n < 9; n++) guide.mark(guide.line());
    assert.equal(guide.done.size, guide.size);
    assert.equal(guide.serialize().isConfirmedCompleted, true);
    guide.undoMark();
    assert.equal(guide.done.size, guide.size - 12);
});

test('large progress survives a JSON round trip without exhausting the browser storage quota', () => {
    const pattern = blankPattern(500, 500);
    const guide = new Guide(pattern);
    guide.switchMode('rows');
    for (let n = 0; n < 498; n++) guide.mark(guide.line());
    const stored = JSON.stringify(guide.serialize());
    assert.ok(stored.length < 1000);
    const restored = new Guide(pattern, JSON.parse(stored));
    assert.equal(restored.done.size, 249000);
    assert.equal(restored.step, 498);
    assert.ok(restored.done.has(249999));
    assert.ok(!restored.done.has(0));
});

test('image reduction handles transparency, single shades and the requested color limit', () => {
    const buffer = new Uint8ClampedArray(400);
    const plain = fromPixels(buffer, 10, 10, 12);
    assert.deepEqual(plain.color_map, {1: [255, 255, 255]});
    for (let i = 0; i < 100; i++) buffer.set([i * 2, 25, 255 - i * 2, 255], 4 * i);
    const pattern = readPattern(fromPixels(buffer, 10, 10, 6));
    assert.ok(colorCounts(pattern).size <= 6);
    assert.ok(colorCounts(pattern).size >= 2);
    assert.throws(() => fromPixels(buffer, 10, 10, 0));
    assert.throws(() => blankPattern(501, 10));
    assert.throws(() => readPattern({...plain, color_map: {1: [0, 256, 0]}}));
    plain.grid_data[0][2] = 99;
    assert.throws(() => readPattern(plain));
});

test('bead counts stay separate from knitting, including mirrored layouts and undo', () => {
    const pattern = readPattern(read('alpine.json'));
    const knit = new Guide(pattern);
    const beads = new BeadGuide(pattern);
    beads.mirror = true;
    beads.board = 32;
    const first = beads.color;
    const count = beads.pending.get(first);
    const key = beads.rows.flat().indexOf(first);
    beads.change([key], true);
    assert.equal(beads.pending.get(first), count - 1);
    beads.markColor();
    assert.equal(beads.pending.get(first), 0);
    assert.notEqual(beads.color, first);
    assert.equal(beads.done.size, count);
    assert.equal(knit.done.size, 0);
    beads.undoMark();
    assert.equal(beads.color, first);
    assert.equal(beads.done.size, 1);
    const loaded = new BeadGuide(pattern, beads.serialize());
    assert.equal(loaded.pending.get(first), count - 1);
    assert.equal(loaded.board, 32);
    assert.ok(loaded.mirror);
    loaded.reset();
    assert.equal(loaded.pending.get(first), count);
    loaded.undoMark();
    assert.equal(loaded.pending.get(first), count - 1);
    for (const id of loaded.order) {
        loaded.color = id;
        loaded.markColor();
    }
    assert.equal(loaded.done.size, knit.size);
    assert.equal([...loaded.pending.values()].reduce((a,b)=>a+b), 0);
});

test('the editor isolates the source and treats one continuous stroke as one undo step', () => {
    const pattern = blankPattern(20, 10);
    const editor = new Editor({pattern, title:'样本'});
    editor.color = 3;
    editor.start({row: 0, col: 10});
    editor.move({row: 9, col: 10});
    editor.finish(true);
    assert.equal(colorCounts(editor.pattern).get(3), 10);
    assert.equal(colorCounts(pattern).size, 1);
    editor.tool = 'fill';
    editor.color = 4;
    editor.start({row: 5, col: 3});
    editor.finish(true);
    assert.equal(colorCounts(editor.pattern).get(4), 100);
    editor.undo();
    assert.equal(colorCounts(editor.pattern).get(3), 10);
    editor.undo();
    assert.equal(editor.dirty, false);
    editor.redo();
    editor.tool = 'pen';
    editor.start({row: 0, col: 2});
    editor.move({row: 2, col: 7});
    editor.finish(false);
    assert.equal(colorCounts(editor.pattern).get(4), undefined);
    editor.redo();
    assert.equal(colorCounts(editor.pattern).get(4), 100);
    editor.replace(pattern.color_map[3]);
    assert.equal(colorCounts(editor.pattern).get(3), 110);
    editor.resize(40, 44);
    assert.deepEqual(editor.pattern.color_map[editor.pattern.grid_data[3][25]], [255, 255, 255]);
    editor.undo();
    assert.equal(editor.pattern.grid_data.length, 10);
    editor.undo();
    assert.equal(colorCounts(editor.pattern).get(4), 100);
});

test('partial boards cover the original cells exactly once, including a mirrored right edge', () => {
    const pattern = readPattern(read('lighthouse.json'));
    for (const board of [29, 32, 50]) for (const mirror of [false, true]) {
        const guide = new BeadGuide(pattern);
        const keys = new Set();
        guide.configure(board, 0, mirror);
        const totalBoards = guide.area.across * guide.area.down;
        for (let panel = 1; panel <= totalBoards; panel++) {
            guide.configure(board, panel, mirror);
            const {x, top, width, height} = guide.area;
            assert.ok(width > 0 && width <= board && height > 0 && height <= board);
            assert.equal([...guide.pending.values()].reduce((a, b) => a + b), width * height);
            for (let row = 0; row < height; row++) for (let col = 0; col < width; col++) {
                const key = guide.globalKey({row, col: mirror ? width - 1 - col : col});
                assert.equal(key, (row + top) * guide.width + (mirror ? guide.width - x - col - 1 : x + col));
                assert.ok(!keys.has(key));
                keys.add(key);
            }
            for (const id of guide.order) {
                guide.color = id;
                guide.markColor();
            }
            assert.equal(guide.visibleDone().size, width * height);
            assert.equal(guide.done.size, keys.size);
        }
        assert.equal(keys.size, guide.size);
        const restored = new BeadGuide(pattern, guide.serialize());
        assert.equal(restored.area.panel, totalBoards);
        assert.equal(restored.progress().completed, guide.size);
        guide.configure(0, 0, !mirror);
        guide.undoMark();
        assert.equal(guide.area.panel, totalBoards);
        assert.equal(guide.mirror, mirror);
        assert.ok(guide.pending.get(guide.color) > 0);
    }
});

test('leaving a bead color empty changes the material list without losing progress', () => {
    const pattern = blankPattern(30, 30);
    pattern.grid_data[0][0] = 2;
    const beads = new BeadGuide(pattern);
    beads.change([0, 1, 2], true);
    beads.omit(1);
    assert.deepEqual(beads.progress(), {completed: 1, total: 1});
    assert.deepEqual(beads.order, [2]);
    beads.configure(29, 4, false);
    assert.equal(beads.counts.size, 0);
    beads.markColor();
    assert.equal(beads.done.size, 3);
    const restored = new BeadGuide(pattern, beads.serialize());
    assert.equal(restored.blank, 1);
    assert.equal(restored.color, undefined);
    restored.reset();
    assert.deepEqual(restored.progress(), {completed: 0, total: 1});
    restored.undoMark();
    restored.omit(null);
    assert.deepEqual(restored.progress(), {completed: 3, total: 900});
    assert.deepEqual([...restored.pending], [[1, 1]]);
    assert.equal(new Guide(pattern).progress().total, 900);
});

test('import validation catches bad files and handles palettes that start at a non-standard ID', () => {
    const pattern = {grid_data: Array.from({length: 10}, () => Array(10).fill('2')), color_map: {2: [1, 2, 3]}};
    const editor = new Editor({pattern: readPattern(pattern), title: '导入', fresh: true});
    assert.equal(editor.color, 2);
    assert.throws(() => readPattern({...pattern, color_map: {2: [256, 0, 0]}}));
    assert.throws(() => readPattern({...pattern, color_map: {1: [1, 2, 3]}}));
    assert.throws(() => readPattern({...pattern, grid_data: pattern.grid_data.slice(0, 9)}));
    pattern.grid_data[9].pop();
    assert.throws(() => readPattern(pattern));
});
