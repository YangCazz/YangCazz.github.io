import { Algorithms } from './utils/Algorithms.js';
import { identify, emptyId } from './mard.js';

export const MIN_SIDE = 10;
export const MAX_SIDE = 500;

export function hex(rgb) {
    return '#' + rgb.map(n => n.toString(16).padStart(2, '0')).join('').toUpperCase();
}

// Pick legible color numbers for swatches, the zoomed grid and printouts.
export function ink(rgb) {
    const [r, g, b] = rgb.map(n => {
        const x = n / 255;
        return x <= .04045 ? x / 12.92 : ((x + .055) / 1.055) ** 2.4;
    });
    const luminance = .2126 * r + .7152 * g + .0722 * b;
    return luminance >= .18 ? '#000' : '#fff';
}

export function checkDimensions(width, height) {
    if (![width, height].every(n => Number.isInteger(n) && n >= MIN_SIDE && n <= MAX_SIDE)) {
        throw new Error('宽和高都需要是 10 到 500 之间的整数。');
    }
}

// Keep original color IDs in downloaded files and pre-existing local patterns.
export function readPattern(data) {
    const rows = data?.grid_data;
    const colors = data?.color_map;
    if (!Array.isArray(rows) || !rows.length || !Array.isArray(rows[0]) ||
        !colors || typeof colors !== 'object') {
        throw new Error('缺少图样网格或颜色表，请选择 PixelKnit 导出的 JSON。');
    }
    const width = rows[0].length;
    checkDimensions(width, rows.length);
    const palette = {};
    for (const [key, rgb] of Object.entries(colors)) {
        if (!/^\d{1,9}$/.test(key) || !Array.isArray(rgb) || rgb.length !== 3 ||
            !rgb.every(value => Number.isInteger(value) && value >= 0 && value <= 255)) {
            throw new Error('颜色表中有无效的色号或 RGB 值。');
        }
        palette[Number(key)] = rgb.slice();
    }
    if (!Object.keys(palette).length || !rows.every(row => Array.isArray(row) && row.length === width &&
        row.every(id => (Number.isInteger(id) || (typeof id === 'string' && /^\d{1,9}$/.test(id))) &&
            Object.hasOwn(palette, Number(id))))) {
        throw new Error('图样行宽不一致，或部分格子找不到对应的颜色。');
    }
    const pattern = {grid_data: rows.map(row => row.map(Number)), color_map: palette};
    if (data.bead_palette != null) {
        pattern.bead_palette = data.bead_palette;
        return identify(pattern, data.bead_codes);
    }
    return pattern;
}

export function colorCounts(pattern) {
    const counts = new Map();
    for (const row of pattern.grid_data) {
        for (const id of row) counts.set(id, (counts.get(id) || 0) + 1);
    }
    return counts;
}

export function blankPattern(width, height) {
    checkDimensions(width, height);
    return {
        grid_data: Array.from({length: height}, () => Array(width).fill(1)),
        color_map: {
            1: [255, 252, 241], 2: [34, 51, 86], 3: [74, 137, 197], 4: [135, 196, 213],
            5: [33, 136, 130], 6: [239, 121, 107], 7: [255, 199, 106], 8: [152, 119, 172]
        }
    };
}

// Coordinates are zero based. The saved diagonal index starts at the lower
// right. Generate only the requested row instead of materializing 250k objects.
export class Guide {
    constructor(pattern, saved = null) {
        this.rows = pattern.grid_data;
        this.width = this.rows[0].length;
        this.height = this.rows.length;
        this.size = this.width * this.height;
        this.mode = ['diagonal', 'rows', 'manual'].includes(saved?.mode)
            ? saved.mode : saved?.isDiagonalMode === false ? 'manual' : 'diagonal';
        this.done = new Set();
        this.undo = [];
        this.manual = [];
        this.step = 0;
        if (Array.isArray(saved?.completedSquares)) {
            for (const point of saved.completedSquares) {
                if (this.contains(point)) this.done.add(this.key(point));
            }
        }
        if (Array.isArray(saved?.completedRanges) && saved.width === this.width && saved.height === this.height) {
            let last = -1;
            for (const pair of saved.completedRanges) {
                if (!Array.isArray(pair)) continue;
                const [start, end] = pair;
                if (!Number.isInteger(start) || !Number.isInteger(end) || start <= last || start > end || end >= this.size) continue;
                for (let i = start; i <= end; i++) this.done.add(i);
                last = end;
            }
        }
        if (this.mode === 'manual') {
            const points = saved?.selection;
            if (Array.isArray(points) && points.length === 2 && points.every(p => this.contains(p))) {
                this.select(points[0], points[1]);
            }
        } else {
            const index = this.mode === 'rows' ? saved?.rowIndex : saved?.currentDiagonalIndex;
            if (Number.isInteger(index) && index >= 0 && index < this.total) this.step = index;
            else this.nextOpen(0);
        }
    }

    contains(point) {
        return point && Number.isInteger(point.row) && Number.isInteger(point.col) &&
            point.row >= 0 && point.row < this.height && point.col >= 0 && point.col < this.width;
    }

    key({row, col}) { return row * this.width + col; }
    point(key) { return {row: Math.floor(key / this.width), col: key % this.width}; }
    get total() { return this.mode === 'rows' ? this.height : this.width + this.height - 1; }

    lineAt({row, col}) {
        return this.mode === 'rows' ? this.height - 1 - row : this.total - 1 - row - col;
    }

    line(index = this.step) {
        if (this.mode === 'manual') return this.manual;
        if (this.mode === 'rows') {
            const row = this.height - 1 - index;
            return Array.from({length: this.width}, (_, col) => ({row, col: index % 2 ? col : this.width - 1 - col}));
        }
        const sum = this.total - 1 - index;
        const path = [];
        for (let row = Math.min(this.height - 1, sum); row >= Math.max(0, sum - this.width + 1); row--) {
            path.push({row, col: sum - row});
        }
        return path;
    }

    select(a, b) {
        if (this.contains(a) && this.contains(b)) this.manual = Algorithms.calculatePath(a, b);
    }

    // Do not change progress when moving the cursor or browsing a different row.
    nextOpen(start = this.step + 1) {
        if (this.mode === 'manual' || this.done.size === this.size) return;
        for (let n = 0; n < this.total; n++) {
            const index = (start + n) % this.total;
            if (this.line(index).some(p => !this.done.has(this.key(p)))) {
                this.step = index;
                return;
            }
        }
    }

    switchMode(mode) {
        this.mode = mode;
        this.step = 0;
        this.manual = [];
        this.nextOpen(0);
    }

    segments(path = this.line()) {
        const runs = [];
        for (const point of path) {
            const id = this.rows[point.row][point.col];
            if (runs.at(-1)?.id !== id) runs.push({id, cells: []});
            runs.at(-1).cells.push(point);
        }
        return runs;
    }

    change(keys, complete) {
        const changed = keys.filter(key => this.done.has(key) !== complete);
        if (!changed.length) return false;
        this.undo.push({changed, complete, mode: this.mode, step: this.step, manual: this.manual});
        if (this.undo.length > 60) this.undo.shift();
        for (const key of changed) {
            if (complete) this.done.add(key);
            else this.done.delete(key);
        }
        return true;
    }

    mark(path) {
        if (!path.length) return;
        const keys = path.map(point => this.key(point));
        const complete = keys.some(key => !this.done.has(key));
        if (!this.change(keys, complete) || !complete) return;
        if (this.line().every(p => this.done.has(this.key(p)))) {
            if (this.mode === 'manual') this.manual = [];
            else this.nextOpen();
        }
    }

    reset() {
        if (this.change([...this.done], false)) {
            this.step = 0;
            this.manual = [];
        }
    }

    undoMark() {
        const previous = this.undo.pop();
        if (!previous) return;
        for (const key of previous.changed) {
            if (previous.complete) this.done.delete(key);
            else this.done.add(key);
        }
        this.mode = previous.mode;
        this.step = previous.step;
        this.manual = previous.manual;
    }

    progress() {
        return {completed: this.done.size, total: this.size};
    }

    serialize() {
        const result = {
            width: this.width, height: this.height, mode: this.mode,
            currentDiagonalIndex: this.mode === 'diagonal' ? this.step : -1,
            isDiagonalMode: this.mode === 'diagonal', isConfirmedCompleted: this.done.size === this.size,
            rowIndex: this.mode === 'rows' ? this.step : 0,
            selection: this.manual.length ? [this.manual[0], this.manual.at(-1)] : []
        };
        if (this.done.size <= 25000) {
            result.completedSquares = Array.from(this.done, key => this.point(key));
        } else {
            // A 500 × 500 chart can otherwise exceed localStorage with a single project.
            const ranges = [];
            for (let key = 0; key < this.size; key++) {
                if (!this.done.has(key)) continue;
                const last = ranges.at(-1);
                if (last && last[1] + 1 === key) last[1] = key;
                else ranges.push([key, key]);
            }
            result.completedRanges = ranges;
        }
        return result;
    }
}

// Boards are numbered from 1 in reading order. The same mapping drives the
// screen and printouts. Zero denotes the full grid, regardless of board size.
export function boardArea(width, height, board, panel, mirror = false) {
    const across = board ? Math.ceil(width / board) : 1;
    const down = board ? Math.ceil(height / board) : 1;
    if (!Number.isInteger(panel) || panel < 1 || panel > across * down || !board) {
        return {panel: 0, across, down, left: 0, top: 0, x: 0, width, height};
    }
    const x = (panel - 1) % across * board;
    const top = Math.floor((panel - 1) / across) * board;
    const cols = Math.min(board, width - x);
    return {panel, across, down, x, top, left: mirror ? width - x - cols : x,
        width: cols, height: Math.min(board, height - top)};
}

export class BeadGuide extends Guide {
    constructor(pattern, saved) {
        super(pattern, saved);
        this.pattern = pattern;
        this.empty = emptyId(pattern);
        this.fullCounts = colorCounts(pattern);
        this.blank = this.canOmit(saved?.blank) ? saved.blank : null;
        this.isolate = saved?.isolate === true;
        this.color = saved?.color;
        this.configure(saved?.board, saved?.panel, saved?.mirror);
    }

    canOmit(id) {
        return this.fullCounts.size - Number(this.fullCounts.has(this.empty)) > 1 &&
            id !== this.empty && this.fullCounts.has(id);
    }

    excluded(id) { return id === this.empty || id === this.blank; }

    configure(board, panel, mirror) {
        this.board = [0, 29, 32, 50].includes(board) ? board : 29;
        this.mirror = Boolean(mirror);
        const area = boardArea(this.width, this.height, this.board, panel, this.mirror);
        this.area = area;
        // Screen coordinates are local to the selected board. Progress is
        // always stored once, in the original unmirrored grid.
        this.face = area.panel ? {
            ...this.pattern,
            grid_data: this.rows.slice(area.top, area.top + area.height)
                .map(row => row.slice(area.left, area.left + area.width))
        } : this.pattern;
        this.counts = area.panel ? colorCounts(this.face) : new Map(this.fullCounts);
        this.counts.delete(this.blank);
        this.counts.delete(this.empty);
        this.blankDone = 0;
        if (this.blank !== null || this.empty !== null) {
            for (const key of this.done) if (this.excluded(this.idAt(key))) this.blankDone++;
        }
        this.order = [...this.counts.keys()].sort((a, b) => a - b);
        this.pending = new Map(this.counts);
        for (const key of this.visibleDone()) {
            const id = this.face.grid_data[Math.floor(key / area.width)][key % area.width];
            if (!this.excluded(id)) this.pending.set(id, this.pending.get(id) - 1);
        }
        if (!this.counts.has(this.color)) this.color = this.order.find(id => this.pending.get(id)) ?? this.order[0];
    }

    // Leaving out a background color is reversible, even after progress was
    // recorded. Excluded stitches remain in the underlying grid and JSON.
    omit(id) {
        this.blank = this.canOmit(id) ? id : null;
        this.configure(this.board, this.area.panel, this.mirror);
    }

    progress() {
        const omitted = (this.fullCounts.get(this.blank) || 0) + (this.fullCounts.get(this.empty) || 0);
        return {completed: this.done.size - this.blankDone, total: this.size - omitted};
    }

    globalKey({row, col}) {
        return (row + this.area.top) * this.width + col + this.area.left;
    }

    visibleDone() {
        const {panel, width, height, top, left} = this.area;
        if (!panel) return this.done;
        const done = new Set();
        for (let r = 0; r < height; r++) for (let c = 0; c < width; c++) {
            if (this.done.has((r + top) * this.width + c + left)) done.add(r * width + c);
        }
        return done;
    }

    idAt(key) {
        return this.rows[Math.floor(key / this.width)][key % this.width];
    }

    change(keys, complete) {
        if (!super.change(keys, complete)) return false;
        const action = this.undo.at(-1);
        Object.assign(action, {color: this.color, panel: this.area.panel, board: this.board, mirror: this.mirror});
        const {left, top, width, height} = this.area;
        for (const key of action.changed) {
            // Reset may also remove cells outside the active board.
            const id = this.idAt(key);
            if (this.excluded(id)) {
                this.blankDone += complete ? 1 : -1;
                continue;
            }
            const row = Math.floor(key / this.width), col = key % this.width;
            if (row < top || row >= top + height || col < left || col >= left + width) continue;
            this.pending.set(id, this.pending.get(id) + (complete ? -1 : 1));
        }
        return true;
    }

    markColor() {
        const keys = [];
        const {left, top, width, height} = this.area;
        for (let r = top; r < top + height; r++) for (let c = left; c < left + width; c++) {
            if (this.rows[r][c] === this.color) keys.push(r * this.width + c);
        }
        const add = this.pending.get(this.color) > 0;
        if (!this.change(keys, add) || !add) return;
        const i = this.order.indexOf(this.color);
        const next = this.order.slice(i + 1).concat(this.order.slice(0, i)).find(id => this.pending.get(id));
        if (next !== undefined) this.color = next;
    }

    undoMark() {
        const last = this.undo.at(-1);
        if (!last) return;
        super.undoMark();
        this.color = last.color;
        this.configure(last.board, last.panel, last.mirror);
    }

    serialize() {
        return {...super.serialize(), ...this.progress(), blank: this.blank,
            color: this.color, board: this.board, panel: this.area.panel,
            isolate: this.isolate, mirror: this.mirror};
    }
}
