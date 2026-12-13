import { Algorithms } from './utils/Algorithms.js';
import { History } from './utils/History.js';
import { checkDimensions, hex } from './pattern.js';

export class Editor {
    constructor({pattern, title, original = null, progress = null, fresh = false}) {
        this.pattern = structuredClone(pattern);
        this.title = title;
        this.original = original;
        this.progress = progress;
        this.fresh = fresh;
        this.color = fresh && pattern.color_map[2] ? 2 : Number(Object.keys(pattern.color_map)[0]);
        this.tool = 'pen';
        this.history = new History(51);
        this.commit();
        this.initial = this.history.getCurrent();
    }

    get dirty() { return this.fresh || this.initial !== this.history.getCurrent(); }

    commit() {
        this.history.add(this.pattern.grid_data, this.pattern.color_map);
    }

    restore(record) {
        if (!record) return;
        this.pattern = {grid_data: structuredClone(record.gridData), color_map: structuredClone(record.colorMap)};
        if (!this.pattern.color_map[this.color]) this.color = Number(Object.keys(this.pattern.color_map)[0]);
    }

    undo() { this.restore(this.history.undo()); }
    redo() { this.restore(this.history.redo()); }

    start(p) {
        const previous = this.pattern.grid_data[p.row][p.col];
        this.last = p;
        this.changed = false;
        this.previousColor = this.color;
        this.picking = this.tool === 'pick';
        if (this.picking) {
            this.color = previous;
        } else if (this.tool === 'fill') {
            if (previous !== this.color) this.flood(p, previous);
        } else this.move(p);
    }

    move(point) {
        if (this.tool !== 'pen' || !this.last || this.picking) return;
        // Pointer events can skip over multiple cells when drawing quickly.
        for (const {row, col} of Algorithms.calculatePath(this.last, point)) {
            if (this.pattern.grid_data[row][col] === this.color) continue;
            this.pattern.grid_data[row][col] = this.color;
            this.changed = true;
        }
        this.last = point;
    }

    finish(accept) {
        if (accept && this.picking) this.tool = 'pen';
        if (!accept && this.picking) this.color = this.previousColor;
        if (this.changed) {
            if (accept) this.commit();
            else this.restore(this.history.getCurrent());
        }
        this.changed = false;
        this.last = null;
    }

    flood({row, col}, previous) {
        const rows = this.pattern.grid_data;
        const w = rows[0].length;
        const todo = [row * w + col];
        rows[row][col] = this.color;
        const add = (r, c) => {
            if (rows[r]?.[c] !== previous) return;
            rows[r][c] = this.color;
            todo.push(r * w + c);
        };
        while (todo.length) {
            const key = todo.pop(), r = Math.floor(key / w), c = key % w;
            add(r, c - 1);
            add(r, c + 1);
            add(r - 1, c);
            add(r + 1, c);
        }
        this.changed = true;
    }

    // Empty cells still need a real yarn / bead color in an exported grid.
    colorId(rgb) {
        const map = this.pattern.color_map;
        const match = Object.keys(map).find(id => hex(map[id]) === hex(rgb));
        if (match !== undefined) return Number(match);
        let id = 1;
        while (map[id]) id++;
        map[id] = rgb;
        return id;
    }

    add(rgb) {
        const before = Object.keys(this.pattern.color_map).length;
        this.color = this.colorId(rgb);
        if (Object.keys(this.pattern.color_map).length > before) this.commit();
        this.tool = 'pen';
    }

    replace(rgb) {
        const {color_map, grid_data} = this.pattern;
        if (hex(color_map[this.color]) === hex(rgb)) return;
        const duplicate = Object.keys(color_map).find(id => hex(color_map[id]) === hex(rgb));
        if (duplicate !== undefined) {
            for (const row of grid_data) {
                for (let i = 0; i < row.length; i++) if (row[i] === this.color) row[i] = Number(duplicate);
            }
            delete color_map[this.color];
            this.color = Number(duplicate);
        } else color_map[this.color] = rgb;
        this.commit();
    }

    resize(width, height, clear = false) {
        checkDimensions(width, height);
        const rows = this.pattern.grid_data;
        if (!clear && width === rows[0].length && height === rows.length) return;
        const blank = clear || width > rows[0].length || height > rows.length
            ? this.colorId([255, 255, 255]) : null;
        this.pattern.grid_data = Array.from({length: height}, (_, r) =>
            Array.from({length: width}, (_, c) => clear ? blank : rows[r]?.[c] ?? blank));
        this.commit();
    }
}
