import { raster } from './raster.js';
import { hex, ink } from './pattern.js';
import { codeFor, emptyId } from './mard.js';

const byId = id => document.getElementById(id);
const clamp = (n, low, high) => Math.max(low, Math.min(high, n));

export class Chart {
    constructor(actions) {
        this.actions = actions;
        this.canvas = byId('main-grid-canvas');
        this.ctx = this.canvas.getContext('2d');
        this.stage = byId('viewport');
        this.lens = byId('magnifier');
        this.info = byId('cell-info');
        this.base = document.createElement('canvas');
        this.layer = document.createElement('canvas');
        this.zoom = 1;
        this.offset = {x: 0, y: 0};
        this.pointers = new Map();
        this.grid = true;
        this.pan = false;
        this.magnify = false;
        this.view = {};
        this.bind();
        this.observer = new ResizeObserver(() => this.request());
        this.observer.observe(this.stage);
    }

    setPattern(pattern, reset = true) {
        this.pattern = pattern;
        this.rows = pattern.grid_data.length;
        this.empty = emptyId(pattern);
        this.inks = null;
        this.cols = pattern.grid_data[0].length;
        raster(this.base, pattern);
        if (reset) {
            this.cursor = null;
            this.info.textContent = '';
            this.setPan(false);
            this.fit();
        }
        this.layerDirty = true;
        this.request();
    }

    update(view) {
        // Moving the row marker or lens does not change the underlying bitmap.
        this.layerDirty ||= view.filter !== this.view.filter || view.blank !== this.view.blank ||
            view.done !== this.view.done || this.doneCount !== view.done?.size;
        this.doneCount = view.done?.size;
        this.view = view;
        this.stage.classList.toggle('drawing', view.draw && !this.pan);
        this.request();
    }

    request() {
        if (this.frame) return;
        this.frame = requestAnimationFrame(() => {
            this.frame = 0;
            if (this.pattern && this.canvas.clientWidth) this.draw();
        });
    }

    prepareLayer() {
        const {done, filter} = this.view;
        const ctx = this.layer.getContext('2d');
        this.layer.width = this.cols;
        this.layer.height = this.rows;
        ctx.drawImage(this.base, 0, 0);
        if (filter != null) {
            const bg = this.pattern.color_map[filter];
            const dark = bg[0] + bg[1] * 2 + bg[2] > 590;
            ctx.fillStyle = dark ? 'rgba(30,54,79,.9)' : 'rgba(239,246,251,.92)';
            for (let row = 0; row < this.rows; row++) {
                for (let col = 0; col < this.cols; col++) {
                    if (this.pattern.grid_data[row][col] !== filter) ctx.fillRect(col, row, 1, 1);
                }
            }
        }
        if (done?.size) {
            ctx.fillStyle = 'rgba(239,247,255,.62)';
            for (const key of done) ctx.fillRect(key % this.cols, Math.floor(key / this.cols), 1, 1);
        }
        if (this.view.blank != null) {
            for (let r = 0; r < this.rows; r++) for (let c = 0; c < this.cols; c++) {
                if (this.pattern.grid_data[r][c] === this.view.blank) ctx.clearRect(c, r, 1, 1);
            }
        }
        this.layerDirty = false;
    }

    visualCol(col) { return this.view.mirror ? this.cols - 1 - col : col; }

    draw() {
        const ctx = this.ctx;
        const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
        const dpr = Math.min(devicePixelRatio || 1, 3);
        const width = Math.round(w * dpr), height = Math.round(h * dpr);
        if (width !== this.canvas.width || height !== this.canvas.height) {
            this.canvas.width = width;
            this.canvas.height = height;
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);
        const left = w < 480 ? 26 : 34, top = 25;
        const areaW = w - left - 12, areaH = h - top - 13;
        const fit = Math.min(areaW / this.cols, areaH / this.rows);
        this.maxZoom = Math.max(2, Math.min(100, 48 / fit));
        this.zoom = Math.min(this.zoom, this.maxZoom);
        const pitch = fit * this.zoom;
        const sheetW = this.cols * pitch, sheetH = this.rows * pitch;
        const rangeX = Math.max(0, (sheetW - areaW) / 2), rangeY = Math.max(0, (sheetH - areaH) / 2);
        this.offset.x = clamp(this.offset.x, -rangeX, rangeX);
        this.offset.y = clamp(this.offset.y, -rangeY, rangeY);
        const x = left + (areaW - sheetW) / 2 + this.offset.x;
        const y = top + (areaH - sheetH) / 2 + this.offset.y;
        this.metrics = {w, h, left, top, areaW, areaH, x, y, pitch};
        const x0 = Math.max(0, Math.floor((left - x) / pitch)), x1 = Math.min(this.cols, Math.ceil((left + areaW - x) / pitch));
        const y0 = Math.max(0, Math.floor((top - y) / pitch)), y1 = Math.min(this.rows, Math.ceil((top + areaH - y) / pitch));
        if (this.layerDirty) this.prepareLayer();
        ctx.save();
        ctx.beginPath();
        ctx.rect(left - 2, top - 2, areaW + 4, areaH + 4);
        ctx.clip();
        ctx.imageSmoothingEnabled = false;
        ctx.save();
        if (this.view.mirror) {
            ctx.translate(x + sheetW, y);
            ctx.scale(-1, 1);
        } else ctx.translate(x, y);
        ctx.drawImage(this.layer, 0, 0, sheetW, sheetH);
        ctx.restore();

        const snap = n => (Math.floor(n * dpr) + .5) / dpr;
        const lines = (interval, stroke, size, dash = []) => {
            ctx.beginPath();
            for (let i = x0; i <= x1; i++) {
                if (i % interval) continue;
                const px = snap(x + pitch * i);
                ctx.moveTo(px, y);
                ctx.lineTo(px, y + sheetH);
            }
            for (let i = y0; i <= y1; i++) {
                if (i % interval) continue;
                const py = snap(y + pitch * i);
                ctx.moveTo(x, py);
                ctx.lineTo(x + sheetW, py);
            }
            ctx.strokeStyle = stroke;
            ctx.lineWidth = size;
            ctx.setLineDash(dash);
            ctx.stroke();
            ctx.setLineDash([]);
        };
        if (this.grid) {
            if (pitch >= 3.5) lines(1, 'rgba(250,253,255,.26)', 1 / dpr);
            if (pitch >= 5.5) lines(1, 'rgba(21,48,78,.16)', .65);
            if (pitch >= 2) lines(10, 'rgba(19,46,77,.26)', 1);
        }
        const showNumbers = this.grid && pitch >= 16;
        if (this.view.bead) {
            if (pitch >= 5 && !showNumbers) {
                ctx.fillStyle = 'rgba(246,250,255,.78)';
                ctx.beginPath();
                for (let r = y0; r < y1; r++) for (let c = x0; c < x1; c++) {
                    const id = this.pattern.grid_data[r][this.visualCol(c)];
                    if (id === this.view.blank || id === this.empty) continue;
                    const cx = x + (c + .5) * pitch, cy = y + (r + .5) * pitch;
                    ctx.moveTo(cx + pitch * .17, cy);
                    ctx.arc(cx, cy, pitch * .17, 0, Math.PI * 2);
                }
                ctx.fill();
            }
            if (this.view.board) {
                lines(this.view.board, '#fff', 3);
                lines(this.view.board, '#10526f', 1.6, [5, 4]);
            }
        }
        if (showNumbers) {
            this.inks ||= Object.fromEntries(Object.entries(this.pattern.color_map).map(([id, rgb]) => [id, ink(rgb)]));
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.font = '600 ' + Math.min(16, pitch * .48) + 'px Inter, system-ui, sans-serif';
            for (let r = y0; r < y1; r++) for (let c = x0; c < x1; c++) {
                const col = this.visualCol(c), id = this.pattern.grid_data[r][col];
                if (id === this.view.blank || (this.view.useCodes && id === this.empty) ||
                    this.view.done?.has(r * this.cols + col)) continue;
                if (this.view.filter != null && id !== this.view.filter) continue;
                ctx.fillStyle = this.inks[id];
                ctx.fillText(this.view.useCodes ? codeFor(this.pattern, id) : id,
                    x + (c + .5) * pitch, y + (r + .5) * pitch, pitch - 3);
            }
        }
        if (pitch >= 9 && this.view.done?.size) {
            ctx.beginPath();
            for (let r = y0; r < y1; r++) for (let c = x0; c < x1; c++) {
                if (this.pattern.grid_data[r][this.visualCol(c)] === this.view.blank ||
                    !this.view.done.has(r * this.cols + this.visualCol(c))) continue;
                ctx.moveTo(x + (c + .24) * pitch, y + (r + .52) * pitch);
                ctx.lineTo(x + (c + .45) * pitch, y + (r + .72) * pitch);
                ctx.lineTo(x + (c + .78) * pitch, y + (r + .29) * pitch);
            }
            ctx.strokeStyle = '#23465e';
            ctx.lineWidth = Math.min(2.5, pitch * .12);
            ctx.stroke();
        }
        this.outline(this.view.path, this.view.active?.length ? '#b8ecff' : '#ffce65');
        this.outline(this.view.active, '#ffad38');
        if (this.cursor) this.outline([this.cursor], '#36eeff');
        ctx.restore();

        if (this.grid || this.view.board) {
            ctx.font = '11px "Segoe UI", sans-serif';
            ctx.fillStyle = '#405f7c';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            const interval = [1, 2, 5, 10, 20, 25, 50, 100].find(n => n * pitch >= 30) || 100;
            const offsetX = this.view.area?.x || 0;
            const offsetY = this.view.area?.top || 0;
            for (let c = x0; c < x1; c++) {
                if (c && (offsetX + c + 1) % interval) continue;
                const px = x + (c + .5) * pitch;
                if (px >= left && px <= left + areaW) ctx.fillText(offsetX + c + 1, px, Math.max(y, top) - 12);
            }
            ctx.textAlign = 'right';
            for (let r = y0; r < y1; r++) {
                if (r && (offsetY + r + 1) % interval) continue;
                const py = y + (r + .5) * pitch;
                if (py >= top && py <= top + areaH) ctx.fillText(offsetY + r + 1, Math.max(x, left) - 7, py);
            }
        }
        byId('fit-chart').textContent = Math.round(this.zoom * 100) + '%';
        byId('zoom-out').disabled = this.zoom <= 1;
        byId('zoom-in').disabled = this.zoom >= this.maxZoom;
        this.stage.classList.toggle('panning', this.pan || (!this.view.draw && this.zoom > 1));
    }

    outline(path, color) {
        if (!path?.length) return;
        const {x, y, pitch} = this.metrics;
        const ctx = this.ctx;
        const size = Math.max(pitch, 3.5);
        ctx.beginPath();
        for (const {row, col} of path) {
            ctx.rect(x + (this.visualCol(col) + .5) * pitch - size / 2,
                y + (row + .5) * pitch - size / 2, size, size);
        }
        ctx.strokeStyle = '#11283d';
        ctx.lineWidth = pitch > 7 ? 3.5 : 2.5;
        ctx.stroke();
        ctx.strokeStyle = color;
        ctx.lineWidth = pitch > 7 ? 2 : 1.4;
        ctx.stroke();
    }

    fit() {
        this.zoom = 1;
        this.offset = {x: 0, y: 0};
        this.hideLens();
        this.request();
    }

    zoomAt(factor, anchor) {
        if (!this.metrics) return;
        const {x, y, pitch, left, top, areaW, areaH} = this.metrics;
        const focus = anchor || {x: left + areaW / 2, y: top + areaH / 2};
        const next = clamp(this.zoom * factor, 1, this.maxZoom);
        const ratio = next / this.zoom;
        this.offset.x += (focus.x - x - this.cols * pitch / 2) * (1 - ratio);
        this.offset.y += (focus.y - y - this.rows * pitch / 2) * (1 - ratio);
        this.zoom = next;
        this.hideLens();
        this.request();
    }

    setPan(on) {
        this.pan = on;
        byId('pan-chart').setAttribute('aria-pressed', String(on));
        this.stage.classList.toggle('drawing', !on && this.view.draw);
        this.request();
    }

    position(event) {
        const rect = this.canvas.getBoundingClientRect();
        return {x: event.clientX - rect.left, y: event.clientY - rect.top};
    }

    cell(at) {
        if (!this.metrics) return null;
        const {x, y, pitch, left, top, areaW, areaH} = this.metrics;
        if (at.x < left || at.y < top || at.x >= left + areaW || at.y >= top + areaH) return null;
        const row = Math.floor((at.y - y) / pitch), col = Math.floor((at.x - x) / pitch);
        if (row < 0 || col < 0 || row >= this.rows || col >= this.cols) return null;
        return {row, col: this.visualCol(col)};
    }

    hideLens() {
        this.lens.hidden = true;
        this.info.textContent = '';
    }

    inspect(point, at) {
        if (!point) return this.hideLens();
        const {row, col} = point;
        const id = this.pattern.grid_data[row][col];
        const rowNumber = (this.view.area?.top || 0) + row + 1;
        const colNumber = (this.view.area?.x || 0) + this.visualCol(col) + 1;
        const omitted = id === this.view.blank || (this.view.useCodes && id === this.empty);
        const label = rowNumber + ' 行 ' + colNumber + ' 列' +
            (omitted ? '' : ' · ' + (this.view.useCodes ? codeFor(this.pattern, id) : id) + ' 号');
        const rgb = this.pattern.color_map[id];
        const done = this.view.done?.has(row * this.cols + col);
        this.info.textContent = label + (omitted ? ' · 留空' : done ? ' · 已完成' : '');
        this.info.title = hex(rgb) + ' · RGB(' + rgb.join(', ') + ')';
        if (!this.magnify || !at) return;
        const canvas = this.lens.querySelector('canvas');
        const ctx = canvas.getContext('2d');
        ctx.fillStyle = '#e4ecf6';
        ctx.fillRect(0, 0, 320, 320);
        ctx.imageSmoothingEnabled = false;
        ctx.save();
        ctx.translate(160, 160);
        const tile = 36;
        if (this.view.mirror) ctx.scale(-1, 1);
        ctx.drawImage(this.base, -(col + .5) * tile, -(row + .5) * tile, this.cols * tile, this.rows * tile);
        ctx.restore();
        ctx.lineWidth = 6;
        ctx.strokeStyle = '#132738';
        ctx.strokeRect(142, 142, 36, 36);
        ctx.lineWidth = 3;
        ctx.strokeStyle = '#ffcf68';
        ctx.strokeRect(142, 142, 36, 36);
        this.lens.querySelector('span').textContent = label + ' · ' + (omitted ? '留空' : hex(rgb));
        this.lens.hidden = false;
        this.lens.classList.toggle('left', at.x > this.metrics.w / 2);
    }

    bind() {
        byId('zoom-in').onclick = () => this.zoomAt(1.5);
        byId('zoom-out').onclick = () => this.zoomAt(1 / 1.5);
        byId('fit-chart').onclick = () => { this.fit(); this.setPan(false); };
        byId('pan-chart').onclick = () => this.setPan(!this.pan);
        byId('toggle-grid').onclick = event => {
            this.grid = !this.grid;
            event.currentTarget.setAttribute('aria-pressed', String(this.grid));
            this.request();
        };
        byId('toggle-lens').onclick = event => {
            this.magnify = !this.magnify;
            event.currentTarget.setAttribute('aria-pressed', String(this.magnify));
            if (!this.magnify) this.hideLens();
        };
        this.canvas.addEventListener('wheel', event => {
            if (!event.ctrlKey && !event.metaKey) return;
            event.preventDefault();
            this.zoomAt(Math.exp(-event.deltaY * .0025), this.position(event));
        }, {passive: false});
        this.canvas.addEventListener('pointerdown', event => {
            if (!this.metrics || event.button !== 0) return;
            this.canvas.setPointerCapture(event.pointerId);
            const at = this.position(event);
            this.pointers.set(event.pointerId, at);
            this.cursor = null;
            if (this.pointers.size > 1) {
                this.cancelStroke();
                this.hideLens();
                this.pinch = this.span();
                return;
            }
            const p = this.cell(at);
            const pan = this.pan || (!this.view.draw && this.zoom > 1);
            this.gesture = {at, offset: {...this.offset}, p, pan, moved: false};
            if (!pan && p) this.actions.start(p);
            this.inspect(p, at);
        });
        this.canvas.addEventListener('pointermove', event => {
            if (!this.metrics) return;
            const at = this.position(event);
            const p = this.cell(at);
            if (!this.pointers.has(event.pointerId)) {
                if (event.pointerType === 'mouse') this.inspect(p, at);
                return;
            }
            this.pointers.set(event.pointerId, at);
            if (this.pointers.size > 1) {
                const span = this.span();
                if (this.pinch.distance > 0) this.zoomAt(span.distance / this.pinch.distance, span);
                this.offset.x += span.x - this.pinch.x;
                this.offset.y += span.y - this.pinch.y;
                this.pinch = span;
                return;
            }
            const g = this.gesture;
            if (!g) return;
            const dx = at.x - g.at.x, dy = at.y - g.at.y;
            if (Math.hypot(dx, dy) > 4) g.moved = true;
            if (g.pan && g.moved) {
                this.offset.x = g.offset.x + dx;
                this.offset.y = g.offset.y + dy;
                this.request();
                return;
            }
            this.inspect(p, at);
            if (p && g.p && !g.pan && (p.row !== g.p.row || p.col !== g.p.col)) {
                this.actions.move(p);
                g.p = p;
            }
        });
        const release = event => {
            if (!this.pointers.delete(event.pointerId)) return;
            const g = this.gesture;
            this.gesture = null;
            if (event.pointerType !== 'mouse') this.hideLens();
            if (!g?.p) return;
            if (g.pan) {
                if (event.type === 'pointerup' && !g.moved && !this.pan) {
                    this.actions.start(g.p);
                    this.actions.finish(true);
                }
                return;
            }
            const point = this.cell(this.position(event));
            if (event.type === 'pointerup' && point &&
                (point.row !== g.p.row || point.col !== g.p.col)) this.actions.move(point);
            this.actions.finish(event.type === 'pointerup');
        };
        for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
            this.canvas.addEventListener(type, release);
        }
        this.canvas.addEventListener('pointerleave', () => this.hideLens());
        this.canvas.addEventListener('blur', () => {
            this.cursor = null;
            this.hideLens();
            this.request();
        });
        this.canvas.addEventListener('keydown', event => {
            if (!this.metrics || event.altKey || event.ctrlKey || event.metaKey) return;
            const p = this.cursor || this.view.path?.[0] || {row: 0, col: this.visualCol(0)};
            const sign = this.view.mirror ? -1 : 1;
            const delta = {ArrowLeft: [0, -sign], ArrowRight: [0, sign], ArrowDown: [1, 0], ArrowUp: [-1, 0]}[event.key];
            if (delta) {
                this.cursor = {row: clamp(p.row + delta[0], 0, this.rows - 1), col: clamp(p.col + delta[1], 0, this.cols - 1)};
            } else if (event.key === ' ' || event.key === 'Enter') {
                this.cursor = p;
                this.actions.start(p);
                this.actions.finish(true);
            } else return;
            event.preventDefault();
            this.inspect(this.cursor);
            this.reveal(this.cursor);
        });
    }

    span() {
        const [a, b] = this.pointers.values();
        return {distance: Math.hypot(b.x - a.x, b.y - a.y), x: (a.x + b.x) / 2, y: (a.y + b.y) / 2};
    }

    cancelStroke() {
        if (this.gesture?.p && !this.gesture.pan) this.actions.finish(false);
        this.gesture = null;
    }

    reveal(point) {
        if (!point || !this.metrics) return;
        const {x, y, pitch, areaW, areaH, left, top} = this.metrics;
        const cx = x + (this.visualCol(point.col) + .5) * pitch;
        const cy = y + (point.row + .5) * pitch;
        if (cx < left + pitch / 2 || cx > left + areaW - pitch / 2) this.offset.x += left + areaW / 2 - cx;
        if (cy < top + pitch / 2 || cy > top + areaH - pitch / 2) this.offset.y += top + areaH / 2 - cy;
        this.request();
    }
}
