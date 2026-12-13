import { Storage } from './utils/Storage.js';
import { Helpers } from './utils/Helpers.js';
import { readPattern } from './pattern.js';

const patternFolder = new URL('../../data/json/', import.meta.url);
export const progressKey = (name, craft) => (craft === 'beads' ? 'pixelknit_beads_' : 'weavingProgressState_') + name;
export const backupKey = (name, craft) => 'pixelknit_backup_' + craft + '_' + name;

export function readJSON(key, fallback = null) {
    try { return JSON.parse(localStorage.getItem(key)) ?? fallback; }
    catch { return fallback; }
}

export function writeJSON(key, value) {
    try {
        localStorage.setItem(key, JSON.stringify(value));
        return true;
    } catch { return false; }
}

async function fetchJSON(file) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 8000);
    try {
        const response = await fetch(new URL(file, patternFolder), {
            cache: 'no-cache', signal: controller.signal
        });
        if (!response.ok) throw new Error('未找到图样文件。');
        return await response.json();
    } finally {
        clearTimeout(timeout);
    }
}

function userEntries() {
    const entries = Storage.loadUserMapsList();
    if (!Array.isArray(entries)) throw new Error('图样库数据异常。');
    return entries;
}

function entryTitle(name) {
    return typeof name === 'string' && name.trim() ? name.trim() : '未命名图样';
}

export class Library {
    constructor() {
        this.cache = new Map();
        this.examples = [];
        this.users = [];
        this.listError = false;
        this.unavailable = false;
    }

    get items() {
        return [...this.users, ...this.examples];
    }

    async start() {
        try {
            const {maps} = await fetchJSON('maps_list.json');
            if (!Array.isArray(maps) || !maps.length) throw new Error('示例目录为空。');
            this.examples = maps.map(m => ({...m, type: 'example'}));
        } catch {
            this.listError = true;
            this.examples = [{name: 'pixel_map_data', file: 'pixel_map_data.json', displayName: '像素地图 1', type: 'example'}];
        }
        this.refreshUsers();
        const requested = new URLSearchParams(location.search).get('pattern');
        const last = readJSON('pixelknit_recent');
        const selected = this.examples.find(m => m.name === requested);
        const previous = this.items.find(m => m.name === last);
        const existing = this.examples.find(m => readJSON(progressKey(m.name, 'knit'))?.completedSquares?.length);
        const first = selected || previous || existing || this.examples.find(m => m.preview) || this.items[0];
        if (selected) this.examples = [selected, ...this.examples.filter(m => m !== selected)];
        return first;
    }

    refreshUsers() {
        try {
            this.users = userEntries().filter(item => typeof item?.name === 'string' && item.name.length)
                .map(item => ({...item, displayName: entryTitle(item.displayName || item.name), type: 'user'}));
            this.unavailable = false;
        } catch {
            this.unavailable = true;
        }
    }

    load(item) {
        const key = item.type + ':' + item.name;
        if (!this.cache.has(key)) {
            const pending = Promise.resolve()
                .then(() => item.type === 'user' ? Storage.loadMapData(item.name) : fetchJSON(item.file))
                .then(readPattern).catch(error => {
                    this.cache.delete(key);
                    throw error;
                });
            this.cache.set(key, pending);
        }
        return this.cache.get(key);
    }

    // Commit the grid before adding it to the index. Restore any old values if
    // the browser rejects part of the write (e.g. after reaching its quota).
    save(title, pattern, original, progress) {
        const users = userEntries();
        const existing = original ? users.findIndex(item => item.name === original.name) : -1;
        if (original && existing < 0) throw new Error('图样已在其他页面移除，请另存为副本。');
        let name = original?.name;
        if (!name) {
            let id = 1;
            const occupied = new Set([...users, ...this.examples].map(m => m.name));
            do {
                name = Helpers.generateMapId(id++);
            } while (occupied.has(name) || localStorage.getItem('pixelMap_' + name) ||
                ['knit','beads'].some(craft => localStorage.getItem(progressKey(name,craft)) || localStorage.getItem(backupKey(name,craft))));
        }
        const next = {name, file: name + '.json', displayName: entryTitle(title)};
        if (original) users[existing] = {...users[existing], ...next};
        else users.unshift(next);
        const entries = [['pixelMap_' + name, pattern]];
        if (progress) {
            for (const craft of ['knit','beads']) {
                if (progress[craft]) entries.push([progressKey(name, craft), progress[craft]]);
            }
        }
        entries.push(['userMapsList', users]);
        const previous = [];
        try {
            for (const [key, data] of entries) {
                const oldValue = localStorage.getItem(key);
                localStorage.setItem(key, JSON.stringify(data));
                previous.push([key, oldValue]);
            }
        } catch (error) {
            for (const [key, value] of previous.reverse()) {
                if (value == null) localStorage.removeItem(key);
                else localStorage.setItem(key, value);
            }
            throw error;
        }
        this.cache.delete('user:' + name);
        this.refreshUsers();
        return this.users.find(item => item.name === name);
    }

    remove(item) {
        if (item.type !== 'user') return;
        const entries = userEntries().filter(m => m.name !== item.name);
        Storage.saveUserMapsList(entries);
        Storage.deleteMapData(item.name);
        for (const craft of ['knit','beads']) {
            localStorage.removeItem(progressKey(item.name, craft));
            localStorage.removeItem(backupKey(item.name, craft));
        }
        this.cache.delete('user:' + item.name);
        this.refreshUsers();
    }
}
