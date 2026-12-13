// npm run test:browser; requires a running Jekyll preview and Playwright Chromium.
// Every unique article is checked, not just the first three anchor elements.
import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { chromium } from 'playwright';
import { uniquePostPaths, validatePageState } from './browser-checks.mjs';

const BASE = (process.env.BASE_URL || 'http://127.0.0.1:4000').replace(/\/$/, '');
const OUT = new URL('../_site-verify/', import.meta.url);
const PAGES = ['/', '/blog/', '/resume/', '/showcase/', '/apps/', '/privacy/'];

async function settleArticle(page) {
    await page.waitForFunction(() => [...document.querySelectorAll('.mermaid-container')]
        .every(container => container.querySelector('svg, .mermaid-error')));
    await page.waitForFunction(() => Boolean(window.MathJax?.startup?.promise));
    await page.evaluate(() => window.MathJax.startup.promise);
    await page.waitForFunction(() => {
        const headings = document.querySelectorAll('.post-content h1, .post-content h2, .post-content h3, .post-content h4, .post-content h5, .post-content h6');
        return headings.length === 0 || document.querySelectorAll('#blogToc a').length > 0;
    });
}

async function readState(page) {
    return page.evaluate(() => ({
        main: Boolean(document.querySelector('.main-content')),
        resumeNavLinks: [...document.querySelectorAll('.top-nav a[href]')]
            .filter(link => /\/resume(?:\.html)?\/?$/.test(new URL(link.href).pathname))
            .map(link => link.href),
        post: Boolean(document.querySelector('.post-content')),
        headings: document.querySelectorAll('.post-content h1, .post-content h2, .post-content h3, .post-content h4, .post-content h5, .post-content h6').length,
        tocLinks: document.querySelectorAll('#blogToc a').length,
        mermaidContainers: document.querySelectorAll('.mermaid-container').length,
        mermaidSvg: document.querySelectorAll('.mermaid-container svg').length,
        mermaidErrors: document.querySelectorAll('.mermaid-error').length,
        unprocessedMermaid: document.querySelectorAll('pre code.language-mermaid').length,
        mathReady: Boolean(window.MathJax?.startup?.document),
        math: document.querySelectorAll('mjx-container').length,
        mathErrors: document.querySelectorAll('mjx-merror, [data-mjx-error]').length,
        brokenImages: [...document.images]
            .filter(image => image.src.startsWith(location.origin) && image.complete && image.naturalWidth === 0)
            .map(image => image.src),
    }));
}

async function checkHome(page, postPaths) {
    await page.goto(BASE + '/', { waitUntil: 'load' });
    const posts = await page.locator('.blog-card').evaluateAll(links => links.map(a => a.pathname));
    assert.equal(new Set(posts).size, 6);
    assert.ok(posts.every(path => postPaths.includes(path)), 'home must link to published articles');
    assert.equal(Number(await page.locator('.blog-stats strong').first().innerText()), postPaths.length);

    const slides = page.locator('.gallery-slide');
    const current = page.locator('.gallery-slide:visible');
    const targets = await slides.evaluateAll(links => links.map(a => a.hash));
    assert.ok(targets.length > 1);
    assert.equal(new Set(targets).size, targets.length);
    const selected = () => current.evaluate(a => a.hash);
    assert.equal(await selected(), targets[0]);
    await page.getByRole('button', { name: '上一个项目' }).click();
    assert.equal(await selected(), targets.at(-1));
    await current.focus();
    await page.keyboard.press('ArrowRight');
    assert.equal(await selected(), targets[0]);
    assert.ok(await current.evaluate(a => a === document.activeElement), 'keep focus on the new project');
    await page.getByRole('button', { name: '下一个项目' }).click();
    assert.equal(await selected(), targets[1]);

    const size = page.viewportSize();
    try {
        await page.setViewportSize({ width: 390, height: 844 });
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
        const rows = await page.locator('.blog-stats li').evaluateAll(items => items.map(item => item.offsetTop));
        assert.equal(new Set(rows).size, 1, 'keep all statistics on one line');
        assert.ok(await page.locator('.blog-card h3').first().evaluate(h => h.getBoundingClientRect().bottom < innerHeight),
            'the first article title should fit on the first mobile screen');

        const film = page.locator('.gallery-slide[href$="#cazzmotioncomic"]');
        for (let i = 0; i < targets.length && !await film.isVisible(); i++) {
            await page.getByRole('button', { name: '下一个项目' }).click();
        }
        await film.click();
        await page.waitForURL('**/showcase/#cazzmotioncomic');
        await page.locator('.motion-lab').waitFor();
        await page.waitForFunction(() => {
            const top = document.getElementById('cazzmotioncomic').getBoundingClientRect().top;
            return top >= document.querySelector('.top-nav').getBoundingClientRect().bottom && top < 120;
        }, null, { timeout: 5000 });
    } finally {
        await page.setViewportSize(size);
    }
}

async function checkInteractions(page) {
    await page.goto(BASE + '/blog/', { waitUntil: 'load' });
    await page.waitForSelector('#calendarDays .calendar-day');
    assert.equal(await page.locator('#calendarData').count(), 1, 'duplicate calendar datasets');
    assert.equal(await page.locator('#tag-network').count(), 1, 'missing keyword-network target');
    const monthNames = ['十月', '九月', '八月', '七月', '六月', '五月', '四月', '三月', '二月'];
    for (const [index, month] of monthNames.entries()) {
        if (index) await page.locator('#prevMonth').click();
        assert.equal(await page.locator('#calendarTitle').innerText(), '2026年 ' + month);
    }
    for (let index = 0; index < 3; index++) await page.locator('#nextMonth').click();
    const day = page.locator('[data-date="2026-05-21"]');
    const expected = await page.locator('#calendarData').evaluate(element =>
        JSON.parse(element.textContent).filter(post => post.date === '2026-05-21').map(post => post.url));
    assert.ok(expected.length > 1, 'same-day regression fixture must contain multiple articles');
    await day.click();
    const popup = page.locator('#calendarPostPopup');
    await popup.waitFor({ state: 'visible' });
    const actual = await popup.locator('.tooltip-link').evaluateAll(links => links.map(link => link.getAttribute('href')));
    assert.deepEqual(actual, expected, 'not all same-day articles are accessible');
    await day.click();
    await popup.waitFor({ state: 'hidden' });
    assert.equal(await page.locator('#calendarTitle').innerText(), '2026年 五月', 'repeated click must not reload');
    await day.click();
    await page.keyboard.press('Escape');
    await popup.waitFor({ state: 'hidden' });
    await day.click();
    await popup.locator('.calendar-tooltip-close').click();
    await popup.waitFor({ state: 'hidden' });
    await day.click();
    await page.locator('#nextMonth').click();
    await popup.waitFor({ state: 'hidden' });
    await page.locator('#prevMonth').click();
    await day.click();
    await popup.locator('.tooltip-link').last().click();
    await page.waitForURL(BASE + expected.at(-1));
    assert.ok(await page.locator('.post-content').count(), 'last same-day article must open');

    await page.goto(BASE + '/blog/#blog-footer', { waitUntil: 'load' });
    await page.locator('a[href="#tag-network"]').click();
    await page.waitForFunction(() => Math.abs(document.querySelector('#tag-network').getBoundingClientRect().top) < 150);
    await page.locator('#tnv2Search').fill('zzzz_no_matching_tag');
    await page.waitForFunction(() => document.querySelector('#tnv2NoMatch').classList.contains('visible'));
    await page.locator('#tnv2Search').fill('持续学习');
    await page.waitForFunction(() => !document.querySelector('#tnv2NoMatch').classList.contains('visible'));
    await page.locator('#tnv2Search').fill('');
    const firstLink = page.locator('.blog-post-title a').first();
    const articleUrl = new URL(await firstLink.getAttribute('href'), BASE).href;
    await firstLink.click({ position: { x: 10, y: 10 } });
    await page.waitForURL(articleUrl);
    await settleArticle(page);
    const lastToc = page.locator('#blogToc a').last();
    const target = await lastToc.getAttribute('href');
    await lastToc.click();
    await page.waitForFunction(selector => {
        const top = document.querySelector(selector).getBoundingClientRect().top;
        const navBottom = document.querySelector('.top-nav')?.getBoundingClientRect().bottom || 0;
        return top >= navBottom + 8 && top < 150;
    }, target);
    await page.goBack();
    assert.ok(new URL(page.url()).pathname.startsWith('/blog'), 'Back must return to blog');
    await page.goForward();
    await page.waitForURL(articleUrl);
}

async function checkPixelKnitLogo(mark) {
    const { path, width, height } = await mark.evaluate(async image => {
        await image.decode();
        return { path: new URL(image.currentSrc).pathname, width: image.width, height: image.height };
    });
    assert.equal(path, '/assets/images/apps/pixelknit/logo.svg');
    assert.ok(width >= 24 && width === height, 'keep the PixelKnit logo square and legible');
}

async function checkApplicationDirectory(page) {
    await page.goto(BASE + '/apps/', { waitUntil: 'load' });
    const visible = page.locator('[data-entry]:visible');
    const scope = key => page.locator('[data-scope="' + key + '"]');
    await page.locator('.knit-preview canvas').waitFor();
    await checkPixelKnitLogo(page.locator('#app-pixelknit h3 img'));
    const stylesheet = await page.locator('link[href*="/assets/styles.css"]').evaluate(link => link.href);
    const script = await page.locator('script[src*="/assets/js/apps.js"]').evaluate(el => el.src);
    const version = new URL(stylesheet).searchParams.get('v');
    assert.ok(version, 'refresh the directory stylesheet after deployment');
    assert.equal(new URL(script).searchParams.get('v'), version);
    const open = page.locator('.open-app');
    const pattern = async () => new URL(await open.getAttribute('href'), BASE).searchParams.get('pattern');
    const initial = await pattern();
    assert.ok(initial);
    await page.locator('[data-step="1"]').click();
    assert.notEqual(await pattern(), initial, 'the app must open the selected pattern');
    await page.locator('[data-step="-1"]').click();
    assert.equal(await pattern(), initial);
    const palette = page.locator('.yarn');
    await palette.locator('button').first().focus();
    await page.keyboard.press('ArrowRight');
    await page.keyboard.press('Enter');
    assert.equal(await palette.locator('button[aria-pressed=true]').count(), 1);
    assert.match(await palette.locator('output').innerText(), /#[0-9A-F]{6} · [1-9]\d* 格/);
    await page.keyboard.press('Escape');
    assert.equal(await palette.locator('button[aria-pressed=true]').count(), 0);

    await page.locator('[data-sound="hybrid"]').click();
    assert.match(await page.locator('.sample-voice audio').getAttribute('src'), /ask-hybrid\.wav$/);
    await page.locator('[data-target="pulmonary_artery"]').click();
    assert.equal(await page.locator('.routes > div').count(), 1);
    assert.match(await page.locator('.routes').innerText(), /20 mm/);
    assert.equal(await page.locator('.sample-plan output').innerText(), '2 个模型，1 项输出');
    const field = page.locator('.sample-kb input');
    await field.fill('BM25');
    assert.match(await page.locator('.passage-hit').innerText(), /BM25/);
    assert.match(await page.locator('.sample-kb output').innerText(), /命中 [1-9]\d* 段/);
    const result = await page.locator('.passage-hit').getAttribute('href');
    await field.fill('unmatched-test-term-132947');
    assert.ok(await page.locator('.passage-hit').isHidden());

    const total = await visible.count();
    assert.equal(total, Number(await scope('all').locator('.scope-count').innerText()));
    await scope('research').click();
    assert.equal(await visible.count(), await page.locator('#research [data-entry]').count());
    assert.ok(await visible.count() > 0);
    const reading = await page.locator('#research a').evaluateAll(links => links.map(link => new URL(link.href).pathname));
    assert.ok(reading.length && reading.every(url => /\/\d{4}\/\d{2}\/\d{2}\//.test(url)), 'research links should open articles');
    await scope('all').click();
    const search = page.locator('.catalog-query input');
    await search.fill('CazzAi');
    const example = await page.locator('.sample-voice').boundingBox();
    const title = await page.locator('#app-cazzai .entry-heading').boundingBox();
    assert.ok(example.x + example.width <= title.x || example.y + example.height <= title.y,
        'a single search result must not place its title over the example');
    await search.fill('RAG');
    assert.ok(await page.locator('#app-cazzkb').isVisible());
    assert.ok(await page.locator('#app-pixelknit').isHidden(), 'RAG must not match localStorage');
    await page.locator('.catalog-domain select').selectOption({label: 'AI 应用'});
    await scope('professional').click();
    const filtered = await visible.count();
    assert.ok(filtered > 0 && filtered < total);
    await page.reload({waitUntil: 'load'});
    assert.equal(await visible.count(), filtered, 'preserve filters on refresh');
    await search.fill('no-such-project-fixture');
    await page.locator('.directory-empty button').click();
    assert.equal(await visible.count(), total);
    assert.ok(await search.evaluate(input => input === document.activeElement));
    await field.fill('BM25');
    await page.locator('#app-cazzkb .entry-action').click();
    await page.locator('.finder input').waitFor();
    assert.equal(await page.locator('.finder input').inputValue(), 'BM25');
    assert.equal(await page.locator('.matches a').first().getAttribute('href'), result);
    assert.equal(new URL(page.url()).search, '', 'passage text must stay out of the server request');
}

async function checkMard(page) {
    const byId = id => page.locator('#' + id);
    const press = id => byId(id).click();
    const ready = () => page.locator('#confirm-import:enabled').waitFor();
    const image = await page.request.get(BASE + '/assets/images/apps/pixelknit/pixelknit.png');
    assert.ok(image.ok());
    await press('bead-mode');
    await press('import-image-btn');
    assert.equal(await byId('photo-card').inputValue(), 'mard-221');
    await byId('image-input').setInputFiles({name: 'logo.png', mimeType: 'image/png', buffer: await image.body()});
    await ready();
    await byId('photo-card').selectOption('mard-291');
    await byId('photo-colors').fill('6');
    await byId('photo-width').fill('32');
    await ready();
    const readList = () => page.locator('#import-materials tbody tr').evaluateAll(rows =>
        rows.map(row => [row.cells[0].textContent, Number(row.cells[2].textContent.replaceAll(',', ''))]));
    const counts = await readList();
    const sum = rows => rows.reduce((n, [, amount]) => n + amount, 0);
    assert.ok(counts.length > 0 && counts.length <= 6 && sum(counts) < 32 * 32);
    assert.ok(counts.every(([code, amount]) => /^[A-Z]{1,2}\d+$/.test(code) && amount > 0));
    await byId('skip-transparent').uncheck();
    await ready();
    assert.equal(sum(await readList()), 32 * 32);
    await byId('skip-transparent').check();
    await ready();
    await press('confirm-import');
    await press('pick-bead');
    await byId('swatch-search').fill('a');
    assert.ok((await page.locator('#swatch-grid button').allTextContents()).every(code => code.startsWith('A')));
    await byId('swatch-search').fill('zg8');
    await byId('swatch-search').press('Enter');
    assert.equal(await byId('swatch-dialog').isVisible(), false);
    assert.equal(await byId('pick-bead').innerText(), 'ZG8');
    await press('save-map-btn');
    await press('confirm-save');
    await byId('bead-title').waitFor();
    assert.match(await byId('bead-materials').innerText(), /MARD 291/);
    await page.reload({waitUntil: 'load'});
    await byId('bead-title').waitFor();
    await byId('board-panel').selectOption('2');
    await press('bead-materials');
    const downloaded = page.waitForEvent('download');
    await press('materials-csv');
    const csv = await readFile(await (await downloaded).path(), 'utf8');
    assert.match(csv, /第 2 板用量/);
    const rows = csv.trim().split(/\r?\n/).slice(1).map(row => row.split(','));
    assert.deepEqual(rows.map(row => [row[1], Number(row[3])]), counts);
    assert.ok(rows.every(row => row[0] === 'MARD 291 色' && /^#[A-F0-9]{6}$/.test(row[2])));
    await byId('material-sort').selectOption('code');
    const labels = await page.locator('#material-list tbody th').allTextContents();
    const sorted = page.waitForEvent('download');
    await press('materials-csv');
    const file = await readFile(await (await sorted).path(), 'utf8');
    assert.deepEqual(file.trim().split(/\r?\n/).slice(1).map(line => line.split(',')[1]), labels);
    await page.keyboard.press('Escape');
}

async function checkPixelKnit(page) {
    const byId = id => page.locator('#' + id);
    const press = id => byId(id).click();
    const progress = async () => Number((await byId('stitch-count').innerText()).split(' ')[0].replaceAll(',', ''));
    const originalSize = page.viewportSize();
    // Playwright's fixed clock replaces the browser resource timing buffer.
    const assets = [];
    const recordAsset = request => {
        const url = new URL(request.url());
        if (/\/PixelKnit\/assets\/(js\/.*\.js|css\/main\.css)$/.test(url.pathname)) {
            assets.push([url.pathname.split('/').pop(), url.searchParams.get('v')]);
        }
    };
    page.on('request', recordAsset);
    try {
        await page.goto(BASE + '/apps/PixelKnit/index.html?pattern=alpine&mode=knit', { waitUntil: 'load' });
        await page.locator('#maps-list-container .map-item.active').waitFor();
        await checkPixelKnitLogo(byId('brand-mark'));
        const icon = await page.locator('link[rel="icon"]').evaluate(link => link.href);
        assert.equal(new URL(icon).pathname, '/assets/images/apps/pixelknit/favicon.svg');
        assert.ok((await page.request.get(icon)).ok(), 'PixelKnit favicon must be available');
        // Old releases served main.js and app.js at these paths with incompatible APIs.
        const version = assets.find(([name]) => name === 'main.css')?.[1];
        assert.ok(version, 'PixelKnit must use versioned styles');
        for (const name of ['main.js', 'app.js', 'library.js', 'pattern.js']) {
            assert.ok(assets.some(([file]) => file === name), 'missing PixelKnit resource ' + name);
        }
        for (const [file, query] of assets) assert.equal(query, version, file + ' can fall back to a stale cache entry');
        assert.equal(await byId('section-title-text').innerText(), '雪山落日');
        await press('next-diagonal-btn');
        assert.equal(await progress(), 0, 'browsing a row must not mark it');
        await press('mark-completed-btn');
        assert.equal(await progress(), 2);
        await press('bead-mode');
        assert.equal(await progress(), 0, 'the two crafts must not share completion data');
        await byId('board-panel').selectOption('2');
        const selected = page.locator('#bead-colors [aria-pressed=true] strong');
        const needed = Number((await selected.innerText()).split(' / ')[0]);
        assert.ok(needed > 0 && needed <= 29 * 29);
        await press('mark-completed-btn');
        assert.equal(await progress(), needed);
        await press('mirror');
        await page.reload({waitUntil: 'load'});
        await byId('bead-title').waitFor();
        assert.equal(await byId('board-panel').inputValue(), '2');
        assert.ok(await byId('mirror').isChecked());
        assert.equal(await progress(), needed);
        await page.setViewportSize({width: 390, height: 844});
        await checkPixelKnitLogo(byId('brand-mark'));
        await press('knit-mode');
        assert.equal(await progress(), 2);
        await byId('mode').selectOption('rows');
        await press('mark-completed-btn');
        assert.ok(await progress() > 2);
        await press('undo-progress');
        assert.equal(await progress(), 2);
        await press('new-map-btn');
        await byId('new-name').fill('PixelKnit 测试图样');
        await press('apply-size-btn');
        await byId('main-grid-canvas').press('Space');
        assert.match(await byId('dimensions').innerText(), /2 色$/);
        await press('undo-btn');
        assert.match(await byId('dimensions').innerText(), /1 色$/);
        await press('redo-btn');
        await press('save-map-btn');
        await press('confirm-save');
        await byId('tracking').waitFor();
        assert.equal(await byId('section-title-text').innerText(), 'PixelKnit 测试图样');
        assert.ok(!new URL(page.url()).searchParams.has('pattern'), 'local file names must stay private');
        assert.equal(await progress(), 0);
        await press('export-btn');
        const download = page.waitForEvent('download');
        await press('export-json');
        const file = await download;
        assert.equal(await file.failure(), null);
        await press('import-image-btn');
        await byId('image-input').setInputFiles({name: 'transfer.json', mimeType: 'application/json',
            buffer: await readFile(await file.path())});
        await byId('import-preview').waitFor();
        assert.match(await byId('import-preview').innerText(), /2 色 · 含进度/);
        await page.keyboard.press('Escape');
        await checkMard(page);
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    } finally {
        page.off('request', recordAsset);
        await page.setViewportSize(originalSize);
    }
}

async function checkAnalyticsPreferences(browser) {
    // A separate context tests persistence without the QA init script resetting the preference.
    // Tracking requests remain blocked; privacy.html also opts out of collection itself.
    const context = await browser.newContext();
    const errors = [];
    let trackerRequests = 0;
    await context.route('https://visitor-badge.laobi.icu/**', route => route.fulfill({
        status: 200, contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>',
    }));
    for (const domain of ['cloud.umami.is', 'gateway.umami.is']) {
        await context.route('https://' + domain + '/**', route => { trackerRequests++; return route.abort(); });
    }
    try {
        const page = await context.newPage();
        page.on('pageerror', error => errors.push(error.message));
        await page.goto(BASE + '/privacy/', { waitUntil: 'load' });
        const status = page.locator('#analytics-preference-status');
        await page.waitForFunction(() => document.querySelector('#analytics-preference-status').textContent.includes('未设置排除'));
        await page.locator('#analytics-disable').focus();
        const beforeToggle = await page.evaluate(() => ({ url: location.href, scrollY }));
        await page.keyboard.press('Enter');
        assert.deepEqual(await page.evaluate(() => ({ url: location.href, scrollY })), beforeToggle, 'toggle must not navigate or scroll');
        assert.match(await status.innerText(), /已排除/);
        await page.locator('#analytics-disable').click();
        assert.equal(await page.evaluate(() => localStorage.getItem('umami.disabled')), '1');
        await page.reload({ waitUntil: 'load' });
        await page.waitForFunction(() => document.querySelector('#analytics-preference-status').textContent.includes('已排除'));
        await page.locator('#analytics-enable').click();
        await page.locator('#analytics-enable').click();
        assert.match(await status.innerText(), /未设置排除/);
        assert.equal(await page.evaluate(() => localStorage.getItem('umami.disabled')), null);
        await page.reload({ waitUntil: 'load' });
        await page.waitForFunction(() => document.querySelector('#analytics-preference-status').textContent.includes('未设置排除'));
        assert.equal(await page.locator('#umami-tracker').count(), 0);
        assert.equal(trackerRequests, 0, 'privacy controls must not load or send to analytics');
        assert.deepEqual(errors, []);
        const blocked = await context.newPage();
        await blocked.addInitScript(() => {
            for (const method of ['getItem', 'setItem', 'removeItem']) {
                Storage.prototype[method] = () => { throw new DOMException('Blocked for test', 'SecurityError'); };
            }
        });
        await blocked.goto(BASE + '/privacy/', { waitUntil: 'load' });
        await blocked.waitForFunction(() => document.querySelector('#analytics-preference-status').textContent.includes('不允许'));
        await blocked.locator('#analytics-disable').click();
        assert.match(await blocked.locator('#analytics-preference-status').innerText(), /未保存/);
        assert.equal(await blocked.locator('#umami-tracker').count(), 0);
        assert.equal(trackerRequests, 0);
    } finally { await context.close(); }
}

export async function runChecks({ diagramsOnly = false } = {}) {
    await mkdir(OUT, { recursive: true });
    const launch = { headless: true };
    if (process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH) launch.executablePath = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH;
    const browser = await chromium.launch(launch);
    const results = [];
    let errors = [];
    try {
        const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, timezoneId: 'Asia/Shanghai' });
        // Isolate only the external visit counter; local scripts/fonts/images/HTTP remain real.
        await context.route('https://visitor-badge.laobi.icu/**', route => route.fulfill({
            status: 200, contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>',
        }));
        // Exclude all QA visits, including an explicitly supplied production BASE_URL.
        await context.addInitScript(() => localStorage.setItem('umami.disabled', '1'));
        await context.route('https://cloud.umami.is/**', route => route.abort());
        await context.route('https://gateway.umami.is/**', route => route.abort());
        const page = await context.newPage();
        await page.clock.setFixedTime(new Date('2026-10-29T12:00:00Z'));
        page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
        page.on('pageerror', error => errors.push(error.message));
        page.on('response', response => {
            if (response.url().startsWith(BASE + '/') && response.status() >= 400) errors.push('HTTP ' + response.status() + ' ' + response.url());
        });
        page.on('requestfailed', request => {
            if (request.url().startsWith(BASE + '/')) errors.push('Request failed: ' + request.url());
        });
        const response = await page.goto(BASE + '/blog/', { waitUntil: 'load' });
        assert.equal(response?.status(), 200, 'cannot collect article URLs from blog');
        const paths = uniquePostPaths(await page.locator('#blog-list a[href], #blog-archive a[href]').evaluateAll(links => links.map(link => link.getAttribute('href'))));
        const expectedCount = await page.locator('#calendarData').evaluate(element => JSON.parse(element.textContent).length);
        assert.ok(paths.length > 0, 'no articles discovered');
        assert.equal(paths.length, expectedCount, 'article coverage does not match calendar inventory');

        for (const path of [...(diagramsOnly ? [] : PAGES), ...paths]) {
            const post = paths.includes(path);
            errors = [];
            try {
                const response = await page.goto(BASE + path, { waitUntil: 'load' });
                if (post) await settleArticle(page);
                const state = await readState(page);
                validatePageState(response?.status(), state, { post, errors });
                results.push({ path, status: 'PASS', ...state });
                if (process.argv.includes('--screenshot')) {
                    const name = path === '/' ? 'home' : path.split('/').filter(Boolean).join('-');
                    await page.screenshot({ path: fileURLToPath(new URL(name + '.png', OUT)), fullPage: true });
                }
                console.log('PASS ' + path);
            } catch (error) {
                results.push({ path, status: 'FAIL', message: error.message, errors: [...errors] });
                console.error('FAIL ' + path + ': ' + error.message);
            }
        }
        if (!diagramsOnly) {
            errors = [];
            try {
                await checkHome(page, paths);
                await checkInteractions(page);
                await checkApplicationDirectory(page);
                await checkPixelKnit(page);
                await checkAnalyticsPreferences(browser);
                assert.deepEqual(errors, []);
                results.push({ path: 'interactions', status: 'PASS' });
            } catch (error) {
                results.push({ path: 'interactions', status: 'FAIL', message: error.message, errors: [...errors] });
            }
        }
        const summary = {
            articles: paths.length,
            mermaid: results.reduce((sum, result) => sum + (result.mermaidContainers || 0), 0),
            math: results.reduce((sum, result) => sum + (result.math || 0), 0),
            failures: results.filter(result => result.status === 'FAIL'),
            results,
        };
        await writeFile(new URL(diagramsOnly ? 'mermaid.json' : 'summary.json', OUT), JSON.stringify(summary, null, 2));
        assert.equal(summary.failures.length, 0, JSON.stringify(summary.failures, null, 2));
        console.log('RESULT: PASS (' + paths.length + ' articles; ' + summary.mermaid + ' diagrams; ' + summary.math + ' formulas)');
        return summary;
    } finally {
        await browser.close();
    }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    runChecks().catch(error => { console.error(error.message); process.exitCode = 1; });
}
