import test from 'node:test';
import { runInNewContext } from 'node:vm';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const read = name => JSON.parse(readFileSync('assets/images/showcase/labs/' + name + '.json', 'utf8'));

test('CazzSegmentator plans link every ROI to a prior model and count distinct outputs', () => {
  const plans = read('plans');
  assert.equal(Object.keys(plans).length, 46);
  assert.equal(Object.values(plans).filter(p => p.supported).length, 44);
  for (const [key, plan] of Object.entries(plans)) {
    if (!plan.supported) {
      assert.ok(key.endsWith(':gallbladder:gallbladder_tumor'));
      continue;
    }
    const seen = new Set();
    for (const group of plan.groups) {
      for (const name of group) {
        assert.ok(!seen.has(name), key);
        const model = plan.models[name];
        for (const parent of model.dependencies) assert.ok(seen.has(parent), key);
        if (model.crop) {
          assert.ok(seen.has(model.crop.from), key);
          assert.ok(model.crop.margin_mm > 0);
        }
      }
      group.forEach(name => seen.add(name));
    }
    assert.equal(seen.size, plan.modelCount, key);
    assert.equal(new Set(Object.values(plan.requested).flat()).size, plan.structureCount, key);
  }
  const lung = plans['ts_total:lung:all'];
  assert.equal(lung.models.custom_lung_vessels.crop.margin_mm, 20);
  assert.equal(lung.models.ts_lung_nodules.crop.margin_mm, 15);
  assert.deepEqual(['lung:lung_nodules', 'lung:pulmonary_artery', 'lung:all', 'all_organs'].map(key => {
    const {modelCount,structureCount} = plans['ts_total:'+key];
    return [modelCount,structureCount];
  }), [[2,1],[2,1],[4,10],[9,29]]);
  const separate = ['lung','kidney','liver','gallbladder'].map(key => plans['ts_total:'+key+':all'].modelCount);
  assert.equal(separate.reduce((a,b) => a+b), 12);
});

test('voice turns pair mono speech with ranked excerpts from the blog', () => {
  const base = 'assets/images/showcase/voice/';
  const runs = JSON.parse(readFileSync(base+'sessions.json', 'utf8'));
  const { docs } = read('passages');
  assert.equal(docs.length, 131);
  assert.equal(new Set(docs.map(d => d[0])).size, 7);
  assert.deepEqual(runs.map(r => r.key), ['hybrid', 'lung', 'interrupt']);
  for (const run of runs) {
    assert.ok(run.raw && run.asr && run.answer);
    assert.equal(run.retrieval.length, 3);
    assert.equal(new Set(run.retrieval.map(hit => hit.id)).size, 3);
    let previous = Infinity;
    for (const hit of run.retrieval) {
      assert.ok(docs[hit.id] && hit.rrf <= previous);
      const score = (hit.dense ? .7/(60+hit.dense) : 0) + (hit.sparse ? .3/(60+hit.sparse) : 0);
      assert.ok(Math.abs(score-hit.rrf) < 1e-7);
      previous = hit.rrf;
    }
    for (const [kind, rate] of [['ask',16000],['reply',24000]]) {
      const wav = readFileSync(base+kind+'-'+run.key+'.wav');
      assert.equal(wav.toString('ascii',0,4), 'RIFF');
      assert.equal(wav.readUInt32LE(4)+8, wav.length);
      assert.equal(wav.toString('ascii',8,12), 'WAVE');
      assert.equal(wav.readUInt16LE(22), 1);
      assert.equal(wav.readUInt32LE(24), rate);
      assert.equal(wav.readUInt16LE(34), 16);
      assert.ok(wav.length > 2*rate);
      assert.equal(run[kind].length, 92);
      assert.ok(run[kind].every(level => level >= 0 && level <= 100));
    }
  }
});

test('CazzAi brief silence retains activity and a longer gap resets it', () => {
  const {traces} = read('controller');
  assert.equal(traces.short.requestMs, null);
  assert.equal(traces.sustained.requestMs, 320);
  assert.equal(traces.pause448.requestMs, 768);
  assert.equal(traces.pause512.requestMs, null);
  assert.equal(traces.pause512.events.at(-1).cumulativeMs, 192);
});

test('CazzKB results reference a selected article section and no remote indexes', () => {
  const {docs, terms} = read('passages');
  for (const [url, heading, paragraph, anchor] of docs) {
    assert.match(url, /^\/\d{4}\/\d{2}\/\d{2}\/[a-z0-9-]+\/$/);
    assert.ok(heading && paragraph && anchor);
  }
  for (const hits of Object.values(terms)) {
    for (const [index, weight] of hits) assert.ok(docs[index] && weight > 0);
  }
});

// Exercise the same rank fusion function that runs in the published module.
test('static replay has no live service branch or microphone and preserves the saved evidence', () => {
  const js = readFileSync('assets/js/showcase.js','utf8');
  const html = readFileSync('showcase.html','utf8');
  const built = js.slice(js.indexOf('function fuseRanks('),js.indexOf('\n}', js.indexOf('function fuseRanks('))+2);
  const fuse = runInNewContext('('+built+')');
  assert.doesNotMatch(js+html, /127\.0\.0\.1|localhost|\/_demo\/|getUserMedia|MediaRecorder|本机提问|重新推理/);
  const base = 'assets/images/showcase/voice/';
  const runs = JSON.parse(readFileSync(base+'sessions.json','utf8'));
  const spectra = JSON.parse(readFileSync(base+'spectra.json','utf8'));
  const { docs } = read('passages');
  for (const run of runs) {
    assert.ok(html.includes('data-case="'+run.key+'"'));
    for (const pool of [run.candidates,run.beforeCorrection].filter(Boolean)) {
      for (const list of [pool.sparse,pool.dense]) {
        assert.ok(list.length>=3 && list.length<=12);
        assert.equal(new Set(list.map(([id])=>id)).size,list.length);
        for (const [i,[id,score]] of list.entries()) {
          assert.ok(docs[id] && Number.isFinite(score));
          if (i) assert.ok(list[i-1][1] >= score);
        }
      }
      for (const [weight,list] of [[0,pool.sparse],[1,pool.dense]]) {
        assert.deepEqual(Array.from(fuse(pool,weight),hit=>hit.id),list.slice(0,3).map(row=>row[0]));
      }
    }
    const rebuilt = fuse(run.candidates,.7);
    for (const [i,hit] of run.retrieval.entries()) {
      const actual=rebuilt[i];
      for (const field of ['id','sim','bm25']) assert.equal(actual[field],hit[field]);
      assert.ok(Math.abs(actual.rrf-hit.rrf) < 1e-7);
    }
    if (run.beforeCorrection) {
      const compare = fuse(run.beforeCorrection,.7);
      const index=run.key==='lung'?1:2;
      assert.notEqual(compare[index].id,rebuilt[index].id);
    }
    for (const kind of ['ask','reply']) {
      const key = kind+'-'+run.key;
      const bytes = Buffer.from(spectra[key],'base64');
      assert.equal(bytes.length,spectra.width*spectra.height);
      assert.ok(bytes.includes(255) && bytes.some(n=>n<100));
      const wav=readFileSync(base+key+'.wav');
      const data=wav.indexOf('data',36);
      assert.ok(data>0);
      const seconds=wav.readUInt32LE(data+4)/wav.readUInt32LE(28);
      assert.ok(Math.abs(run[kind+'Seconds']-seconds)<=.00001);
    }
  }
});
