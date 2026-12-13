import { rankPassages, readablePassage, highlightPassage } from './knowledge-index.js';

// Each exhibit is independent. Keep the original captions and images if a demo is unavailable.
const page = document.querySelector('.workbench');
const viewer = page.querySelector('.viewer');
const largeImage = viewer.querySelector('img');
const pan = viewer.querySelector('.pan');
const motion = matchMedia('(prefers-reduced-motion: reduce)');

function mark(buttons, active) {
  buttons.forEach((button, i) => button.setAttribute('aria-pressed', String(active === i)));
}

function zoom(image, caption) {
  largeImage.classList.remove('zoomed');
  largeImage.alt = image.alt;
  largeImage.src = image.src;
  viewer.querySelector('span').textContent = caption;
  viewer.showModal();
  pan.scrollTo(0, 0);
}

viewer.querySelector('button').onclick = () => viewer.close();
viewer.onclick = event => { if (event.target === viewer) viewer.close(); };
largeImage.onclick = event => {
  const box = largeImage.getBoundingClientRect();
  const x = (event.clientX - box.left) / box.width;
  const y = (event.clientY - box.top) / box.height;
  if (largeImage.classList.toggle('zoomed')) {
    pan.scrollTo(largeImage.width * x - pan.clientWidth/2, largeImage.height * y - pan.clientHeight/2);
  }
};

function gallery(figure) {
  const slides = figure.querySelector('.slides');
  const images = [...slides.querySelectorAll('img')];
  const controls = figure.querySelectorAll('[data-slide]');
  const expand = figure.querySelector('[data-expand]');
  const title = figure.querySelector('.gallery-label');
  const counter = figure.querySelector('[data-page]');
  let index = 0;
  function select(i) {
    index = (i + images.length) % images.length;
    images.forEach((image, n) => { image.hidden = n !== index; });
    if (title) title.textContent = images[index].dataset.caption;
    if (counter) counter.textContent = (index + 1) + ' / ' + images.length;
    mark(controls, index);
  }
  function advance(delta) {
    select(index + delta);
    if (controls.length && figure.contains(document.activeElement)) controls[index].focus({preventScroll: true});
  }
  controls.forEach((button,i) => button.onclick = () => select(i));
  figure.querySelectorAll('[data-step]').forEach(button => {
    button.onclick = () => advance(Number(button.dataset.step));
  });
  figure.addEventListener('keydown', event => {
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      advance(event.key === 'ArrowRight' ? 1 : -1);
    }
  });
  expand.onclick = () => zoom(images[index], images[index].dataset.caption);
  let start = null;
  slides.addEventListener('touchstart', event => {
    start = event.touches.length === 1 ? event.touches[0] : null;
  }, {passive: true});
  slides.addEventListener('touchend', event => {
    if (!start) return;
    const {clientX,clientY} = event.changedTouches[0];
    const dx = clientX - start.clientX;
    if (Math.abs(dx) > 40 && Math.abs(dx) > Math.abs(clientY - start.clientY)) advance(dx < 0 ? 1 : -1);
    start = null;
  }, {passive: true});
  slides.onclick = () => expand.click();
  select(0);
  figure.querySelectorAll('.film-controls, .switches, [data-expand]').forEach(el => el.hidden = false);
}
page.querySelectorAll('[data-gallery]').forEach(gallery);

const media = new URL('../images/showcase/', import.meta.url);
async function json(url) {
  const res = await fetch(url);
  if (!res.ok) throw Error('Missing exhibit data');
  return res.json();
}

// Only fetch the synthetic frame pairs when the reader opens the experiment.
const study = page.querySelector('.study');
const openStudy = page.querySelector('#open-study');
const note = study.querySelector('.study-note');
const description = note.textContent;
const slider = study.querySelector('input');
const steps = study.querySelectorAll('[data-frame-step]');
const jumps = study.querySelectorAll('[data-jump]');
const figures = [...study.querySelectorAll('figure')];
const play = study.querySelector('#play-study');
const output = study.querySelector('output');
let frames;
let request = 0;
let playing = false;
let timer;
let resumeFrame = 0;
function setPlayback(active, from = 0) {
  clearTimeout(timer);
  playing = active;
  resumeFrame = from;
  play.classList.toggle('playing', active);
  play.title = active ? '暂停回放' : from ? '继续回放' : '回放全部实验帧';
  play.setAttribute('aria-label',play.title);
  output.setAttribute('aria-live',active ? 'off' : 'polite');
}
play.onclick = () => {
  if (playing) return setPlayback(false, Number(slider.value));
  const start = resumeFrame;
  setPlayback(true);
  seek(start, true);
};
function seek(i, continuous = false) {
  if (!continuous) setPlayback(false);
  const id = ++request;
  const record = frames[i];
  slider.value = i;
  slider.setAttribute('aria-valuetext', '第 ' + (i+1) + ' 帧，' + record.ms + ' 毫秒');
  steps[0].disabled = i === 0;
  steps[1].disabled = i === frames.length-1;
  mark(jumps, i < 5 ? 0 : i < 12 ? 1 : 2);
  const label = '第 ' + (i+1) + ' / ' + frames.length + ' 帧 · ' + record.ms + ' ms';
  const pair = ['clear','stress'].map(name => {
    const img = new Image();
    img.src = new URL('sim/' + name + '-' + String(i).padStart(2,'0') + '.webp',media);
    return img;
  });
  // Never pair a previous frame with a new one when scrubbing over a slow connection.
  Promise.all(pair.map(img => img.decode())).then(() => {
    if (id !== request) return;
    note.textContent = description;
    output.textContent = label;
    figures.forEach((figure,n) => {
      const old = figure.querySelector('img');
      pair[n].alt = old.alt;
      old.replaceWith(pair[n]);
      const [left,right] = n === 0 ? record.clear : record.stress;
      const status = figure.querySelector('b');
      status.classList.toggle('lost', left || right);
      status.textContent = left && right ? '双钳失锁' : left ? '左钳失锁' : right ? '右钳失锁' : '双钳跟踪中';
    });
    if (playing && i < frames.length - 1) {
      timer = setTimeout(() => seek(i+1, true), frames[i+1].ms-record.ms);
    } else if (playing) setPlayback(false);
  }).catch(() => {
    if (id !== request) return;
    setPlayback(false);
    note.textContent = '这一组画面加载失败，请换一帧后重试。';
  });
}
slider.oninput = () => seek(Number(slider.value));
steps.forEach(button => button.onclick = () => seek(Number(slider.value)+Number(button.dataset.frameStep)));
jumps.forEach(button => button.onclick = () => seek(Number(button.dataset.jump)));
openStudy.hidden = false;
openStudy.onclick = async () => {
  if (!frames) {
    openStudy.disabled = true;
    openStudy.querySelector('span').textContent = '正在载入';
    try {
      frames = await json(study.dataset.frames);
      slider.max = frames.length - 1;
      seek(Number(slider.value));
    } catch {
      openStudy.querySelector('span').textContent = '重新加载实验';
      return;
    } finally { openStudy.disabled = false; }
  }
  if (!study.hidden) return closeStudy();
  study.hidden = false;
  openStudy.setAttribute('aria-expanded','true');
  openStudy.querySelector('span').textContent = '收起实验';
  slider.focus({preventScroll:true});
  study.scrollIntoView({block:'nearest',behavior:motion.matches?'instant':'smooth'});
};
function closeStudy() {
  setPlayback(false);
  study.hidden = true;
  openStudy.setAttribute('aria-expanded','false');
  openStudy.querySelector('span').textContent = '逐帧看实验';
  openStudy.focus({preventScroll:true});
  openStudy.scrollIntoView({block:'nearest',behavior:motion.matches?'instant':'smooth'});
}
study.querySelector('#close-study').onclick = closeStudy;
study.addEventListener('keydown', event => {
  if (event.key === 'Escape') closeStudy();
});

// Earlier demos change height as their data arrives. Keep an incoming deep
// link aligned until the visitor starts navigating on their own.
const [destination, fragment] = location.hash.split('?');
const sample = new URLSearchParams(fragment).get('sample');
let landing = ['#cazzai', '#cazzsegmentator', '#showcase-cazzkb', '#cazzpet', '#cazzmotioncomic'].includes(destination)
  ? page.querySelector(destination) : null;
function initialOption(anchor, buttons, key, fallback) {
  const selected = destination === anchor ? [...buttons].find(button => button.dataset[key] === sample) : null;
  const index = [...buttons].findIndex(button => button.dataset[key] === (selected?.dataset[key] || fallback));
  return Math.max(0, index);
}
if (landing) {
  const disclosure = landing.closest('details');
  if (disclosure) disclosure.open = true;
  if (fragment) {
    history.replaceState(history.state, '', destination);
    landing.scrollIntoView({block:'start', behavior:'instant'});
  }
  const cancel = () => { landing = null; };
  for (const type of ['pointerdown', 'wheel', 'touchstart', 'keydown', 'hashchange']) {
    window.addEventListener(type, cancel, {once:true, passive:true});
  }
}

function alignLandingAfter(node) {
  if (landing && (landing.contains(node) || (node.compareDocumentPosition(landing) & Node.DOCUMENT_POSITION_FOLLOWING))) {
    requestAnimationFrame(() => landing?.scrollIntoView({block:'start', behavior:'instant'}));
  }
}

// Load each experiment independently as its article approaches the viewport.
function exhibit(selector, file, render) {
  const node = page.querySelector(selector);
  async function mount() {
    try {
      const read=path=>json(new URL(path+'.json',media));
      const data = Array.isArray(file) ? await Promise.all(file.map(read)) : await read('labs/'+file);
      render(node,data);
      node.hidden = false;
      alignLandingAfter(node);
    } catch {
      const retry = document.createElement('button');
      retry.type = 'button';
      retry.textContent = '演示数据未能载入，点击重试';
      retry.onclick = () => { retry.remove(); mount(); };
      node.after(retry);
    }
  }
  if (!('IntersectionObserver' in window)) return mount();
  const observer = new IntersectionObserver(entries => {
    if (!entries.some(entry => entry.isIntersecting)) return;
    observer.disconnect();
    mount();
  },{rootMargin:'500px'});
  observer.observe(node.closest('article'));
}

function controls(container, update) {
  const range = container.querySelector('input');
  const arrows = container.querySelectorAll('.lab-range button');
  function show() {
    arrows[0].disabled = range.valueAsNumber === 0;
    arrows[1].disabled = range.value === range.max;
    update(range.valueAsNumber);
  }
  arrows[0].onclick = () => { range.stepDown(); show(); };
  arrows[1].onclick = () => { range.stepUp(); show(); };
  range.oninput = show;
  return show;
}

// The graph is assembled from compile_plan() output. Each row is a dependency,
// not a timing measurement or an assertion about parallel execution.
exhibit('.method-head .switches','plans',(node,plans) => {
  const buttons = node.querySelectorAll('[data-plan]');
  const figure = node.closest('figure');
  const graph = figure.querySelector('.branches');
  const result = figure.querySelector('.method-result');
  const names = {
    custom_lung_left_right:['002','左右肺'], ts_total:['291','全身分割'],
    custom_lung_vessels:['003','肺动脉与肺静脉'], ts_lung_nodules:['913','肺结节'],
    custom_kidney_vessels:['041','肾血管与肾肿瘤'],ts_kidney_cysts:['789','双肾与囊肿'],
    custom_liver_parenchyma:['045','肝实质与肝肿瘤'],ts_liver_segments:['570','肝段'],
    ts_liver_vessels:['008','肝血管']
  };
  function cell(term,key) {
    const el = document.createElement('div');
    const id = document.createElement('small');
    id.textContent = 'Dataset '+names[key][0];
    el.className = term;
    el.append(id, names[key][1]);
    return el;
  }
  function select(i) {
    const plan = plans['ts_total:'+buttons[i].dataset.plan];
    mark(buttons,i);
    graph.replaceChildren();
    for (const parent of plan.groups[0]) {
      const branch = document.createElement('div');
      branch.className = 'branch';
      const children = plan.groups[1].filter(id=>plan.models[id].crop.from===parent);
      const source = cell('producer',parent);
      source.style.gridRow = '1 / span '+children.length;
      branch.append(source);
      const areas = {lung_upper_lobe_left:'五肺叶',lung_left:'左右肺',kidney_left:'双肾',liver:'肝脏'};
      for (const child of children) {
        const crop = plan.models[child].crop;
        const bounds = document.createElement('div');
        bounds.className = 'bounds';
        const label = document.createElement('span');
        label.textContent = areas[crop.structures[0]]+' + '+crop.margin_mm+' mm';
        bounds.append(label);
        branch.append(bounds,cell('consumer',child));
      }
      graph.append(branch);
    }
    result.querySelector('strong').textContent = plan.modelCount+' 个模型，'+plan.structureCount+' 项输出';
    result.querySelector('p').textContent = [
      '五个肺叶的并集确定裁剪框。只有肺结节需要输出，整肺和血管分支均不执行。',
      '先定位左右肺，向外扩展 20 mm 后交给肺血管模型。只保留肺动脉标签，不需要运行肺叶和结节分支。',
      '整肺定位结果供血管模型裁剪，五肺叶结果供结节模型裁剪。上游直接输出左右肺和五肺叶，局部模型补充两类血管及结节。',
      '四个器官分别规划需要 12 次模型调用。合并后，Dataset 291 一次完成肺叶、双肾与肝脏的定位，并直接输出胆囊标签，省去 3 次重复调用。'
    ][i];
    result.querySelector('small').textContent = [
      '最终输出　肺结节掩膜',
      '最终输出　肺动脉掩膜',
      '输出构成　2 个整肺、5 个肺叶、2 类血管、1 类结节',
      '输出构成　肺 10、肾 7、肝 11、胆囊 1'
    ][i];
  }
  buttons.forEach((b,i)=>b.onclick=()=>select(i));
  select(initialOption('#cazzsegmentator', buttons, 'plan', 'lung:all'));
});

// The two lists were exported before deployment. CazzKB assigns a missing
// passage the rank immediately after the last result in that list.
function fuseRanks({dense, sparse}, weight) {
  const ids = new Set([...dense,...sparse].map(([id])=>id));
  return [...ids].map(id=>{
    const d = dense.findIndex(item=>item[0]===id);
    const s = sparse.findIndex(item=>item[0]===id);
    const dr = (d<0 ? dense.length : d)+1;
    const sr = (s<0 ? sparse.length : s)+1;
    return {
      id, dr, sr, sim:dense[d]?.[1], bm25:sparse[s]?.[1],
      rrf:weight/(60+dr)+(1-weight)/(60+sr)
    };
  }).sort((a,b)=>b.rrf-a.rrf).slice(0,3);
}

// Each capture contains the actual transcript, ranked passages and model reply.
// The two reading pauses in the guided replay have no relation to inference time.
exhibit('.voice-demo',['voice/sessions','voice/spectra','labs/passages'],(node,[runs,spectra,{docs}])=>{
  const el = s=>node.querySelector(s);
  const all = s=>[...node.querySelectorAll(s)];
  const choices = all('[data-case]');
  const steps = all('.voice-steps button');
  const stages = all('.voice-stage');
  const audio = el('audio');
  const listen = el('.listen-all');
  const restart = el('.start-over');
  const next = el('.next-phase');
  const status = el('.voice-status');
  const spectrum = el('.spectrogram');
  const cursor = el('.spectrum i');
  const scrub = el('.spectrum input');
  const weight = el('#blend-weight');
  const compare = el('.compare-query');
  const queries = all('.query-choice button');
  const video = page.querySelector('video');
  const names = ['语音识别','知识库检索','模型回复','语音合成'];
  const pauses = [0,4800,3500,0];
  const roles = ['ask','reply'];
  const labels = {ask:'提问',reply:'回答'};
  const tracks = Object.fromEntries(roles.map(role=>{
    const row = el('[data-wave='+role+']');
    return [role,{row, button:row.querySelector('button'),range:row.querySelector('input'),
      bars:row.querySelector('.bars'),time:row.querySelector('time')}];
  }));
  let run, phase, raw, selectedHit, loaded, guide, running, finished;
  let timer, deadline, remaining, animation, ticket=0;
  const articleURL = (path,id)=>new URL(path, location.protocol==='file:' ?
    'https://yangcazz.github.io' : document.baseURI).href+'#'+encodeURIComponent(id);

  function rankSources() {
    mark(queries,raw?0:1);
    const percent=weight.valueAsNumber;
    const changed=raw || percent!==70;
    const ratio=percent/100;
    el('.blend output').textContent=percent+'%';
    weight.setAttribute('aria-valuetext','向量 '+percent+'%，关键词 '+(100-percent)+'%');
    el('.blend button').disabled=!changed;
    const pool=raw?run.beforeCorrection:run.candidates;
    const hits=fuseRanks(pool,ratio);
    const tabs=el('.source-tabs');
    tabs.replaceChildren();
    hits.forEach((hit,i)=>{
      const button=document.createElement('button');
      button.type='button';
      const score=document.createElement('span');
      score.textContent=hit.rrf.toFixed(5);
      button.append('第 '+(i+1)+' 名',score);
      button.onclick=()=>{pause(); selectedHit=i; showHit();};
      tabs.append(button);
    });
    function showHit(){
      mark([...tabs.children],selectedHit);
      const {id,dr,sr,sim,bm25,rrf}=hits[selectedHit];
      const [url,title,paragraph,anchor]=docs[id];
      const link=document.createElement('a');
      link.href=articleURL(url,anchor);
      link.textContent=title+' ↗';
      const excerpt=document.createElement('p');
      excerpt.textContent=readablePassage(paragraph);
      const scores=document.createElement('small');
      const dense=sim==null?'未入围':'第 '+dr+' 名（余弦 '+sim.toFixed(3)+'）';
      const sparse=bm25==null?'未入围':'第 '+sr+' 名（BM25 '+bm25.toFixed(2)+'）';
      scores.append('向量 '+dense+'　关键词 '+sparse,document.createElement('br'),
        '融合分　'+ratio+' / (60 + '+dr+') + '+((100-percent)/100)+' / (60 + '+sr+') ≈ '+rrf.toFixed(5));
      el('.source-view').replaceChildren(link,excerpt,scores);
    }
    showHit();
    const counts='向量 '+pool.dense.length+' 段，关键词 '+pool.sparse.length+' 段。';
    el('.retrieval-caption').textContent=counts+(changed ?
      '对照实验只改变排序。模型原答使用校正后的问题和 70% 的向量权重。' :
      '未入围按该路末位加一计算。拖动滑块比较排序。');
  }
  function original(i=0) {
    raw=false;
    weight.value=70;
    selectedHit=i;
    rankSources();
  }
  weight.oninput=()=>{pause(); rankSources();};
  el('.blend button').onclick=()=>{pause(); original(selectedHit);};
  queries.forEach((button,i)=>button.onclick=()=>{pause(); raw=i===0; rankSources();});

  function transcript() {
    const text=run.raw.replace(/[？?。]$/,'');
    const corrected=run.asr;
    const lines=all('.transcript dd');
    let start=0,end=0;
    while(start<text.length && text[start]===corrected[start]) start++;
    while(end<Math.min(text.length,corrected.length)-start &&
      text[text.length-1-end]===corrected[corrected.length-1-end]) end++;
    [text,corrected].forEach((s,i)=>{
      const mark=document.createElement('mark');
      mark.textContent=s.slice(start,s.length-end);
      lines[i].replaceChildren(s.slice(0,start),mark,s.slice(s.length-end),i?'':'？');
      queries[i].textContent=(i?'校正后「':'原转写「')+mark.textContent+'」';
    });
    const changed=!!run.beforeCorrection;
    compare.hidden=el('.query-choice').hidden=!changed;
    el('.asr-note').textContent={
      lung:'识别器把「肺区」写成了同音的「废区」。校正一个字，排在第二位的参考段落就变了。',
      interrupt:'语音中的「他」和「它」同音。将指代改为「它」后，第三条检索结果发生了变化。',
      hybrid:'去掉句末的问号后，直接用转写文本检索。试试在下一步调整向量与关键词的权重。'
    }[run.key];
  }
  function model() {
    const list=el('.context-links');
    list.replaceChildren();
    run.retrieval.forEach(({id},i)=>{
      const button=document.createElement('button');
      button.type='button';
      button.textContent=(i+1)+'　'+readablePassage(docs[id][2]);
      button.onclick=()=>{navigate(1);original(i);};
      list.append(button);
    });
    el('.model-note').textContent={
      lung:'第一段用肺血管的例子说明裁剪能减少推理块数。模型把这段技术说明压缩为一句口语回答。',
      hybrid:'回答保留了两路检索和融合排序的过程。关于准确性的说法是模型的概括，本次没有测量准确率。',
      interrupt:'回答沿用了文章中的简写。下方的打断检测实验可以核对短暂停顿是否会让累计时间归零。'
    }[run.key];
    const note=el('.reply-note');
    note.hidden=run.key!=='interrupt';
    note.textContent='源码按有效语音累计达到 300 ms 触发，连续静音超过 500 ms 才清零。';
  }

  // Power values from the original WAVs on a fixed 0–8 kHz frequency scale.
  function drawSpectrum(role) {
    const canvas=el('canvas');
    canvas.width=spectra.width;
    canvas.height=spectra.height;
    const ctx=canvas.getContext('2d');
    const image=ctx.createImageData(canvas.width,canvas.height);
    const values=atob(spectra[role+'-'+run.key]);
    const colors=[[13,38,58],[22,65,87],[22,126,141],[85,205,187],[249,228,144]];
    for(let i=0;i<values.length;i++){
      const v=values.charCodeAt(i)*4/255;
      const index=Math.min(3,Math.floor(v));
      for(let j=0;j<3;j++){
        const from=colors[index][j],to=colors[index+1][j];
        image.data[4*i+j]=from+(to-from)*(v-index);
      }
      image.data[4*i+3]=255;
    }
    ctx.putImageData(image,0,0);
    const seconds=run[role+'Seconds'];
    scrub.max=seconds;
    scrub.setAttribute('aria-label','拖动'+labels[role]+'频谱定位音频');
    const [caption,duration]=all('.spectrogram figcaption span');
    caption.textContent=labels[role]+'频谱 · 颜色越亮，相对能量越高';
    duration.textContent=seconds.toFixed(2)+' 秒';
    update(role);
  }
  function update(role) {
    const {range,bars,time}=tracks[role];
    const duration=Number(range.max);
    const value=range.valueAsNumber;
    const percent=(100*value/duration)+'%';
    if(role==='ask' && guide && phase===0) el('.guide-track i').style.width=percent;
    bars.style.setProperty('--elapsed',percent);
    const seconds=value>0?Math.floor(value):Math.round(duration);
    time.textContent='0:'+String(seconds).padStart(2,'0');
    range.setAttribute('aria-valuetext',value.toFixed(1)+' 秒，共 '+duration.toFixed(1)+' 秒');
    if((phase===0&&role==='ask')||(phase===3&&role==='reply')){
      cursor.style.left=percent;
      scrub.value=value;
      scrub.setAttribute('aria-valuetext',range.getAttribute('aria-valuetext'));
    }
  }
  function display(i){
    phase=i;
    remaining=pauses[i];
    if(i===2 && guide) original();
    mark(steps,i);
    stages.forEach((stage,j)=>stage.hidden=i!==j);
    spectrum.hidden=i!==0&&i!==3;
    if(!spectrum.hidden) drawSpectrum(i===0?'ask':'reply');
    next.querySelector('span').textContent=i===3?'回到开头':'下一步';
  }
  const preview=el('.voice-preview');
  const progress=el('.guide-track i');
  function controls(message) {
    if(!run) return;
    const reveal=guide&&phase<2;
    el('.reply').hidden=reveal;
    preview.hidden=!reveal;
    if(reveal){
      el('.voice-preview small').textContent=phase===0?'原始转写':'检索依据';
      el('.voice-preview p').textContent=phase===0?run.raw:'从 131 段原文中选出 3 段，作为模型回答的依据。';
      if(phase===0) progress.style.width=tracks.ask.range.valueAsNumber/Number(tracks.ask.range.max)*100+'%';
    }
    for(const role of roles) {
      const active=running&&loaded===role&&!audio.paused;
      const button=tracks[role].button;
      button.classList.toggle('playing',active);
      button.setAttribute('aria-label',(active?'暂停':'播放')+labels[role]);
    }
    listen.classList.toggle('playing',running&&guide);
    listen.querySelector('span').textContent=running&&guide?'暂停回放':finished?'再播一次':
      guide?'继续回放':'播放完整问答';
    restart.hidden=!guide||finished;
    status.textContent=message||('0'+(phase+1)+' / 04　'+names[phase]+(running?
      pauses[phase]?' · 阅读停留':' · 播放'+labels[loaded]:guide?' · 已暂停':' · 可逐步查看'));
  }
  function pause() {
    ticket++;
    if(timer) remaining=Math.max(0,deadline-performance.now());
    clearTimeout(timer);
    timer=null;
    cancelAnimationFrame(animation);
    running=false;
    audio.pause();
    controls();
  }
  function resetTracks() {
    for(const role of roles) {
      tracks[role].range.value=0;
      update(role);
    }
  }
  function navigate(i) {
    pause();
    guide=finished=false;
    if(i===0) resetTracks();
    display(i);
    controls();
  }
  function tick() {
    if(!running||audio.paused) return;
    tracks[loaded].range.value=audio.currentTime;
    update(loaded);
    animation=requestAnimationFrame(tick);
  }
  function sound(role) {
    const current=++ticket;
    if(loaded!==role||audio.error) {
      loaded=role;
      audio.src=new URL('voice/'+role+'-'+run.key+'.wav',media);
    }
    const range=tracks[role].range;
    if(Number(range.max)-range.valueAsNumber<.02) range.value=0;
    audio.currentTime=range.valueAsNumber;
    video.pause();
    running=true;
    controls();
    audio.play().then(()=>{
      if(ticket!==current) return;
      controls();
      tick();
    }).catch(()=>{
      if(ticket!==current) return;
      pause();
      controls('音频未能播放。可重试，或点击步骤阅读完整记录。');
    });
  }
  function advance() {
    if(phase===0||phase===3) return sound(phase===0?'ask':'reply');
    running=true;
    controls();
    deadline=performance.now()+remaining;
    function reading(){
      const fraction=1-Math.max(0,deadline-performance.now())/pauses[phase];
      progress.style.width=(fraction*100)+'%';
      if(fraction<1) animation=requestAnimationFrame(reading);
    }
    if(phase===1) reading();
    timer=setTimeout(()=>{
      timer=null;
      cancelAnimationFrame(animation);
      display(phase+1);
      advance();
    },remaining);
  }
  function start() {
    navigate(0);
    original();
    guide=true;
    advance();
  }
  audio.onended=()=>{
    if(!running) return;
    cancelAnimationFrame(animation);
    tracks[loaded].range.value=tracks[loaded].range.max;
    update(loaded);
    if(guide && phase===0){
      display(1);
      advance();
    }else{
      finished=guide;
      guide=running=false;
      controls(finished?'回放结束 · 可点击任一步骤查看原始记录':labels[loaded]+'播放完毕');
    }
  };
  video.addEventListener('play',()=>{if(running) pause();});
  window.addEventListener('pagehide',pause);
  listen.onclick=()=>guide?(running?pause():advance()):start();
  restart.onclick=start;
  next.onclick=()=>{
    if(!guide||phase===3) return navigate((phase+1)%4);
    const resume=running;
    pause();
    display(phase+1);
    progress.style.width='0%';
    if(resume) advance();
    else controls();
  };
  steps.forEach((button,i)=>button.onclick=()=>navigate(i));
  compare.onclick=()=>{
    navigate(1);
    original(run.key==='lung'?1:2);
    queries[0].focus({preventScroll:true});
  };
  function seek(role,value) {
    const i=role==='ask'?0:3;
    if(phase!==i) navigate(i);
    const range=tracks[role].range;
    range.value=value;
    if(loaded===role) audio.currentTime=range.valueAsNumber;
    update(role);
  }
  scrub.oninput=()=>seek(phase===0?'ask':'reply',scrub.value);
  for(const role of roles){
    const {button,range}=tracks[role];
    range.oninput=()=>seek(role,range.value);
    button.onclick=()=>{
      if(running&&loaded===role&&!audio.paused) return pause();
      pause();
      guide=finished=false;
      display(role==='ask'?0:3);
      sound(role);
    };
  }
  function select(i){
    pause();
    loaded=null;
    guide=finished=false;
    run=runs.find(item=>item.key===choices[i].dataset.case);
    mark(choices,i);
    el('.question').textContent=run.asr+'？';
    el('.reply p').textContent=run.answer;
    el('.tts-note').textContent='Qwen3-TTS 用 Vivian 音色合成提问，用 Uncle Fu 音色朗读模型原答。回答音频为 24 kHz 单声道，拖动频谱可定位到任意一段。';
    for(const role of roles){
      const {bars,range}=tracks[role];
      range.max=run[role+'Seconds'];
      bars.replaceChildren(...run[role].map(height=>{
        const tick=document.createElement('i');
        tick.style.height=Math.max(5,height)+'%';
        return tick;
      }));
    }
    transcript();
    original();
    model();
    navigate(0);
  }
  choices.forEach((button,i)=>button.onclick=()=>select(i));
  select(initialOption('#cazzai', choices, 'case', 'lung'));
});

// Every column represents 1,024 samples at 16 kHz. Plot measured RMS and the
// controller's running total separately so a pause and a reset look different.
exhibit('.trace','controller',(node,data) => {
  const choices = node.querySelectorAll('[data-sound]');
  const range = node.querySelector('input');
  const plot = node.querySelector('.trace-plot');
  const notes = {
    short:'短响只累计到 256 ms。随后静音 512 ms，累计值回到零。',
    sustained:'第 5 块结束时累计 320 ms，首次越过 300 ms。',
    pause448:'停顿期间保留了前 128 ms。后面的 192 ms 接着累加，达到 320 ms。',
    pause512:'第 8 块静音让累计值归零。后面的 192 ms 需要重新计数。'
  };
  let events,scenario;
  plot.onclick = event => {
    const rect = plot.getBoundingClientRect();
    const pos = (event.clientX-rect.left)*520/rect.width;
    range.value = Math.floor((pos-12)/460*events.length);
    show();
  };
  function draw(i) {
    const active = events[i];
    const x = j => 12+460*j/events.length;
    const y = ms => 157-ms*.285;
    const slot = 460/events.length;
    const rows = [];
    rows.push('<rect x="'+x(i)+'" y="0" width="'+slot+'" height="165" fill="#d2e6ee" rx="3"/>');
    let path = 'M12 157';
    events.forEach((event,j)=>{
      const h = event.rms*70;
      rows.push('<rect x="'+(x(j)+3)+'" y="'+(42-Math.max(2,h))+'" width="'+(slot-6)+'" height="'+Math.max(2,h)+'" rx="2" fill="'+(h?'#17827d':'#a7bdc9')+'"/>');
      path += ' H'+x(j+1)+' V'+y(event.cumulativeMs);
    });
    rows.push('<path d="M12 157H472 M12 52H472" fill="none" stroke="#bed0d9"/>',
      '<path d="M12 '+y(data.thresholdMs)+'H472" stroke="#ad5429" stroke-width="1.4" stroke-dasharray="5 4"/>',
      '<path d="'+path+'" fill="none" stroke="#18548f" stroke-width="3" stroke-linejoin="round"/>',
      '<circle cx="'+x(i+1)+'" cy="'+y(active.cumulativeMs)+'" r="5" fill="#18548f" stroke="white" stroke-width="2"/>',
      '<text x="517" y="76" text-anchor="end" fill="#924522">300</text>',
      '<text x="517" y="160" text-anchor="end" fill="#47657a">0 ms</text>');
    plot.innerHTML = rows.join('');
    const reason = active.rms ? '有效输入，累计增加 64 ms。' :
      (events[i-1]?.cumulativeMs && !active.cumulativeMs ? '静音超过 500 ms，累计值清零。' :
        (active.cumulativeMs ? '输入静音，暂时保留之前的累计值。' : '输入静音，尚未开始新的累计。'));
    node.querySelector('.trace-note').textContent = i===events.length-1 ? notes[scenario] : reason;
    const label = '输入 '+active.endMs+' ms · 累计 '+active.cumulativeMs+' ms';
    range.setAttribute('aria-valuetext',label);
    node.querySelector('output').textContent = label;
    const result = node.querySelector('strong');
    result.textContent = active.cancel ? '请求打断' : '继续播放';
    result.classList.toggle('hit',active.cancel);
  }
  const show = controls(node,draw);
  function select(i) {
    const key = choices[i].dataset.sound;
    events = data.traces[key].events;
    range.max = events.length-1;
    range.value = range.max;
    mark(choices,i);
    scenario = key;
    show();
  }
  choices.forEach((button,i)=>button.onclick=()=>select(i));
  select(2);
});

exhibit('.finder','passages',(node,{docs,terms}) => {
  const field = node.querySelector('input');
  const buttons = node.querySelectorAll('button');
  const results = node.querySelector('.matches');
  if (destination === '#showcase-cazzkb' && sample) field.value = sample.slice(0, field.maxLength);
  const count = new Set(docs.map(doc=>doc[0])).size;
  const origin = location.protocol === 'file:' ? 'https://yangcazz.github.io' : '';
  function search() {
    const query = field.value.trim().toLowerCase();
    mark(buttons,[...buttons].findIndex(b=>b.textContent.toLowerCase()===query));
    const {tokens, order} = rankPassages(query, terms);
    const meta = node.querySelector('output');
    meta.textContent = count+' 篇文章 · '+docs.length+' 个段落'+(query?' · 命中 '+order.length+' 段'+(order.length>2?'，显示前 2 段':''):'');
    results.replaceChildren();
    if (!order.length) {
      results.textContent = query ? '没有匹配的段落，换一个关键词试试。' : '输入英文术语或至少两个连续的汉字。';
      return;
    }
    order.slice(0,2).forEach(([id,score])=>{
      const [url,title,paragraph,anchor] = docs[id];
      const link = document.createElement('a');
      link.href = origin+url+'#'+encodeURIComponent(anchor);
      const heading = document.createElement('b');
      heading.textContent = title+' ↗';
      const weight = document.createElement('small');
      weight.textContent = 'BM25 '+score.toFixed(2);
      const excerpt = document.createElement('span');
      highlightPassage(excerpt,paragraph,tokens);
      link.append(heading,weight,excerpt);
      results.append(link);
    });
  }
  field.oninput = search;
  buttons.forEach(b=>b.onclick=()=>{field.value=b.textContent;search();});
  search();
});

// Public one-second Walk samples, all drawn at the same scale in milligravity units.
const lab = page.querySelector('.motion-lab');
json(new URL('studio/walk.json',media)).then(samples => {
  const options = lab.querySelectorAll('button');
  const names = {moving:'移动 · 判断正确',stationary:'未移动 · 误判',unknown:'信号不确定 · 拒判'};
  function draw(i) {
    const sample = samples[i];
    mark(options,i);
    lab.querySelectorAll('path').forEach((path,axis) => {
      const points = sample.samples.map((s,t) => (t?'L':'M')+(t*400/(sample.samples.length-1)).toFixed(2)+' '+(31-s[axis]*.063).toFixed(2));
      path.setAttribute('d',points.join(' '));
    });
    lab.querySelector('output').textContent = names[sample.label];
  }
  options.forEach((button,i) => button.onclick = () => draw(i));
  draw(0);
  lab.hidden = false;
  alignLandingAfter(lab);
}).catch(() => { lab.hidden = true; });

const video = page.querySelector('video');
const cues = page.querySelectorAll('[data-cue]');
const cueRow = page.querySelector('.cue-row');
if (video.canPlayType('video/mp4')) {
  cueRow.hidden = false;
  const listen = cueRow.querySelector('[data-listen]');
  let listening = false;
  function stopExcerpt() {
    listening = false;
    listen.setAttribute('aria-pressed','false');
    listen.lastChild.textContent = '听三声';
  }
  listen.onclick = () => {
    if (listening) {
      video.pause();
      stopExcerpt();
      return;
    }
    video.removeEventListener('loadedmetadata',seekToCue);
    listening = true;
    listen.setAttribute('aria-pressed','true');
    listen.lastChild.textContent = '暂停';
    video.currentTime = 2.7;
    video.play().catch(stopExcerpt);
  };
  video.addEventListener('pause',stopExcerpt);
  let pendingCue;
  const seekToCue = () => {
    video.pause();
    video.currentTime = pendingCue;
  };
  cues.forEach((button,i) => {
    button.onclick = () => {
      stopExcerpt();
      // Seek inside the intended frame at 24 fps, away from the rounding boundary.
      pendingCue = Number(button.dataset.cue) + 1/48;
      if (video.readyState < HTMLMediaElement.HAVE_METADATA) {
        video.addEventListener('loadedmetadata',seekToCue,{once:true});
        video.preload = 'auto';
        if (video.networkState !== HTMLMediaElement.NETWORK_LOADING) video.load();
      } else seekToCue();
      mark(cues,i);
    };
  });
  video.addEventListener('timeupdate', () => {
    if (listening && video.currentTime >= 5.5) video.pause();
    mark(cues,[...cues].findIndex(b => Math.abs(video.currentTime-Number(b.dataset.cue)-1/48)<1/48));
  });
  video.addEventListener('error',() => { cueRow.hidden = true; });
}

const film = page.querySelector('.film');
const edits = film.querySelectorAll('.edit-steps button');
const cuts = film.querySelectorAll('.cut');
// Load the adjacent shots once the reader reaches the production story.
if ('IntersectionObserver' in window) {
  const preload = new IntersectionObserver(entries => {
    if (!entries.some(entry => entry.isIntersecting)) return;
    preload.disconnect();
    film.querySelectorAll('.slides img').forEach(img => img.loading = 'eager');
  }, {rootMargin:'250px'});
  preload.observe(film);
}
function selectEdit(index) {
  if (index !== cuts.length-1) video.pause();
  mark(edits,index);
  cuts.forEach((cut,i)=>cut.hidden = i!==index);
}
edits.forEach((button,index) => {
  button.onclick = () => selectEdit(index);
  button.onkeydown = event => {
    if (!['ArrowLeft','ArrowRight'].includes(event.key)) return;
    event.preventDefault();
    const i = (index+(event.key==='ArrowRight'?1:-1)+edits.length)%edits.length;
    edits[i].focus();
    selectEdit(i);
  };
});
selectEdit(0);
film.querySelector('.edit-steps').hidden = false;
