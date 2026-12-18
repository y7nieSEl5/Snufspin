'use strict';

const $ = s => document.querySelector(s);
const $$ = s => Array.from(document.querySelectorAll(s));
const video = $('video');
$('#audio').onclick = () => {
  video.muted = !video.muted;
  $('#audio').textContent = video.muted ? 'Sound off' : 'Sound on';
};
const hitsOnly = () => Boolean(clips?.[id]?.hits_only);
const assisted = () => Boolean(clips?.[id]?.assisted);
const independent = () => Boolean(clips?.[id]?.independent);
const names = {unknown:'Unsure',live:'Live play', dead:'Downtime', hit:'Hit', bounce:'Bounce', net:'Net', note:'Note'};
const isPhase = k => k === 'live' || k === 'dead' || k === 'unknown';
const icons = {
  play:'M7 4L20 12L7 20Z', pause:'M7 5V19M17 5V19',
  next:'M5 5L15 12L5 19ZM19 5V19', back:'M19 5L9 12L19 19ZM5 5V19',
  prev:'M12 6L6 12L12 18M19 6L13 12L19 18', skip:'M5 6L11 12L5 18M12 6L18 12L12 18',
  zoom:'M17 10A7 7 0 1 1 3 10A7 7 0 1 1 17 10M15 15L21 21M7 10H13M10 7V13',
  expand:'M4 9V4H9M15 4H20V9M20 15V20H15M9 20H4V15',
  check:'M4 12L9 17L20 6', export:'M12 3V15M7 10L12 15L17 10M4 15V20H20V15',
  undo:'M9 5L4 10L9 15M4 10H14A6 6 0 0 1 20 16V19', redo:'M15 5L20 10L15 15M20 10H10A6 6 0 0 0 4 16V19',
  keys:'M2 5H22V19H2ZM6 9H6.1M10 9H10.1M14 9H14.1M18 9H18.1M6 12H6.1M10 12H10.1M14 12H14.1M18 12H18.1M8 15.5H16',
  note:'M5 3H19V15L13 21H5ZM13 21V15H19M9 8H15M9 12H12',
  close:'M6 6L18 18M18 6L6 18', trash:'M4 6H20M9 6V3H15V6M6 6L7 21H17L18 6M10 10V17M14 10V17'
};
function icon(key, size = 18) {
  return '<svg aria-hidden="true" width="'+size+'" height="'+size+'" viewBox="0 0 24 24" fill="'+
    (key === 'play' ? 'currentColor' : 'none')+'" stroke="currentColor" stroke-width="'+
    (key === 'pause' ? 4 : 1.8)+'" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[key]+'"/></svg>';
}
$$('[data-icon]').forEach(el => el.innerHTML = icon(el.dataset.icon));
const node = (tag, text = '', cls = '') => {
  const el = document.createElement(tag);
  el.className = cls;
  el.textContent = text;
  return el;
};
let clips, state, id, times, duration, frame = 0, selected, filter = 'all';
let undo = [], redo = [], dirty = false, saving, failed = false, toastTimer;
const draft = () => state.clips[id];
const marks = () => draft().marks;
const boundaries = () => marks().filter(m => isPhase(m.kind));
const hits = () => marks().filter(m => m.kind === 'hit');
const phase = f => boundaries().filter(m => m.frame <= f).at(-1)?.kind;
const elapsed = f => times[f] ?? duration;
const percent = t => (100 * t / duration) + '%';
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const clock = t => {
  const ms = Math.round(t * 1000);
  return String(Math.floor(ms / 60000)).padStart(2,'0') + ':' +
    String(Math.floor(ms / 1000) % 60).padStart(2,'0') + '.' + String(ms % 1000).padStart(3,'0');
};
function frameAt(t) {
  let lo = 0, hi = times.length;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (times[mid] <= t + 0.000002) lo = mid;
    else hi = mid;
  }
  return lo;
}
function toast(message) {
  $('#message').textContent = message;
  $('#message').hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('#message').hidden = true, 3500);
}
function modal(title, content, actions = []) {
  pause();
  $('h2').textContent = title;
  $('#body').innerHTML = content;
  $('#choices').replaceChildren();
  for (const [label, action, primary] of actions) {
    const button = node('button', label, primary ? 'primary' : '');
    button.onclick = () => { $('#dialog').close(); action(); };
    $('#choices').append(button);
  }
  $('#dialog').showModal();
}
$('#dismiss').onclick = () => $('#dialog').close();
$('#keys').onclick = () => modal('Keyboard shortcuts', [
  ['Play / pause','Space'], ['Step one frame','←','→'], ['Jump one second','Shift','← / →'],
  ...(hitsOnly() ? [] : [independent() ? ['Unsure until next state','U'] : ['Next WASB detection / confirm first clean after hit','J','V']]),
  ['Previous / next mark','[',']'], ...(hitsOnly() ? [] : [['Live play / downtime','L','D']]), ['Hit · unknown / near / far','H','1','2'],
  ...(assisted() ? [['Move selected mark here','Enter'],['Note','M']] : [['Bounce / net / note','B','N','M']]), ['Zoom in or reset','Z'], ['Delete selected mark','Delete'],
  ['Undo / redo','⌘ Z','⇧ ⌘ Z'], ['Close details','Esc']
].map(([title,...keys]) => '<div class="shortcut"><span>'+title+'</span>'+keys.map(k => '<kbd>'+k+'</kbd>').join('')+'</div>').join('') +
  '<p style="margin-top:15px">Click the video to zoom toward the ball. Drag to pan. Type a frame number and press Enter to jump.</p>');

async function post(path) {
  const response = await fetch('/api/'+path, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(state)});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}
function status(label, error = false) {
  const el = $('#saved');
  el.classList.toggle('error', error);
  el.disabled = !error;
  el.innerHTML = label === 'Saved' ? icon('check',15)+'Saved' : label;
  el.title = error ? 'Retry saving' : 'Autosaved on this computer';
}
function save() {
  dirty = true;
  if (saving) return saving;
  status('Saving…');
  failed = false;
  saving = (async () => {
    try {
      while (dirty) {
        dirty = false;
        state.revision = (await post('save')).revision;
      }
      status('Saved');
    } catch (error) {
      dirty = failed = true;
      status('Retry save', true);
      toast(error.message);
    } finally { saving = null; }
  })();
  return saving;
}
$('#saved').onclick = save;
window.addEventListener('pagehide', () => { if (id) remember(); });
window.addEventListener('beforeunload', e => {
  if (dirty || saving) { e.preventDefault(); e.returnValue = ''; }
});
function download(filename, payload) {
  const a = node('a');
  a.download = filename;
  a.href = URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)+'\n'],{type:'application/json'}));
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}
$('#exportBtn').onclick = () => {
  const done = Object.values(state.clips).filter(c=>c.done).length;
  const actions = [['Download draft', () => download('rally-session.json',state)]];
  if (done === Object.keys(clips).length) actions.push(['Export labels', async () => {
    if (saving) await saving;
    if (failed) return toast('Retry saving before exporting.');
    try {
      const result = await post('export');
      download('reviewed.json', result.reviews);
      toast('Saved reviewed.json and marks.jsonl in the annotations folder.');
    } catch (e) { toast(e.message); }
  }, true]);
  modal('Export annotations', '<p>'+done+' of '+Object.keys(clips).length+' clips finished. Your draft is saved on this computer as you edit.</p><p>' +
    (done === Object.keys(clips).length ? 'Export writes reviewed.json and marks.jsonl beside the saved draft. You also get a copy of reviewed.json in Downloads.' :
      'Finish each full clip to export benchmark labels. You can download a backup of your draft at any time.') + '</p>',actions);
};

function remember() {
  localStorage.setItem('rally.clip',id);
  localStorage.setItem('rally.frame.'+id, String(frame));
}
function drawFrame(f) {
  frame = clamp(f,0,times.length-1);
  showPoint();
  $('#time').textContent = clock(times[frame]);
  if (document.activeElement !== $('#frame')) $('#frame').value = frame;
  const kind = phase(frame);
  $('#badge').dataset.kind = kind || '';
  $('#badge span').textContent = hitsOnly() ? 'Review' : names[kind] || 'Unmarked';
  if (assisted()) {
    const near = hits().find(m => times[frame] >= times[m.frame] && times[frame]-times[m.frame] < .18);
    if (near && hitsOnly()) $('#badge').dataset.kind = 'live';
    if (near) $('#badge span').textContent += ' · Hit #' + near.frame;
  }
  $('#needle').style.left = percent(times[frame]);
  $('#timeline').setAttribute('aria-valuenow',frame);
  $('#move').hidden = !selected || frame === selected.frame;
  $('#move').textContent = 'Move to frame '+frame;
  $$('.mark').forEach(el => el.classList.toggle('current',Number(el.dataset.frame) === frame));
}
function seek(f) {
  video.pause();
  drawFrame(f);
  // Midpoints avoid browser rounding onto the preceding presentation time.
  if (video.readyState >= 1) video.currentTime = (times[frame]+elapsed(frame+1))/2;
  remember();
}
function pause() { if (id && !video.paused) seek(frame); }
function play() {
  if (!video.paused) return pause();
  if (frame === times.length-1) seek(0);
  video.play().catch(e => toast(e.message));
}
function tick(_, meta) {
  if (!video.paused && !video.seeking && times) drawFrame(frameAt(meta.mediaTime));
  video.requestVideoFrameCallback(tick);
}
if ('requestVideoFrameCallback' in video) video.requestVideoFrameCallback(tick);
else video.ontimeupdate = () => { if (!video.paused) drawFrame(frameAt(video.currentTime)); };
video.onloadedmetadata = () => {
  video.playbackRate = Number($('#speed').value);
  seek(frame);
};
video.onloadeddata = () => $('#loading').hidden = true;
video.onerror = () => { $('#loading').hidden = false; $('#loading').textContent = 'Video unavailable. Check the local server or try Chrome.'; };
video.onplay = () => { $('#play').innerHTML = icon('pause'); $('#play').setAttribute('aria-label','Pause'); };
video.onpause = () => { $('#play').innerHTML = icon('play'); $('#play').setAttribute('aria-label','Play'); remember(); };
video.onended = () => seek(times.length-1);
$('#play').onclick = play;
$('#back').onclick = () => seek(frame-1);
$('#next').onclick = () => seek(frame+1);
$('#speed').onchange = e => { video.playbackRate = Number(e.target.value); e.target.blur(); };
$('#frame').onfocus = e => { pause(); e.target.select(); };
$('#frame').onchange = e => {
  seek(/^\d+$/.test(e.target.value) ? +e.target.value : frame);
  e.target.value = frame;
};
$('#frame').onblur = e => e.target.value = frame;
$('#frame').onkeydown = e => {
  if (e.key === 'Enter') e.target.blur();
  if (e.key === 'Escape') { e.target.value = frame; e.target.blur(); }
};
$('#expand').onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
function jump(direction) {
  const list = marks().filter(m => (m.frame-frame)*direction > 0 &&
    (!assisted() || filter === 'all' || filter === m.kind || (filter === 'phase' && isPhase(m.kind))));
  const m = direction === 1 ? list[0] : list.at(-1);
  if (m) select(m);
  else seek(direction === 1 ? times.length-1 : 0);
}
$('#prevMark').onclick = () => jump(-1);
$('#nextMark').onclick = () => jump(1);

const picture = $('#picture');
let zoom = 1, dx = 0, dy = 0, drag;
function showPoint() {
  const points = clips?.[id]?.points;
  const enabled = points && selected?.kind === 'hit' && !draft().done;
  const xy = enabled && points[frame];
  $('#verify').hidden = !enabled;
  $('#point').hidden = !xy;
  if (!enabled) return;
  $('#clearOnset').hidden = selected.onset == null;
  $('#onset').textContent = selected.onset == null ? 'First clean · V' : 'Verified #' + selected.onset;
  $('#onset').disabled = !xy || frame < selected.frame;
  if (!xy || !video.videoWidth) return;
  const scale = Math.min(video.clientWidth/video.videoWidth, video.clientHeight/video.videoHeight);
  const x = video.clientWidth/2 + (xy[0]-0.5)*video.videoWidth*scale;
  const y = video.clientHeight/2 + (xy[1]-0.5)*video.videoHeight*scale;
  $('#point').style.left = (dx + zoom*x)+'px';
  $('#point').style.top = (dy + zoom*y)+'px';
}
video.addEventListener('loadeddata',showPoint);
new ResizeObserver(showPoint).observe(video);
$('#nextPoint').onclick = () => {
  if ($('#verify').hidden) return;
  pause();
  const start = Math.max(frame+1,selected.frame);
  const next = times.findIndex((t,i) => i >= start && clips[id].points[i]);
  if (next < 0 || hits().some(h=>h.frame > selected.frame && h.frame <= next))
    return toast('No further detection before the next hit.');
  seek(next);
};
$('#onset').onclick = () => {
  if ($('#verify').hidden || $('#onset').disabled) return;
  pause();
  if (hits().some(h=>h.frame > selected.frame && h.frame <= frame))
    return toast('Choose a detection before the next hit.');
  record();
  selected.onset = frame;
  commit();
};
$('#clearOnset').onclick = () => {
  record();
  delete selected.onset;
  commit();
};

function position() {
  dx = clamp(dx,(1-zoom)*picture.clientWidth,0);
  dy = clamp(dy,(1-zoom)*picture.clientHeight,0);
  video.style.transform = 'translate('+dx+'px,'+dy+'px) scale('+zoom+')';
  showPoint();
  picture.style.cursor = zoom === 1 ? 'zoom-in' : 'grab';
  $('#resetZoom').hidden = zoom === 1;
}
function magnify(level,x=picture.clientWidth/2,y=picture.clientHeight/2) {
  dx = x-(x-dx)*level/zoom;
  dy = y-(y-dy)*level/zoom;
  zoom = level;
  position();
}
picture.onpointerdown = e => {
  picture.setPointerCapture(e.pointerId);
  drag = {x:e.clientX, y:e.clientY, dx, dy};
};
picture.onpointermove = e => {
  if (drag && zoom > 1) { dx = drag.dx+e.clientX-drag.x; dy = drag.dy+e.clientY-drag.y; position(); }
};
picture.onpointerup = e => {
  if (drag && Math.hypot(e.clientX-drag.x,e.clientY-drag.y) < 5)
    magnify(zoom === 1 ? 2.5 : 1,e.offsetX,e.offsetY);
  drag = null;
};
picture.onpointercancel = () => drag = null;
$('#resetZoom').onclick = () => magnify(1);
$('#zoom').onclick = () => magnify(zoom === 1 ? 2 : zoom === 2 ? 4 : 1);
window.onresize = position;

const timeline = $('#timeline');
function scrub(e) {
  const r = timeline.getBoundingClientRect();
  const t = clamp((e.clientX-r.left)/r.width,0,1)*duration;
  if (timeline.hasPointerCapture(e.pointerId)) seek(frameAt(t));
  $('#hover').hidden = false;
  $('#hover').style.left = clamp(e.clientX-r.left,35,r.width-35)+'px';
  $('#hover').textContent = clock(times[frameAt(t)]);
}
timeline.onpointerdown = e => { timeline.setPointerCapture(e.pointerId); scrub(e); };
timeline.onpointermove = scrub;
timeline.onpointerleave = () => $('#hover').hidden = true;
timeline.onpointerup = () => $('#hover').hidden = true;

function drawTimeline() {
  $('#bands').replaceChildren();
  $('#pins').replaceChildren();
  const states = boundaries();
  let dead = 0;
  states.forEach((m,i) => {
    const end = states[i+1]?.frame ?? times.length;
    const band = node('div');
    band.dataset.kind = m.kind;
    band.style.left = percent(times[m.frame]);
    band.style.width = percent(elapsed(end)-times[m.frame]);
    $('#bands').append(band);
    if (m.kind === 'dead') dead += elapsed(end)-times[m.frame];
  });
  for (const m of marks().filter(m => !isPhase(m.kind))) {
    const pin = node('div');
    pin.dataset.kind = m.kind;
    pin.style.left = percent(times[m.frame]);
    $('#pins').append(pin);
  }
  $('#downtime').textContent = dead.toFixed(1)+' s downtime';
  $('#hits').textContent = hits().length+(hits().length === 1 ? ' hit' : ' hits');
}
function drawNav() {
  $('#clips').replaceChildren();
  for (const [key,clip] of Object.entries(clips)) {
    const c = state.clips[key];
    const button = node('button',clip.title);
    button.prepend(node('i'));
    button.classList.toggle('active',key === id);
    button.classList.add(c.done ? 'done' : c.marks.length ? 'started' : 'new');
    button.title = c.done ? 'Finished' : c.marks.length ? 'In progress' : 'Not started';
    button.setAttribute('aria-pressed',key === id);
    button.onclick = () => { if (id !== key) openClip(key); };
    $('#clips').append(button);
  }
}
function openClip(key) {
  pause();
  id = key;
  document.body.classList.toggle('independent',independent());
  $('.tools [data-kind=unknown]').hidden = !independent();
  if (assisted()) {
    $('.brand').lastChild.textContent = 'Assisted review';
    $$('.tools [data-kind=bounce], .tools [data-kind=net]').forEach(b => b.hidden = true);
    $('#move').title = 'Move selected mark to this frame (Enter)';
    $('.rail-head h1').textContent = 'Corrections';
  }
  if (hitsOnly()) {
    $$('.tools [data-kind=live], .tools [data-kind=dead], .tools b, [data-filter=phase], #downtime').forEach(el => el.hidden = true);
    $('.brand').lastChild.textContent = 'Hit review';
  }
  $('#audio').hidden = !clips[id].audio;
  times = clips[id].times;
  duration = times.at(-1)*2-times.at(-2);
  selected = null;
  undo = []; redo = []; filter = 'all';
  frame = clamp(Number(localStorage.getItem('rally.frame.'+id)) || 0,0,times.length-1);
  magnify(1);
  $('#loading').hidden = false;
  $('#loading').textContent = 'Opening clip…';
  video.src = '/video/'+id+'.mp4';
  $('#scale').replaceChildren();
  for (let i=0; i<=60; i++) {
    const tick = node('div');
    tick.style.left = (i/60*100)+'%';
    if (i%10===0) { tick.className = 'major'; tick.append(node('span',clock(duration*i/60).slice(0,5))); }
    $('#scale').append(tick);
  }
  timeline.setAttribute('aria-valuemax',times.length-1);
  render();
  remember();
}

function markName(m) {
  if (m.kind === 'hit') return [m.side, m.stroke || 'Hit', m.onset != null ? '✓' : ''].filter(Boolean).join(' ');
  if (m.kind === 'note' && m.note) return m.note;
  return names[m.kind];
}
function drawLog(scroll = false) {
  const log = $('#log');
  const oldTop = log.scrollTop;
  log.replaceChildren();
  $('#count').textContent = marks().length;
  $$('[data-filter]').forEach(b => b.classList.toggle('chosen',b.dataset.filter === filter));
  const visible = marks().filter(m => filter === 'all' || filter === m.kind || (filter === 'phase' && isPhase(m.kind)));
  if (!visible.length) {
    const empty = node('div','','empty');
    if (!marks().length) {
      empty.innerHTML = '<strong>Start at frame 0</strong><p>Choose the state you see. It stays in effect until you change it.</p>'+
        '<p><kbd>L</kbd> Live play &nbsp; <kbd>D</kbd> Downtime</p><p>Mark every racket contact with <kbd>H</kbd> or use <kbd>1</kbd> near and <kbd>2</kbd> far. A hit starts live play automatically.</p>'+
        '<p>Use ← and → to fine-tune the frame. Click the video to zoom.</p><p>Mark bounces (B) and net contacts (N). ' + (clips[id].points ? 'After marking a hit, check the ring on that frame. J steps to the next WASB point. Press V on the first clean outgoing ball. Leave it blank if unsure.' : '') + '</p>';
      if (independent()) empty.innerHTML = '<strong>Start at frame 0</strong><p><kbd>L</kbd> Live · <kbd>D</kbd> Dead · <kbd>U</kbd> Unsure</p><p>Mark each change of state yourself. Include serve starts and the end of play. Keep intentional second bounces live. Use dead for retrieval, loose balls and waiting.</p><p><kbd>H</kbd> Hit · <kbd>B</kbd> Bounce · <kbd>N</kbd> Net</p><p>Hits never set a state. Add notes with M for drills, extra balls or occlusions. Use arrows to step and click to zoom.</p>';
      if (hitsOnly()) empty.innerHTML = '<strong>No hits marked</strong><p>Press H at any missing racket contact, including the serve. Use the arrows to step one frame.</p>';
      const start = node('button','Go to frame 0');
      start.onclick = () => seek(0);
      empty.append(start);
    } else empty.textContent = 'No '+(filter === 'hit' ? 'hits' : 'play states')+' yet.';
    log.append(empty);
  }
  for (const m of visible) {
    const button = node('button','','mark');
    button.dataset.kind = m.kind;
    button.dataset.frame = m.frame;
    button.classList.toggle('selected', m === selected);
    button.classList.toggle('current', m.frame === frame);
    button.title = m.note || 'Jump to frame '+m.frame;
    button.append(node('i'),node('time',clock(times[m.frame])),node('span',markName(m)+(m.uncertain ? ' ~' : ''),'name'),node('small','#'+m.frame));
    button.onclick = () => select(m);
    log.append(button);
  }
  log.scrollTop = oldTop;
  if (scroll) $('.mark.selected')?.scrollIntoView({block:'nearest'});
}
function render(scroll = false) {
  drawNav(); drawTimeline(); drawLog(scroll); drawFrame(frame);
  const done = draft().done;
  $$('.tools button').forEach(b => b.disabled = done);
  $('#finish').innerHTML = done ? icon('check')+'Finished · Edit clip' : 'Finish clip '+icon('check');
  $('#undo').disabled = done || !undo.length;
  $('#redo').disabled = done || !redo.length;
  $('#editor').hidden = !selected || done;
  if (selected && !done) {
    $('#editTitle').textContent = names[selected.kind]+' · #'+selected.frame+(selected.automatic ? ' · Auto' : '');
    $('#remove').disabled = !!selected.automatic;
    $('#remove').title = selected.automatic ? 'This start follows the hit. Edit the hit to change it.' : 'Delete mark';
    $('#hitFields').hidden = hitsOnly() || selected.kind !== 'hit';
    $('#details').hidden = isPhase(selected.kind);
    $('#side').value = selected.side || '';
    $('#stroke').value = selected.stroke || '';
    $('#uncertain').checked = !!selected.uncertain;
    $('#note').value = selected.note || '';
  }
}
function select(m) {
  selected = m;
  seek(m.frame);
  render(true);
}
$$('[data-filter]').forEach(b => b.onclick = () => { filter = b.dataset.filter; drawLog(); });
function snapshot() { return JSON.stringify(marks()); }
function record() {
  undo.push(snapshot());
  if (undo.length > 150) undo.shift();
  redo = [];
}
function commit() {
  // Rebuild inferred starts after moving or deleting a hit. Explicit state
  // changes, including a point that started before the first visible hit, win.
  const ordered = marks().filter(m => !m.automatic).sort((a,b) =>
    a.frame-b.frame || Number(isPhase(b.kind))-Number(isPhase(a.kind)));
  draft().marks = [];
  let current;
  for (const m of ordered) {
    if (isPhase(m.kind)) current = m.kind;
    if (!hitsOnly() && !independent() && m.kind === 'hit' && current !== 'live') {
      marks().push({kind:'live',frame:m.frame,automatic:true});
      current = 'live';
    }
    marks().push(m);
  }
  for (const hit of hits()) {
    if (hits().some(other => other.frame > hit.frame && other.frame <= hit.onset))
      delete hit.onset;
  }
  render(true);
  save();
}
function restore(from,to) {
  if (draft().done || !from.length) return;
  to.push(snapshot());
  draft().marks = JSON.parse(from.pop());
  selected = null;
  commit();
}
$('#undo').onclick = () => restore(undo,redo);
$('#redo').onclick = () => restore(redo,undo);
function add(kind,side='') {
  if (!state || draft().done) return;
  pause();
  filter = 'all';
  const existing = marks().find(m => m.frame === frame && (m.kind === kind || isPhase(m.kind) && isPhase(kind)));
  if (existing?.kind === kind && !existing.automatic && (!side || existing.side === side)) return select(existing);
  if (independent() && kind === 'hit' && phase(frame) === 'dead') return toast('Set Live or Unsure first. The hit will not change the state.');
  if (kind === 'dead' && hits().some(m => m.frame === frame)) return toast('Move the hit or start downtime one frame later.');
  record();
  if (!independent() && kind === 'hit') {
    draft().marks = marks().filter(m => m.frame !== frame || m.kind !== 'dead');
  }
  if (existing) {
    selected = existing;
    selected.kind = kind;
    delete selected.automatic;
  } else {
    selected = {kind,frame};
    marks().push(selected);
  }
  if (side) selected.side = side;
  commit();
  if (kind === 'note') $('#note').focus();
}
$$('.tools button').forEach(b => b.onclick = () => add(b.dataset.kind));
$('#closeEdit').onclick = () => { selected = null; render(); };
$('#remove').onclick = () => {
  if (!selected || draft().done) return;
  record();
  draft().marks = marks().filter(m => m !== selected);
  selected = null;
  commit();
};
$('#move').onclick = () => {
  if (!selected || draft().done || selected.frame === frame) return;
  const phaseMark = isPhase(selected.kind);
  if (marks().some(m => m.frame === frame && (m.kind === selected.kind || phaseMark && isPhase(m.kind))))
    return toast('That frame already has a mark of this kind.');
  if ((selected.kind === 'dead' && hits().some(m => m.frame === frame)) ||
      (selected.kind === 'hit' && boundaries().some(m => m.frame === frame && m.kind === 'dead')))
    return toast('A hit and the start of downtime must be on different frames.');
  record();
  delete selected.automatic;
  delete selected.onset;
  selected.frame = frame;
  commit();
};
for (const key of ['side','stroke','uncertain','note']) {
  const field = $('#'+key);
  let inNote = false;
  field.onblur = () => { inNote = false; };
  field.oninput = () => {
    if (!selected || draft().done) return;
    if (!inNote) record();
    if (key === 'note') inNote = true;
    selected[key] = key === 'uncertain' ? field.checked : field.value;
    drawLog();
    $('#undo').disabled = false;
    $('#redo').disabled = true;
    save();
  };
  if (key !== 'note') field.onchange = () => field.blur();
}
$('#finish').onclick = () => {
  pause();
  if (draft().done) { draft().done = false; render(); save(); return; }
  if (!hitsOnly() && !phase(0)) { seek(0); return toast('Choose a play state for frame 0.'); }
  const conflict = !hitsOnly() && hits().find(m => phase(m.frame) !== 'live' && phase(m.frame) !== 'unknown');
  if (conflict) { select(conflict); return toast('This hit falls in downtime. Set Live play here or move the mark.'); }
  modal('Finish '+clips[id].title+'?', '<p>'+$('#hits').textContent+(hitsOnly() ? '' : ' · '+$('#downtime').textContent)+
    '</p><p>'+(hitsOnly() ? 'Confirm you checked all racket contacts, including serves, and corrected any missing or extra hits. ' : assisted() ? 'Confirm you watched the entire clip, corrected hits and play states, and added missing hits. ' :
      'Confirm you reviewed the entire clip, marked hits, bounces and nets, and checked the play states through the last frame. ')+(hitsOnly() || independent() ? 'Approximate hits are saved but excluded from timing scores.' : 'Approximate hits still count.')+'</p>',
    [['Keep editing',()=>{}],['Confirm full clip',() => {
      draft().done = true;
      selected = null;
      render();
      save();
      toast(Object.values(state.clips).every(c=>c.done) ? 'All clips finished. Export your labels.' : 'Clip finished. Select the next clip above.');
    },true]]);
};
document.addEventListener('keydown', e => {
  if (!state || $('#dialog').open || e.altKey) return;
  const key = e.key.toLowerCase();
  if (e.target.matches('input,select')) {
    if (e.target.id !== 'frame' && (key === 'escape' || key === 'enter')) e.target.blur();
    return;
  }
  if (e.ctrlKey || e.metaKey) {
    if (key === 'z') { e.preventDefault(); (e.shiftKey ? $('#redo') : $('#undo')).click(); }
    return;
  }
  if (e.repeat && !['arrowleft','arrowright'].includes(key)) {
    if (key === ' ') e.preventDefault();
    return;
  }
  const actions = {
    ' ': play, arrowleft:()=>seek(e.shiftKey ? frameAt(times[frame]-1) : frame-1),
    arrowright:()=>seek(e.shiftKey ? frameAt(times[frame]+1) : frame+1),
    home:()=>seek(0),end:()=>seek(times.length-1),'[':()=>jump(-1),']':()=>jump(1),
    u:()=>{
      if (independent()) return add('unknown');
      if (!clips[id].points) return;
      if (draft().done) return toast('Click Finished · Edit clip first.');
      const list = hits().filter(m=>m.onset == null && m !== selected);
      const next = list.find(m=>m.frame > (selected?.frame ?? -1)) || list[0];
      if (!next) return toast('No other unverified hits in this clip.');
      filter = 'hit';
      select(next);
    },
    j:()=>$('#nextPoint').click(),v:()=>$('#onset').click(),
    l:()=>add('live'),d:()=>add('dead'),h:()=>add('hit'),'1':()=>add('hit','Near'),'2':()=>add('hit','Far'),
    b:()=>add('bounce'),n:()=>add('net'),m:()=>add('note'),z:()=>$('#zoom').click(),
    delete:()=>$('#remove').click(),backspace:()=>$('#remove').click(),escape:()=>$('#closeEdit').click(),
    '?':()=>$('#keys').click()
  };
  if (hitsOnly()) { delete actions.l; delete actions.d; delete actions.u; }
  if (assisted()) {
    delete actions.b;
    delete actions.n;
    if (selected && !draft().done && selected.frame !== frame) actions.enter = () => $('#move').click();
  }
  if (Object.hasOwn(actions,key)) { e.preventDefault(); actions[key](); }
});
async function init() {
  const response = await fetch('/api/session');
  ({clips,state} = await response.json());
  const last = localStorage.getItem('rally.clip');
  openClip(Object.hasOwn(clips,last) ? last : Object.keys(clips)[0]);
  status('Saved');
  if (assisted() && !state.clips[id].done && state.revision === 1)
    toast(hitsOnly() ? 'Only correct hits. H adds, Delete removes, arrows step and Enter moves the selected hit.' : 'Check hits and play states. Use [ and ] to jump, arrows to step and Enter to move a mark.');
}
init().catch(e => { $('#loading').textContent = 'Could not open session. '+e.message; });
