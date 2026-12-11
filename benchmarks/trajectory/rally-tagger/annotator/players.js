'use strict';

const $ = s => document.querySelector(s);
const video = $('video');
const skeleton = $('#skeleton');
const court = $('#court');
const pose = skeleton.getContext('2d');
const map = court.getContext('2d');
const scrub = $('#scrub');
const colors = {'near-1':'#eaed53', 'near-2':'#ffa26b', 'far-1':'#5dd3fb', 'far-2':'#e38cf0'};
const bones = [[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];
let metadata, track, frame = 0, generation = 0, mediaStart = 0;
const short = id => id[0].toUpperCase() + id.at(-1);
const seconds = t => t.toFixed(3) + ' s';

function node(tag, text) {
  const el = document.createElement(tag);
  el.textContent = text;
  return el;
}

async function get(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error('Could not load ' + url);
  return response.json();
}

function error(err) {
  $('#player-error').textContent = err.message;
  $('#player-error').hidden = false;
}

function frameAt(t) {
  t -= mediaStart;
  const times = track.timestamps_s;
  let lo = 0, hi = times.length;
  while (hi - lo > 1) {
    const mid = (hi + lo) >> 1;
    if (times[mid] <= t + .000002) lo = mid;
    else hi = mid;
  }
  return lo;
}

function drawSkeleton(row, color) {
  const [l,t,r,b] = row.box_xyxy_px;
  const weight = track.width / 640;
  pose.strokeStyle = color;
  pose.lineWidth = weight;
  pose.strokeRect(l, t, r - l, b - t);
  pose.beginPath();
  for (const [a,b] of bones) {
    const [x,y,c] = row.keypoints[a], [u,v,d] = row.keypoints[b];
    if (c < .5 || d < .5) continue;
    pose.moveTo(x,y);
    pose.lineTo(u,v);
  }
  pose.stroke();
  pose.font = 'bold ' + 7 * weight + 'px system-ui';
  const x = Math.min(l, track.width - 16 * weight);
  const y = Math.max(9 * weight, t);
  pose.fillStyle = color;
  pose.fillRect(x, y - 9 * weight, 15 * weight, 9 * weight);
  pose.fillStyle = '#121517';
  pose.fillText(short(row.track_id), x + 2 * weight, y - 2 * weight);
}

function courtPoint(x, y) {
  const direction = track.camera_end === 'far' ? 1 : -1;
  return [court.width / 2 + direction * (y - 5.485) * 11,
          court.height / 2 + direction * (x - metadata.net_x) * 11];
}

function line(a, b) {
  map.beginPath();
  map.moveTo(...courtPoint(...a));
  map.lineTo(...courtPoint(...b));
  map.stroke();
}

function drawCourt(rows) {
  map.fillStyle = '#172925';
  map.fillRect(0,0,court.width,court.height);
  map.fillStyle = '#274a46';
  const a = courtPoint(0,0), b = courtPoint(2 * metadata.net_x, 10.97);
  map.fillRect(Math.min(a[0],b[0]), Math.min(a[1],b[1]), Math.abs(a[0]-b[0]), Math.abs(a[1]-b[1]));
  map.strokeStyle = '#dadfdb';
  map.lineWidth = 1.5;
  for (const [a,b] of metadata.lines) line(a,b);
  map.lineWidth = 3;
  map.strokeStyle = '#141b1e';
  line([metadata.net_x,-.8], [metadata.net_x,11.77]);
  for (const row of rows.filter(p => p.visible)) {
    const [x,y] = courtPoint(row.x_m, row.y_m);
    map.beginPath();
    map.arc(x,y,6,0,Math.PI*2);
    map.strokeStyle = colors[row.track_id];
    map.fillStyle = row.position_source === 'ankles' && !row.edge_clipped ? colors[row.track_id] : '#172925';
    map.lineWidth = 2;
    map.fill();
    map.stroke();
  }
}

function show(i) {
  if (!track) return;
  frame = Math.max(0, Math.min(i, track.frames.length - 1));
  const f = track.frames[frame];
  const rows = [...f.near, ...f.far];
  scrub.value = frame;
  $('#time').textContent = seconds(track.timestamps_s[frame]) + '  ·  frame ' + frame;
  pose.clearRect(0,0,skeleton.width,skeleton.height);
  if ($('#show-pose').checked) {
    for (const row of rows) if (row.visible) drawSkeleton(row, colors[row.track_id]);
  }
  drawCourt(rows);
  const legend = $('#player-legend');
  for (const row of rows) {
    const status = legend.querySelector('[data-slot="' + row.track_id + '"]');
    status.textContent = row.visible ?
      row.x_m.toFixed(1) + ', ' + row.y_m.toFixed(1) + ' m · ' +
      ({ankles:'ankles', hips:'hips', box_bottom:'box'})[row.position_source] +
      (row.edge_clipped ? ' · edge' : '') : 'Off-screen / missing';
  }
}

function seek(i) {
  if (!track || video.readyState < 1) return;
  video.pause();
  show(i);
  const times = track.timestamps_s;
  const gap = (times[frame + 1] ?? times[frame] + .004) - times[frame];
  video.currentTime = mediaStart + times[frame] + Math.min(.002, gap / 2);
}

async function select(id) {
  const selected = ++generation;
  video.pause();
  track = null;
  pose.clearRect(0,0,skeleton.width,skeleton.height);
  map.clearRect(0,0,court.width,court.height);
  $('#flags').replaceChildren();
  $('#player-legend').replaceChildren();
  $('#player-error').hidden = true;
  const clip = metadata.clips[id];
  $('#clip-title').textContent = clip.title;
  $('#clip-detail').textContent = clip.detail;
  document.querySelectorAll('#review-clips button').forEach(b => {
    const active = b.dataset.id === id;
    b.classList.toggle('active', active);
    b.setAttribute('aria-pressed', active);
  });

  const data = await get('/players/' + id + '.json');
  if (selected !== generation) return;
  track = data;
  mediaStart = clip.first_pts_s;
  skeleton.width = data.width;
  skeleton.height = data.height;
  $('.tracking-stage').style.aspectRatio = data.width + '/' + data.height;
  scrub.max = data.frames.length - 1;
  for (const {track_id} of clip.tracks) {
    const li = node('li', '');
    const tag = node('strong', short(track_id));
    tag.style.color = colors[track_id];
    const status = node('span','');
    status.dataset.slot = track_id;
    li.append(tag,status);
    $('#player-legend').append(li);
  }
  for (const flag of clip.flags) {
    const button = node('button', seconds(data.timestamps_s[flag.frame]) + ' · ' + short(flag.track_id) + ' · ' + flag.title);
    button.append(node('small', flag.detail));
    button.type = 'button';
    button.onclick = () => seek(flag.frame);
    $('#flags').append(button);
  }
  if (!clip.flags.length) $('#flags').append(node('small', 'No changes above the review thresholds.'));
  video.src = '/video/' + id + '.mp4';
  video.load();
  video.playbackRate = Number($('#rate').value);
  show(0);
}

function toggle() {
  if (!track || video.readyState < 1) return;
  if (video.paused) video.play().catch(error);
  else video.pause();
}

$('#play').onclick = toggle;
$('#prev').onclick = () => seek(frame - 1);
$('#next').onclick = () => seek(frame + 1);
$('#rate').onchange = e => { video.playbackRate = Number(e.target.value); };
$('#show-pose').onchange = () => show(frame);
scrub.oninput = e => seek(Number(e.target.value));
video.onplay = () => { $('#play').textContent = 'Pause'; };
video.onpause = () => { $('#play').textContent = 'Play'; };
video.onended = video.onpause;
video.onloadeddata = () => { if (track) show(frameAt(video.currentTime)); };
video.onseeked = video.onloadeddata;
video.onerror = () => error(new Error('The video could not be played by this browser.'));
if ('requestVideoFrameCallback' in video) {
  const onFrame = (_, display) => {
    if (track && !video.seeking) show(frameAt(display.mediaTime));
    video.requestVideoFrameCallback(onFrame);
  };
  video.requestVideoFrameCallback(onFrame);
} else {
  video.ontimeupdate = video.onloadeddata;
}

document.addEventListener('keydown', e => {
  if (e.altKey || e.metaKey || e.ctrlKey || /^(INPUT|SELECT|BUTTON)$/.test(e.target.tagName)) return;
  if (e.code === 'Space') toggle();
  else if (e.key === 'ArrowLeft') seek(frame - 1);
  else if (e.key === 'ArrowRight') seek(frame + 1);
  else return;
  e.preventDefault();
});

(async () => {
  metadata = await get('/api/clips');
  for (const [id, clip] of Object.entries(metadata.clips)) {
    const b = node('button', clip.title);
    b.dataset.id = id;
    b.onclick = () => select(id).catch(error);
    $('#review-clips').append(b);
  }
  await select(Object.keys(metadata.clips)[0]);
})().catch(error);
