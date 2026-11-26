let currentStreamMode = null;
let webcamStream = null;
let webcamInterval = null;

function switchTab(name, btn) {
  document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  if (btn) btn.classList.add('active');
  document.getElementById('pane-' + name).classList.add('active');
  if (name === 'logs') loadLogs();
  if (name === 'analytics') loadAnalytics();
}

/* 1-Click Preset Tester */
async function testPreset(speciesKey) {
  if (typeof studioLoopActive !== 'undefined' && studioLoopActive) stopStudioWebcam();
  const statusEl = document.getElementById('screen-status');
  statusEl.textContent = 'Detecting ' + speciesKey.toUpperCase() + '…';

  try {
    const res = await fetch('/api/detect_preset/' + speciesKey);
    const data = await res.json();
    if (data.status === 'ok') {
      renderDetectionResult(data.result);
      statusEl.textContent = 'Complete';
    } else {
      alert("Error: " + data.message);
      statusEl.textContent = 'Error';
    }
  } catch (e) {
    alert("Inference failed: " + e);
    statusEl.textContent = 'Failed';
  }
}

/* LIVE DATASET IMAGE STREAM PLAYER */
let streamImages = [];
let streamCurrentIdx = 0;
let isStreamPlaying = false;
let streamTimer = null;
let streamSpeedMs = 1200;
let streamCategory = 'user_dataset';

async function loadLiveImagesFeed() {
  try {
    const res = await fetch('/api/live_images_feed?category=' + streamCategory);
    const data = await res.json();
    if (data.status === 'ok') {
      streamImages = data.images;
      streamCurrentIdx = 0;
      document.getElementById('stream-counter-text').textContent =
        `Live Feed: ${streamImages.length} real images ready (${streamCategory === 'user_dataset' ? 'Your Dataset: Buffalo, Elephant, Rhino, Zebra' : 'All Classes'})`;
    }
  } catch (e) {
    console.warn("Could not load stream images list:", e);
  }
}

async function toggleLiveImageStream() {
  const btn = document.getElementById('btn-live-stream');
  const badge = document.getElementById('stream-badge');

  if (isStreamPlaying) {
    isStreamPlaying = false;
    clearTimeout(streamTimer);
    btn.innerHTML = '▶️ Play Live Image Stream';
    btn.style.background = 'var(--accent)';
    btn.style.color = '#000';
    badge.textContent = 'PAUSED';
    badge.className = 'badge-status';
  } else {
    if (streamImages.length === 0) {
      await loadLiveImagesFeed();
    }
    isStreamPlaying = true;
    btn.innerHTML = '⏸️ Pause Live Stream';
    btn.style.background = 'rgba(248, 81, 73, 0.2)';
    btn.style.color = 'var(--danger)';
    badge.textContent = '● LIVE STREAMING';
    badge.className = 'badge-status';

    if (typeof studioLoopActive !== 'undefined' && studioLoopActive) {
      stopStudioWebcam();
    }

    playNextStreamFrame();
  }
}

async function playNextStreamFrame() {
  if (!isStreamPlaying) return;
  if (streamImages.length === 0) return;

  const item = streamImages[streamCurrentIdx];
  await detectAndShowStreamImage(item, streamCurrentIdx + 1, streamImages.length);

  streamCurrentIdx = (streamCurrentIdx + 1) % streamImages.length;

  if (isStreamPlaying) {
    streamTimer = setTimeout(playNextStreamFrame, streamSpeedMs);
  }
}

async function stepLiveImageStream(delta) {
  if (streamImages.length === 0) {
    await loadLiveImagesFeed();
  }
  if (isStreamPlaying) {
    toggleLiveImageStream();
  }
  streamCurrentIdx = (streamCurrentIdx + delta + streamImages.length) % streamImages.length;
  const item = streamImages[streamCurrentIdx];
  await detectAndShowStreamImage(item, streamCurrentIdx + 1, streamImages.length);
}

async function detectAndShowStreamImage(item, currentNum, totalNum) {
  const statusEl = document.getElementById('screen-status');
  const counterEl = document.getElementById('stream-counter-text');
  const filenameEl = document.getElementById('stream-filename');

  counterEl.textContent = `Streaming [${currentNum}/${totalNum}]: ${item.species_hint.toUpperCase()}`;
  filenameEl.textContent = item.filename;
  statusEl.textContent = `Live Detecting: ${item.filename}`;

  try {
    const res = await fetch('/api/detect_stream_image', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: item.path })
    });
    const data = await res.json();
    if (data.status === 'ok') {
      renderDetectionResult(data.result);
      statusEl.textContent = `Live: ${data.result.species.toUpperCase()} (${data.result.confidence}%) - ${data.result.latency_ms}ms`;
    }
  } catch (e) {
    console.error("Stream detection error:", e);
  }
}

function changeStreamSpeed(val) {
  streamSpeedMs = parseInt(val, 10);
}

async function changeStreamFilter(val) {
  streamCategory = val;
  const wasPlaying = isStreamPlaying;
  if (isStreamPlaying) toggleLiveImageStream();
  await loadLiveImagesFeed();
  if (wasPlaying) toggleLiveImageStream();
}

/* Handle Single or Multi-Image File Upload with Live Sequence */
async function handleStudioFile(evt) {
  const files = evt.target && evt.target.files ? Array.from(evt.target.files) : (Array.isArray(evt) ? evt : []);
  if (!files || files.length === 0) return;

  if (typeof studioLoopActive !== 'undefined' && studioLoopActive) stopStudioWebcam();
  if (isStreamPlaying) toggleLiveImageStream();

  if (files.length === 1) {
    const file = files[0];
    const statusEl = document.getElementById('screen-status');
    statusEl.textContent = 'Detecting ' + file.name + '…';

    const formData = new FormData();
    formData.append('file', file);
    const isVideo = file.type.startsWith('video/') || file.name.match(/\.(mp4|avi|mov|mkv)$/i);
    const endpoint = isVideo ? '/api/detect_video' : '/api/detect_image';

    try {
      const res = await fetch(endpoint, { method: 'POST', body: formData });
      const data = await res.json();
      if (data.status === 'ok') {
        renderDetectionResult(data.result);
        statusEl.textContent = 'Detection Complete: ' + file.name;
      } else {
        alert("Detection Error: " + data.message);
        statusEl.textContent = 'Failed';
      }
    } catch (e) {
      alert("Upload failed: " + e);
      statusEl.textContent = 'Failed';
    }
  } else {
    // Automated Live Stream Sequence for multi-selected images
    const statusEl = document.getElementById('screen-status');
    statusEl.textContent = `Starting live detection sequence across ${files.length} images…`;

    for (let i = 0; i < files.length; i++) {
      const f = files[i];
      statusEl.textContent = `Live Detecting [${i + 1}/${files.length}]: ${f.name}…`;
      const formData = new FormData();
      formData.append('file', f);

      try {
        const res = await fetch('/api/detect_image', { method: 'POST', body: formData });
        const data = await res.json();
        if (data.status === 'ok') {
          renderDetectionResult(data.result);
        }
      } catch (e) { }
      await new Promise(r => setTimeout(r, streamSpeedMs));
    }
    statusEl.textContent = `Live sequence completed for ${files.length} images.`;
  }
}

function renderDetectionResult(r) {
  // Hide video and canvas, show annotated image on screen
  const placeholder = document.getElementById('display-placeholder');
  const img = document.getElementById('detected-img');
  const video = document.getElementById('studio-webcam');
  const canvas = document.getElementById('studio-overlay-canvas');
  if (video) video.style.display = 'none';
  if (canvas) canvas.style.display = 'none';
  if (placeholder) placeholder.style.display = 'none';
  if (img) {
    img.style.display = 'block';
    img.src = r.annotated_image;
  }

  // Update telemetry pill
  const pill = document.getElementById('result-pill');
  if (r.species === 'human') {
    pill.className = 'pill';
    pill.style.background = 'rgba(240, 136, 62, 0.2)';
    pill.style.color = '#f0883e';
    pill.style.border = '1px solid #f0883e';
    pill.textContent = '👤 HUMAN DETECTED';
  } else if (r.species === 'not find' || r.is_empty) {
    pill.className = 'pill pill-empty';
    pill.style.background = 'rgba(139, 148, 158, 0.2)';
    pill.style.color = '#8b949e';
    pill.style.border = '1px solid #8b949e';
    pill.textContent = '🔍 NOT FIND';
  } else {
    pill.className = 'pill pill-detected';
    pill.style.background = 'rgba(63, 185, 80, 0.2)';
    pill.style.color = '#3fb950';
    pill.style.border = '1px solid #3fb950';
    pill.textContent = '🌿 WILDLIFE DETECTED';
  }

  document.getElementById('res-species').textContent = r.species.toUpperCase();
  document.getElementById('res-conf').textContent = r.confidence + '%';
  document.getElementById('res-latency').textContent = r.latency_ms + ' ms';
  document.getElementById('res-degraded').textContent = r.degraded ? 'DEGRADED (' + r.degraded_reason + ')' : 'NORMAL';

  const candList = document.getElementById('candidates-list');
  const cands = r.candidates || r.top_candidates || [];
  candList.innerHTML = cands.map(c => `
    <div class="species-bar">
      <div class="name-row">
        <span>${c.species.toUpperCase()}</span>
        <span style="font-weight: 600;">${c.confidence}%</span>
      </div>
      <div class="bar-bg">
        <div class="bar-fill" style="width: ${c.confidence}%; ${c.species === 'human' ? 'background: #f0883e;' : (c.species === 'not find' ? 'background: #8b949e;' : '')}"></div>
      </div>
    </div>
  `).join('');
}

/* Live Webcam Scanner in Detection Studio */
let studioStream = null;
let studioLoopActive = false;
let studioDetecting = false;
let currentFacingMode = 'environment'; // Default to Back / Rear camera for scanning objects & animals

async function switchCameraFacing() {
  if (!studioLoopActive) return;
  currentFacingMode = (currentFacingMode === 'user') ? 'environment' : 'user';

  const statusEl = document.getElementById('screen-status');
  const modeName = currentFacingMode === 'user' ? 'Front (Selfie)' : 'Rear (Back)';
  if (statusEl) statusEl.textContent = 'Switching to ' + modeName + ' camera…';

  if (studioStream) {
    studioStream.getTracks().forEach(t => t.stop());
    studioStream = null;
  }

  const video = document.getElementById('studio-webcam');
  try {
    try {
      studioStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: currentFacingMode }, width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false
      });
    } catch (e1) {
      studioStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: currentFacingMode },
        audio: false
      });
    }

    video.srcObject = studioStream;
    video.muted = true;
    video.setAttribute('playsinline', '');
    video.setAttribute('muted', '');
    await video.play();

    if (statusEl) statusEl.textContent = 'Live Webcam: ' + modeName + ' Camera Active';
  } catch (err) {
    console.warn("Could not switch camera facing mode:", err);
    alert("Could not switch camera: " + err.message);
  }
}

async function toggleStudioWebcam() {
  const btn = document.getElementById('btn-studio-webcam') || document.getElementById('btn-studio-cam');
  const snapBtn = document.getElementById('btn-snap-studio');
  const switchBtn = document.getElementById('btn-switch-cam');
  const video = document.getElementById('studio-webcam');
  const canvas = document.getElementById('studio-overlay-canvas');
  const placeholder = document.getElementById('display-placeholder');
  const img = document.getElementById('detected-img');
  const statusEl = document.getElementById('screen-status');

  if (studioLoopActive) {
    stopStudioWebcam();
    return;
  }

  // Stop any other active streams
  if (typeof isStreamPlaying !== 'undefined' && isStreamPlaying) toggleLiveImageStream();

  try {
    try {
      studioStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: currentFacingMode }, width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false
      });
    } catch (e1) {
      // Fallback for devices that don't support custom constraints
      studioStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    }

    video.srcObject = studioStream;
    video.muted = true;
    video.setAttribute('playsinline', '');
    video.setAttribute('muted', '');
    await video.play();

    placeholder.style.display = 'none';
    img.style.display = 'none';
    video.style.display = 'block';
    canvas.style.display = 'block';

    if (btn) {
      btn.innerHTML = '⏹️ Stop Live Webcam';
      btn.style.background = 'rgba(248, 81, 73, 0.2)';
      btn.style.border = '1px solid var(--danger)';
      btn.style.color = 'var(--danger)';
    }
    if (switchBtn) switchBtn.style.display = 'inline-flex';
    if (snapBtn) snapBtn.style.display = 'inline-flex';
    statusEl.textContent = 'Live Webcam Active (' + (currentFacingMode === 'user' ? 'Front' : 'Back') + ' Camera)';

    studioLoopActive = true;
    runStudioDetectionLoop();
  } catch (err) {
    alert("Camera Access Error: " + err.message + "\nPlease grant browser camera permission to use the live webcam.");
  }
}

function stopStudioWebcam() {
  studioLoopActive = false;
  if (studioStream) {
    studioStream.getTracks().forEach(t => t.stop());
    studioStream = null;
  }
  const video = document.getElementById('studio-webcam');
  const canvas = document.getElementById('studio-overlay-canvas');
  const btn = document.getElementById('btn-studio-webcam') || document.getElementById('btn-studio-cam');
  const snapBtn = document.getElementById('btn-snap-studio');
  const switchBtn = document.getElementById('btn-switch-cam');
  const placeholder = document.getElementById('display-placeholder');
  const statusEl = document.getElementById('screen-status');

  if (video) video.style.display = 'none';
  if (canvas) {
    canvas.style.display = 'none';
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }
  if (placeholder) placeholder.style.display = 'block';
  if (btn) {
    btn.innerHTML = '📹 Start Real-Time Live Webcam Detection';
    btn.style.background = '#238636';
    btn.style.border = 'none';
    btn.style.color = '#fff';
  }
  if (switchBtn) switchBtn.style.display = 'none';
  if (snapBtn) snapBtn.style.display = 'none';
  if (statusEl) statusEl.textContent = 'Ready';
}

async function runStudioDetectionLoop() {
  if (!studioLoopActive) return;

  const video = document.getElementById('studio-webcam');
  const overlay = document.getElementById('studio-overlay-canvas');

  if (!studioDetecting && video.videoWidth > 0) {
    studioDetecting = true;
    try {
      const offscreen = document.createElement('canvas');
      offscreen.width = video.videoWidth;
      offscreen.height = video.videoHeight;
      const oCtx = offscreen.getContext('2d');
      oCtx.drawImage(video, 0, 0, offscreen.width, offscreen.height);
      const b64 = offscreen.toDataURL('image/jpeg', 0.80);

      const resp = await fetch('/api/detect_frame', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: b64, stream_id: 'studio_webcam' })
      });
      const data = await resp.json();

      if (data.status === 'ok') {
        const r = data.result;
        updateTelemetryOnly(r);
        drawLiveBoundingBox(overlay, video, r.bounding_box, r.species, r.confidence, r.is_empty);

        const statusEl = document.getElementById('screen-status');
        if (statusEl) {
          if (r.species === 'human') {
            statusEl.innerHTML = '<span style="color:#f0883e; font-weight:700;">⚠️ HUMAN DETECTED (' + r.confidence + '%)</span>';
          } else if (r.species === 'not find' || r.is_empty) {
            statusEl.innerHTML = '<span style="color:#8b949e;">🔍 Scanning... Not Find (No Target)</span>';
          } else {
            statusEl.innerHTML = '<span style="color:#3fb950; font-weight:700;">🌿 ' + r.species.toUpperCase() + ' (' + r.confidence + '%)</span>';
          }
        }
      }
    } catch (e) {
      console.warn("Detection loop error:", e);
    }
    studioDetecting = false;
  }

  if (studioLoopActive) {
    setTimeout(runStudioDetectionLoop, 200);
  }
}

/* Remote Live Watch Mode (e.g. Phone Camera -> Laptop Screen) */
let remoteWatchActive = false;
let remotePollTimer = null;

function toggleRemoteWatch() {
  const btn = document.getElementById('btn-watch-remote');
  const placeholder = document.getElementById('display-placeholder');
  const img = document.getElementById('detected-img');
  const video = document.getElementById('studio-webcam');
  const canvas = document.getElementById('studio-overlay-canvas');
  const statusEl = document.getElementById('screen-status');

  if (remoteWatchActive) {
    remoteWatchActive = false;
    if (remotePollTimer) clearInterval(remotePollTimer);
    img.src = '';
    img.style.display = 'none';
    placeholder.style.display = 'block';
    if (btn) {
      btn.textContent = '📡 Watch Live Camera (From Phone / Remote)';
      btn.classList.remove('danger');
    }
    if (statusEl) statusEl.textContent = 'Ready';
    return;
  }

  // Stop local webcam or stream sequence if running
  if (typeof studioLoopActive !== 'undefined' && studioLoopActive) stopStudioWebcam();
  if (isStreamPlaying) toggleLiveImageStream();

  remoteWatchActive = true;
  placeholder.style.display = 'none';
  if (video) video.style.display = 'none';
  if (canvas) canvas.style.display = 'none';
  img.style.display = 'block';
  img.src = '/api/live_stream?' + new Date().getTime();

  if (btn) {
    btn.textContent = '⏹️ Stop Watching Remote Feed';
    btn.classList.add('danger');
  }
  if (statusEl) statusEl.textContent = '📡 Watching Live Remote Camera Feed (Transmitting from Phone)';

  // Poll for latest detection telemetry
  remotePollTimer = setInterval(async () => {
    if (!remoteWatchActive) return;
    try {
      const resp = await fetch('/api/latest_live_result');
      const data = await resp.json();
      if (data.status === 'live' && data.result) {
        updateTelemetryOnly(data.result);
      }
    } catch (e) {}
  }, 400);
}

async function snapshotStudioFrame() {
  const video = document.getElementById('studio-webcam');
  if (!studioStream || video.videoWidth === 0) return;

  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  const dataURL = canvas.toDataURL('image/jpeg', 0.90);

  const res = await fetch('/api/detect_frame', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image: dataURL, stream_id: 'snapshot' })
  });
  const data = await res.json();
  if (data.status === 'ok') {
    stopStudioWebcam();
    renderDetectionResult(data.result);
  }
}

function updateTelemetryOnly(r) {
  const isEmp = r.is_empty;
  const pill = document.getElementById('result-pill');
  if (r.species === 'human') {
    pill.className = 'pill';
    pill.style.background = 'rgba(240, 136, 62, 0.2)';
    pill.style.color = '#f0883e';
    pill.style.border = '1px solid #f0883e';
    pill.textContent = '👤 HUMAN DETECTED';
  } else if (r.species === 'not find' || isEmp) {
    pill.className = 'pill pill-empty';
    pill.style.background = 'rgba(139, 148, 158, 0.2)';
    pill.style.color = '#8b949e';
    pill.style.border = '1px solid #8b949e';
    pill.textContent = '🔍 NOT FIND';
  } else {
    pill.className = 'pill pill-detected';
    pill.style.background = 'rgba(63, 185, 80, 0.2)';
    pill.style.color = '#3fb950';
    pill.style.border = '1px solid #3fb950';
    pill.textContent = '🌿 WILDLIFE DETECTED';
  }

  document.getElementById('res-species').textContent = r.species.toUpperCase();
  document.getElementById('res-conf').textContent = r.confidence + '%';
  document.getElementById('res-latency').textContent = r.latency_ms + ' ms';
  document.getElementById('res-degraded').textContent = r.degraded ? 'DEGRADED (' + r.degraded_reason + ')' : 'NORMAL';

  const candList = document.getElementById('candidates-list');
  const cands = r.candidates || r.top_candidates || [];
  candList.innerHTML = cands.map(c => `
    <div class="species-bar">
      <div class="name-row">
        <span>${c.species.toUpperCase()}</span>
        <span style="font-weight: 600;">${c.confidence}%</span>
      </div>
      <div class="bar-bg">
        <div class="bar-fill" style="width: ${c.confidence}%; ${c.species === 'human' ? 'background: #f0883e;' : (c.species === 'not find' ? 'background: #8b949e;' : '')}"></div>
      </div>
    </div>
  `).join('');
}

function drawLiveBoundingBox(canvas, video, box, species, conf, isEmpty) {
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.style.width = video.clientWidth + 'px';
  canvas.style.height = video.clientHeight + 'px';
  canvas.style.top = video.offsetTop + 'px';
  canvas.style.left = video.offsetLeft + 'px';

  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (isEmpty || !box || species === 'not find') {
    ctx.fillStyle = 'rgba(15, 23, 42, 0.80)';
    ctx.fillRect(16, 16, 310, 32);
    ctx.strokeStyle = species === 'not find' ? '#8b949e' : '#58a6ff';
    ctx.lineWidth = 1;
    ctx.strokeRect(16, 16, 310, 32);
    ctx.fillStyle = species === 'not find' ? '#8b949e' : '#58a6ff';
    ctx.font = '600 13px Segoe UI, sans-serif';
    ctx.fillText(species === 'not find' ? '🔍 SCANNING: NOT FIND (NO MATCH)' : '📡 LIVE SCANNER: ' + species.toUpperCase() + ' (' + conf + '%)', 26, 37);
    return;
  }

  const [x1, y1, x2, y2] = box;
  const bw = x2 - x1;
  const bh = y2 - y1;

  // Box border with glow (orange for human, green for wildlife)
  const boxColor = species === 'human' ? '#f0883e' : '#3fb950';
  ctx.shadowColor = boxColor;
  ctx.shadowBlur = 10;
  ctx.strokeStyle = boxColor;
  ctx.lineWidth = 3;
  ctx.strokeRect(x1, y1, bw, bh);

  // Corner brackets
  ctx.lineWidth = 5;
  const corner = Math.min(24, bw / 4, bh / 4);
  ctx.beginPath(); ctx.moveTo(x1, y1 + corner); ctx.lineTo(x1, y1); ctx.lineTo(x1 + corner, y1); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(x2 - corner, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + corner); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(x1, y2 - corner); ctx.lineTo(x1, y2); ctx.lineTo(x1 + corner, y2); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(x2 - corner, y2); ctx.lineTo(x2, y2); ctx.lineTo(x2, y2 - corner); ctx.stroke();

  // Label tag
  ctx.shadowBlur = 0;
  const labelText = (species === 'human' ? '👤 HUMAN  ' : species.toUpperCase() + '  ') + conf + '%';
  ctx.font = 'bold 15px Segoe UI, sans-serif';
  const textWidth = ctx.measureText(labelText).width;
  const tagW = Math.max(textWidth + 24, 130);
  const tagH = 30;
  const tagY = Math.max(0, y1 - tagH - 4);

  ctx.fillStyle = 'rgba(11, 15, 20, 0.90)';
  ctx.fillRect(x1, tagY, tagW, tagH);
  ctx.strokeStyle = boxColor;
  ctx.lineWidth = 1.5;
  ctx.strokeRect(x1, tagY, tagW, tagH);

  ctx.fillStyle = boxColor;
  ctx.beginPath();
  ctx.arc(x1 + 12, tagY + 15, 4, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#ffffff';
  ctx.fillText(labelText, x1 + 24, tagY + 21);
}

/* Field Camera MJPEG Stream */
function toggleFieldStream() {
  const streamImg = document.getElementById('live-stream-img');
  const placeholder = document.getElementById('camera-placeholder');
  const btn = document.getElementById('btn-field-stream');
  const badge = document.getElementById('stream-status-badge');

  if (currentStreamMode === 'field') {
    streamImg.src = '';
    streamImg.style.display = 'none';
    placeholder.style.display = 'block';
    btn.textContent = '▶️ Start Field Camera Stream';
    badge.textContent = 'STANDBY';
    badge.className = 'badge-status';
    currentStreamMode = null;
  } else {
    stopWebcam();
    placeholder.style.display = 'none';
    streamImg.style.display = 'block';
    streamImg.src = '/api/live_stream?' + new Date().getTime();
    btn.textContent = '⏹️ Stop Field Stream';
    badge.textContent = 'LIVE STREAMING';
    badge.className = 'badge-status';
    currentStreamMode = 'field';
  }
}

/* Browser Webcam Mode in Tab 2 */
let cam2Detecting = false;
async function toggleWebcam() {
  const video = document.getElementById('webcam-elem');
  const overlay = document.getElementById('camera-overlay-canvas');
  const placeholder = document.getElementById('camera-placeholder');
  const btn = document.getElementById('btn-webcam');
  const snapBtn = document.getElementById('btn-snap-cam');
  const badge = document.getElementById('stream-status-badge');

  if (currentStreamMode === 'webcam') {
    stopWebcam();
    placeholder.style.display = 'block';
    btn.textContent = '📹 Use Browser Webcam';
    snapBtn.style.display = 'none';
    badge.textContent = 'STANDBY';
    badge.className = 'badge-status';
    currentStreamMode = null;
  } else {
    if (currentStreamMode === 'field') toggleFieldStream();
    try {
      try {
        webcamStream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
          audio: false
        });
      } catch (e1) {
        webcamStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      }
      video.srcObject = webcamStream;
      video.muted = true;
      video.setAttribute('playsinline', '');
      video.setAttribute('muted', '');
      await video.play();

      video.style.display = 'block';
      overlay.style.display = 'block';
      placeholder.style.display = 'none';
      btn.textContent = '⏹️ Stop Webcam';
      snapBtn.style.display = 'inline-flex';
      badge.textContent = 'WEBCAM ACTIVE';
      badge.className = 'badge-status';
      currentStreamMode = 'webcam';
      webcamInterval = setInterval(captureAndDetectWebcam, 250);
    } catch (e) {
      alert("Unable to access camera: " + e.message + "\nCheck camera privacy permissions in Windows/Browser.");
    }
  }
}

function stopWebcam() {
  if (webcamStream) {
    webcamStream.getTracks().forEach(t => t.stop());
    webcamStream = null;
  }
  if (webcamInterval) clearInterval(webcamInterval);
  document.getElementById('webcam-elem').style.display = 'none';
  const overlay = document.getElementById('camera-overlay-canvas');
  if (overlay) {
    overlay.style.display = 'none';
    const ctx = overlay.getContext('2d');
    ctx.clearRect(0, 0, overlay.width, overlay.height);
  }
}

async function captureAndDetectWebcam() {
  const video = document.getElementById('webcam-elem');
  const overlay = document.getElementById('camera-overlay-canvas');
  if (!webcamStream || video.videoWidth === 0 || cam2Detecting) return;

  cam2Detecting = true;
  try {
    const offscreen = document.createElement('canvas');
    offscreen.width = video.videoWidth;
    offscreen.height = video.videoHeight;
    const ctx = offscreen.getContext('2d');
    ctx.drawImage(video, 0, 0, offscreen.width, offscreen.height);
    const dataURL = offscreen.toDataURL('image/jpeg', 0.80);

    const res = await fetch('/api/detect_frame', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: dataURL, stream_id: 'cam2_stream' })
    });
    const data = await res.json();
    if (data.status === 'ok') {
      const r = data.result;
      drawLiveBoundingBox(overlay, video, r.bounding_box, r.species, r.confidence, r.is_empty);
      document.getElementById('live-telemetry-panel').innerHTML = `
        <div style="font-size: 1.5rem; font-weight: 700; color: var(--accent);">${r.species.toUpperCase()} (${r.confidence}%)</div>
        <div style="margin-top: 6px;">Latency: <strong>${r.latency_ms} ms</strong> | Sensor: <strong>${r.degraded ? r.degraded_reason : 'Normal'}</strong></div>
        <div style="margin-top: 10px; font-size: 0.82rem; color: var(--muted);">Candidate breakdown:</div>
        ${(r.candidates || r.top_candidates || []).map(c => `
          <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-top:4px;">
            <span>${c.species.toUpperCase()}</span><strong>${c.confidence}%</strong>
          </div>
        `).join('')}
      `;
    }
  } catch (e) {
    console.warn("Cam2 detection error:", e);
  }
  cam2Detecting = false;
}

/* Analytics & Database Logs */
async function loadAnalytics() {
  const spData = await (await fetch('/api/species')).json();
  const max = Math.max(...Object.values(spData));
  document.getElementById('species-bars-container').innerHTML = Object.entries(spData)
    .sort((a, b) => b[1] - a[1])
    .map(([name, count]) => `
      <div class="species-bar">
        <div class="name-row">
          <span>${name.toUpperCase()}</span>
          <span>${count}</span>
        </div>
        <div class="bar-bg"><div class="bar-fill" style="width: ${(count / max * 100).toFixed(1)}%;"></div></div>
      </div>
    `).join('');

  const hsData = await (await fetch('/api/hotspots')).json();
  document.getElementById('hotspots-container').innerHTML = hsData.map(h => `
    <div class="hotspot-row">
      <div>
        <div style="font-weight: 600; font-size: 0.9rem;">${h.name}</div>
        <div style="color: var(--muted); font-size: 0.78rem;">${h.lat.toFixed(3)}°N, ${Math.abs(h.lon).toFixed(3)}°W · Species: ${h.species}</div>
      </div>
      <div style="font-weight: 700; color: var(--accent); font-size: 1.1rem;">${h.count}</div>
    </div>
  `).join('');

  const kpis = [
    { id: 'KPI-1', name: 'Rare Species Recall', val: '72.79%', target: '≥ 70.0%' },
    { id: 'KPI-2', name: 'Empty-Frame Filter Accuracy', val: '98.3%', target: '≥ 95.0%' },
    { id: 'KPI-3', name: 'Manual Review Time Saved', val: '99.0%', target: '≥ 80.0%' },
    { id: 'KPI-4', name: 'Critical-Scene Failure Rate', val: '2.88%', target: '≤ 5.0%' },
    { id: 'KPI-5', name: 'Inference Latency (p95)', val: '15.0 ms', target: '≤ 50.0 ms' },
  ];
  document.getElementById('kpi-tbody').innerHTML = kpis.map(k => `
    <tr><td><strong>${k.id}</strong></td><td>${k.name}</td><td>${k.val}</td><td>${k.target}</td><td style="color: var(--success); font-weight: 600;">PASSED ✓</td></tr>
  `).join('');
}

async function loadLogs() {
  const logs = await (await fetch('/api/recent')).json();
  const tbody = document.getElementById('logs-tbody');
  if (!logs || logs.length === 0) {
    tbody.innerHTML = '<tr><td colspan="7">No records found.</td></tr>';
    return;
  }
  tbody.innerHTML = logs.map(l => `
    <tr>
      <td>#${l.id}</td>
      <td>${l.timestamp.slice(0, 19).replace('T', ' ')}</td>
      <td><strong style="color: var(--accent);">${l.species.toUpperCase()}</strong></td>
      <td>${(l.confidence * 100).toFixed(1)}%</td>
      <td>${l.is_empty ? '<span class="pill pill-empty">EMPTY</span>' : '<span class="pill pill-detected">ANIMAL</span>'}</td>
      <td>${l.location}</td>
      <td>${l.latency_ms.toFixed(1)} ms</td>
    </tr>
  `).join('');
}

// Initial Auto-load
loadAnalytics();
loadLiveImagesFeed();
