let stream = null;
let cameraRunning = false;
let analyzing = false;
let base64Image = null;

function setTab(tabId, btn) {
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.view-panel').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById(tabId).classList.add('active');

  if (tabId === 'view-records') {
    fetchRecords();
  }
}

async function toggleCam() {
  const btn = document.getElementById('camActionBtn');
  const video = document.getElementById('videoElement');
  const placeholder = document.getElementById('feedPlaceholder');

  if (!cameraRunning) {
    try {
      const canvas = document.getElementById('overlayCanvas');
      canvas.style.position = 'absolute';
      canvas.style.width = '100%';
      canvas.style.height = '100%';

      stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
      video.srcObject = stream;
      video.style.display = 'block';
      if (placeholder) placeholder.style.display = 'none';

      cameraRunning = true;
      btn.textContent = 'Stop Camera';
      runCameraLoop();
    } catch (e) {
      alert('Could not start camera: ' + e.message);
    }
  } else {
    if (stream) stream.getTracks().forEach(t => t.stop());
    cameraRunning = false;
    video.style.display = 'none';
    if (placeholder) placeholder.style.display = 'flex';

    btn.textContent = 'Start Camera';
    const canvas = document.getElementById('overlayCanvas');
    canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
  }
}

let latestFaces = [];
let smoothedFaces = [];
let renderRafId = null;

function drawFaceBoxes(faces, ctx) {
  if (!faces || faces.length === 0) return;
  faces.forEach((f, idx) => {
    const [x1, y1, x2, y2] = f.bbox;
    const matched = f.matched;
    const indexLabel = `#${idx + 1}`;
    const isPrimary = (idx === 0);

    ctx.strokeStyle = matched ? '#2e7d32' : '#c62828';
    ctx.lineWidth = isPrimary ? 2.5 : 1.5;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const badgeText = `${indexLabel} ${matched ? f.name : 'Unknown'}`;
    ctx.font = '12px Inter, sans-serif';
    const textWidth = ctx.measureText(badgeText).width;

    ctx.fillStyle = matched ? '#2e7d32' : '#c62828';
    ctx.fillRect(x1, Math.max(0, y1 - 20), textWidth + 10, 20);
    ctx.fillStyle = '#ffffff';
    ctx.fillText(badgeText, x1 + 5, Math.max(14, y1 - 5));
  });
}

function startSmoothOverlayLoop() {
  const canvas = document.getElementById('overlayCanvas');
  const ctx = canvas.getContext('2d');
  const lerp = 0.35;

  function render() {
    if (!cameraRunning) return;
    if (latestFaces.length === 0) {
      smoothedFaces = [];
    } else {
      if (smoothedFaces.length !== latestFaces.length) {
        smoothedFaces = latestFaces.map(f => ({ ...f, bbox: [...f.bbox] }));
      } else {
        smoothedFaces = latestFaces.map((target, i) => {
          const prev = smoothedFaces[i];
          return {
            ...target,
            bbox: target.bbox.map((v, j) => prev.bbox[j] + (v - prev.bbox[j]) * lerp)
          };
        });
      }
    }

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    drawFaceBoxes(smoothedFaces, ctx);
    renderRafId = requestAnimationFrame(render);
  }

  if (renderRafId) cancelAnimationFrame(renderRafId);
  renderRafId = requestAnimationFrame(render);
}

async function runCameraLoop() {
  const video = document.getElementById('videoElement');
  const canvas = document.getElementById('overlayCanvas');
  const offscreen = document.createElement('canvas');
  const offCtx = offscreen.getContext('2d');

  startSmoothOverlayLoop();

  while (cameraRunning) {
    if (video.videoWidth && !analyzing) {
      analyzing = true;
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }

      const targetW = Math.min(480, video.videoWidth);
      const targetH = Math.round(video.videoHeight * (targetW / video.videoWidth));
      if (offscreen.width !== targetW || offscreen.height !== targetH) {
        offscreen.width = targetW;
        offscreen.height = targetH;
      }

      offCtx.drawImage(video, 0, 0, targetW, targetH);
      const b64 = offscreen.toDataURL('image/jpeg', 0.7);

      try {
        const fd = new FormData();
        fd.append('image_b64', b64);
        const res = await fetch('/api/recognize', { method: 'POST', body: fd });
        const data = await res.json();

        if (!cameraRunning) break;
        const scaleX = canvas.width / targetW;
        const scaleY = canvas.height / targetH;
        const scaledFaces = (data.faces || []).map(f => ({
          ...f,
          bbox: [
            f.bbox[0] * scaleX,
            f.bbox[1] * scaleY,
            f.bbox[2] * scaleX,
            f.bbox[3] * scaleY
          ]
        }));
        scaledFaces.sort((a, b) => {
          const areaA = (a.bbox[2] - a.bbox[0]) * (a.bbox[3] - a.bbox[1]);
          const areaB = (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1]);
          return areaB - areaA;
        });

        latestFaces = scaledFaces;
        displayFaces(scaledFaces, null);
      } catch (err) {
        console.error(err);
      }
      analyzing = false;
    }
    await new Promise(r => setTimeout(r, 20));
  }
}

function displayFaces(faces, ctx) {
  const out = document.getElementById('scanOutput');
  out.innerHTML = '';

  if (!faces || faces.length === 0) {
    out.innerHTML = '<div class="empty-state">No face detected</div>';
    return;
  }

  faces.sort((a, b) => {
    const areaA = (a.bbox[2] - a.bbox[0]) * (a.bbox[3] - a.bbox[1]);
    const areaB = (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1]);
    return areaB - areaA;
  });

  faces.forEach((f, idx) => {
    const matched = f.matched;
    const indexLabel = `#${idx + 1}`;
    const isPrimary = (idx === 0);

    if (ctx) {
      drawFaceBoxes([f], ctx);
    }

    const card = document.createElement('div');
    card.className = `profile-card ${isPrimary ? 'primary-target' : ''}`;

    let detailRows = '';
    if (matched && f.details) {
      const keys = ['Position', 'Department', 'Contact', 'Notes', 'ตำแหน่ง', 'แผนก/สังกัด', 'ข้อมูลติดต่อ', 'ประวัติ'];
      for (const k of keys) {
        if (f.details[k]) {
          let displayKey = k;
          if (k === 'ตำแหน่ง') displayKey = 'Position';
          else if (k === 'แผนก/สังกัด') displayKey = 'Department';
          else if (k === 'ข้อมูลติดต่อ') displayKey = 'Contact';
          else if (k === 'ประวัติ') displayKey = 'Notes';

          detailRows += `
            <div class="data-row">
              <span class="data-key">${displayKey}</span>
              <span class="data-val">${f.details[k]}</span>
            </div>`;
        }
      }
    }

    card.innerHTML = `
      <div class="card-header">
        <div>
          <span class="target-tag">${indexLabel}${isPrimary ? ' PRIMARY' : ''}</span>
          <span class="profile-name">${matched ? f.name : 'Unknown'}</span>
        </div>
        <span class="status-text ${matched ? 'match' : 'nomatch'}">
          ${matched ? 'Verified' : 'Unregistered'}
        </span>
      </div>
      <div class="data-row">
        <span class="data-key">Gender</span>
        <span class="data-val">${f.gender}</span>
      </div>
      ${matched ? `
        <div class="data-row">
          <span class="data-key">ID</span>
          <span class="data-val">${f.person_id}</span>
        </div>
        ${detailRows}
      ` : `
        <div style="font-size:12.5px; color:var(--text-tertiary);">No existing record</div>
      `}
    `;
    out.appendChild(card);
  });
}

async function onUploadScan(event) {
  const file = event.target.files[0];
  if (!file) return;

  const out = document.getElementById('scanOutput');
  out.innerHTML = '<div class="empty-state">Processing image...</div>';

  const uploadBtn = document.querySelector("button[onclick*='staticFileInput']");
  if (uploadBtn) {
    uploadBtn.disabled = true;
    uploadBtn.textContent = 'Analyzing...';
  }

  const fd = new FormData();
  fd.append('image', file);

  try {
    const res = await fetch('/api/recognize', { method: 'POST', body: fd });
    const data = await res.json();

    const placeholder = document.getElementById('feedPlaceholder');
    if (placeholder) placeholder.style.display = 'none';

    const img = new Image();
    if (/\.(heic|heif)$/i.test(file.name)) {
      const fd = new FormData(); fd.append('file', file);
      fetch('/api/preview', { method: 'POST', body: fd }).then(r => r.blob()).then(b => { img.src = URL.createObjectURL(b); });
    } else {
      img.src = URL.createObjectURL(file);
    }
    img.onload = () => {
      const video = document.getElementById('videoElement');
      video.style.display = 'none';

      const canvas = document.getElementById('overlayCanvas');
      const ctx = canvas.getContext('2d');
      canvas.width = img.width;
      canvas.height = img.height;
      canvas.style.position = 'relative';
      canvas.style.width = '100%';
      canvas.style.height = 'auto';

      ctx.drawImage(img, 0, 0);
      displayFaces(data.faces, ctx);
    };
  } catch (err) {
    alert('Failed: ' + err.message);
    out.innerHTML = '<div class="empty-state">Error analyzing image</div>';
  } finally {
    if (uploadBtn) {
      uploadBtn.disabled = false;
      uploadBtn.textContent = 'Upload Image';
    }
    event.target.value = '';
  }
}

function onSelectImage(event) {
  const file = event.target.files[0];
  if (!file) return;

  const reader = new FileReader();
  reader.onload = (e) => {
    base64Image = e.target.result;
    const preview = document.getElementById('imgPreview');
    const defaultIcon = document.getElementById('uploadDefaultIcon');
    preview.src = base64Image;
    preview.style.display = 'block';
    if (defaultIcon) defaultIcon.style.display = 'none';

    document.getElementById('imgUploadPrompt').textContent = file.name;
    const sizeKb = (file.size / 1024).toFixed(1);
    document.getElementById('imgUploadSub').textContent = `${sizeKb} KB`;
  };
  reader.readAsDataURL(file);
}

async function handleRegister(event) {
  event.preventDefault();
  if (!base64Image) {
    alert('Please choose a face image.');
    return;
  }

  const btn = document.getElementById('submitBtn');
  btn.disabled = true;
  btn.textContent = 'Saving...';

  const fd = new FormData();
  fd.append('person_id', document.getElementById('pId').value);
  fd.append('name', document.getElementById('pName').value);
  fd.append('history', document.getElementById('pNotes').value);
  fd.append('image_b64', base64Image);

  try {
    const res = await fetch('/api/register', { method: 'POST', body: fd });
    const data = await res.json();
    if (res.ok) {
      alert('Saved');
      event.target.reset();
      document.getElementById('imgPreview').style.display = 'none';
      const defaultIcon = document.getElementById('uploadDefaultIcon');
      if (defaultIcon) defaultIcon.style.display = 'block';
      document.getElementById('imgUploadPrompt').textContent = 'Select image file';
      document.getElementById('imgUploadSub').textContent = 'JPG, PNG or WebP';
      base64Image = null;
    } else {
      alert(data.detail || 'Error saving record');
    }
  } catch (err) {
    alert('Connection error');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Save Record';
  }
}

async function fetchRecords() {
  const tbody = document.getElementById('recordsTbody');
  tbody.innerHTML = '<tr><td colspan="6" style="color:var(--text-tertiary); text-align:center;">Loading...</td></tr>';

  try {
    const res = await fetch('/api/profiles');
    const list = await res.json();
    tbody.innerHTML = '';

    if (!list || list.length === 0) {
      tbody.innerHTML = '<tr><td colspan="6" style="color:var(--text-tertiary); text-align:center;">No records</td></tr>';
      return;
    }

    list.forEach(p => {
      const tr = document.createElement('tr');
      const photoCol = p.photo 
        ? `<img src="${p.photo}" class="thumb-btn" onclick="openModal('${p.photo}', '${p.name}')" title="Click to view full photo">`
        : `<span style="color:var(--text-tertiary); font-size:11px;">—</span>`;

      const notesVal = p.details['Notes'] || p.details['ประวัติ'] || '—';

      tr.innerHTML = `
        <td style="text-align:center;">${photoCol}</td>
        <td style="font-family:monospace; font-size:12px; color:var(--text-secondary);">${p.id}</td>
        <td style="font-weight:500;">${p.name}</td>
        <td style="color:var(--text-secondary);">${notesVal}</td>
        <td>
          <button class="btn-text" onclick="deleteRecord('${p.id}')">Delete</button>
        </td>
      `;
      tbody.appendChild(tr);
    });
  } catch (err) {
    tbody.innerHTML = '<tr><td colspan="6" style="color:#c62828; text-align:center;">Error loading records</td></tr>';
  }
}

function openModal(imgSrc, title) {
  document.getElementById('modalImg').src = imgSrc;
  document.getElementById('modalTitle').textContent = title || 'Photo';
  document.getElementById('imgModal').style.display = 'flex';
}

function closeModal() {
  document.getElementById('imgModal').style.display = 'none';
  document.getElementById('modalImg').src = '';
}

async function deleteRecord(id) {
  if (!confirm(`Delete ${id}?`)) return;
  try {
    const res = await fetch(`/api/profiles/${id}`, { method: 'DELETE' });
    if (res.ok) fetchRecords();
  } catch (e) {
    alert('Error');
  }
}
