import { EmotionFieldEngine, EMOTION_PALETTES } from './emotion-field.js';

const EMOTIONS = ['happy', 'surprise', 'neutral', 'sad', 'angry', 'fear', 'disgust'];
const EMOTION_COLORS = {
  happy: '#FFB800',
  surprise: '#00F5D4',
  neutral: '#64DFDF',
  sad: '#4361EE',
  angry: '#FF2A54',
  fear: '#9D4EDD',
  disgust: '#80ED99',
};
const EMOTION_TEXT_ON_COLOR = {
  happy: '#07090f',
  surprise: '#07090f',
  neutral: '#07090f',
  sad: '#ffffff',
  angry: '#07090f',
  fear: '#ffffff',
  disgust: '#07090f',
};

const state = {
  mode: 'live', // 'live' | 'photo' | 'video'
  autoSync: true,
  manualEmotion: 'neutral',
  currentPayload: null, // { sourceTag, faces, scene, conditions, context, frameSize }
  payloadByMode: { live: null, photo: null, video: null },
  targetByMode: { live: 'scene', photo: 'scene', video: 'scene' },
  selectedTarget: 'scene', // 'scene' | 'Person #1' | ...
  hoveredPersonId: null,

  live: {
    active: false,
    stream: null,
    ws: null,
    useHttpFallback: false,
    inFlight: false,
    mirror: true,
    showObjects: true,
    deepContext: false,
    sessionId: `sess_${Math.random().toString(36).slice(2, 10)}`,
    frameCount: 0,
    lastFpsTs: performance.now(),
    fps: 0,
    loopTimer: null,
    captureCanvas: document.createElement('canvas'),
  },

  photo: {
    file: null,
    viewMode: 'interactive', // 'interactive' | 'annotated'
    originalObjectUrl: null,
    lastResponse: null,
  },

  video: {
    file: null,
    objectUrl: null,
    jobId: null,
    pollTimer: null,
    result: null,
    selectedTransitionIdx: null,
    filterPerson: 'all',
    codecFallbackActive: false,
  },
};

// DOM References
const el = {
  fieldCanvas: document.getElementById('emotion-field-canvas'),
  healthDot: document.getElementById('health-dot'),
  healthLabel: document.getElementById('health-label'),
  privacyPill: document.getElementById('privacy-pill'),
  btnPurgeSession: document.getElementById('btn-purge-session'),
  modeTabs: document.querySelectorAll('.mode-tab'),
  panels: {
    live: document.getElementById('panel-live'),
    photo: document.getElementById('panel-photo'),
    video: document.getElementById('panel-video'),
  },

  // Field Strip
  btnAutoSync: document.getElementById('btn-auto-sync'),
  fieldPills: document.querySelectorAll('#field-emotion-pills .emo-pill'),
  fieldFxReadout: document.getElementById('field-fx-readout'),

  // Live
  liveViewport: document.getElementById('live-viewport'),
  liveHudTop: document.getElementById('live-hud-top'),
  liveVideo: document.getElementById('live-video'),
  liveOverlay: document.getElementById('live-overlay'),
  livePlaceholder: document.getElementById('live-placeholder'),
  livePlaceholderTitle: document.getElementById('live-placeholder-title'),
  livePlaceholderDesc: document.getElementById('live-placeholder-desc'),
  btnLiveToggle: document.getElementById('btn-live-toggle'),
  liveToggleLabel: document.getElementById('live-toggle-label'),
  btnLiveStartCta: document.getElementById('btn-live-start-cta'),
  btnLiveMirror: document.getElementById('btn-live-mirror'),
  btnLiveBoxes: document.getElementById('btn-live-boxes'),
  btnLiveDeep: document.getElementById('btn-live-deep'),
  btnLiveReset: document.getElementById('btn-live-reset'),
  btnLiveSnap: document.getElementById('btn-live-snap'),
  liveConnChip: document.getElementById('live-conn-chip'),
  liveFpsChip: document.getElementById('live-fps-chip'),
  liveFacesChip: document.getElementById('live-faces-chip'),
  liveStatusText: document.getElementById('live-status-text'),

  // Photo
  photoDropzone: document.getElementById('photo-dropzone'),
  photoFileInput: document.getElementById('photo-file-input'),
  photoDeepToggle: document.getElementById('photo-deep-toggle'),
  photoViewSwitch: document.getElementById('photo-view-switch'),
  photoViewBtns: document.querySelectorAll('#photo-view-switch .seg-btn'),
  btnPhotoNew: document.getElementById('btn-photo-new'),
  photoViewport: document.getElementById('photo-viewport'),
  photoDisplayImg: document.getElementById('photo-display-img'),
  photoOverlay: document.getElementById('photo-overlay'),
  photoFooterBar: document.getElementById('photo-footer-bar'),
  photoFooterHint: document.getElementById('photo-footer-hint'),
  photoResChip: document.getElementById('photo-res-chip'),
  photoFacesChip: document.getElementById('photo-faces-chip'),
  photoLoading: document.getElementById('photo-loading'),
  photoError: document.getElementById('photo-error'),

  // Video
  videoSetup: document.getElementById('video-setup'),
  videoDropzone: document.getElementById('video-dropzone'),
  videoFileInput: document.getElementById('video-file-input'),
  videoDropTitle: document.getElementById('video-drop-title'),
  videoFpsSelect: document.getElementById('video-fps-select'),
  videoSensSelect: document.getElementById('video-sens-select'),
  videoDeepToggle: document.getElementById('video-deep-toggle'),
  btnVideoStart: document.getElementById('btn-video-start'),
  btnVideoNew: document.getElementById('btn-video-new'),
  videoProgressCard: document.getElementById('video-progress-card'),
  videoJobId: document.getElementById('video-job-id'),
  videoJobPct: document.getElementById('video-job-pct'),
  videoProgressFill: document.getElementById('video-progress-fill'),
  videoProgressMsg: document.getElementById('video-progress-msg'),
  videoPlayerStage: document.getElementById('video-player-stage'),
  videoPlayer: document.getElementById('video-player'),
  videoCodecFallback: document.getElementById('video-codec-fallback'),
  videoFallbackImg: document.getElementById('video-fallback-img'),
  videoSyncBadge: document.getElementById('video-sync-badge'),
  videoTimeChip: document.getElementById('video-time-chip'),
  videoTransitionsChip: document.getElementById('video-transitions-chip'),
  videoTimelineCanvas: document.getElementById('video-timeline-canvas'),
  timelineMetaReadout: document.getElementById('timeline-meta-readout'),
  videoError: document.getElementById('video-error'),

  // Inspector
  inspectorSourceTag: document.getElementById('inspector-source-tag'),
  inspectorFaceCount: document.getElementById('inspector-face-count'),
  heroEmotionName: document.getElementById('hero-emotion-name'),
  heroEmotionConf: document.getElementById('hero-emotion-conf'),
  heroMoodDesc: document.getElementById('hero-mood-desc'),
  heroValence: document.getElementById('hero-valence'),
  heroArousal: document.getElementById('hero-arousal'),
  circumplexCanvas: document.getElementById('circumplex-canvas'),
  personSelector: document.getElementById('person-selector'),
  personPoseTag: document.getElementById('person-pose-tag'),
  emotionBars: document.getElementById('emotion-bars'),
  personMetaStrip: document.getElementById('person-meta-strip'),
  metaDetector: document.getElementById('meta-detector'),
  metaSharpness: document.getElementById('meta-sharpness'),
  metaBrightness: document.getElementById('meta-brightness'),
  rescueBadge: document.getElementById('rescue-badge'),
  condLighting: document.getElementById('cond-lighting'),
  condTemp: document.getElementById('cond-temp'),
  condBlur: document.getElementById('cond-blur'),
  condQuality: document.getElementById('cond-quality'),
  condQualityFill: document.getElementById('cond-quality-fill'),
  condBrightness: document.getElementById('cond-brightness'),
  condContrast: document.getElementById('cond-contrast'),
  condSharpness: document.getElementById('cond-sharpness'),
  ctxPeopleEst: document.getElementById('ctx-people-est'),
  ctxSetting: document.getElementById('ctx-setting'),
  ctxSocial: document.getElementById('ctx-social'),
  ctxCuesWrap: document.getElementById('ctx-cues-wrap'),
  ctxCuesList: document.getElementById('ctx-cues-list'),
  ctxObjectsWrap: document.getElementById('ctx-objects-wrap'),
  ctxObjectsList: document.getElementById('ctx-objects-list'),
  ctxSummary: document.getElementById('ctx-summary'),
  deepVlmCallout: document.getElementById('deep-vlm-callout'),
  deepVlmVibe: document.getElementById('deep-vlm-vibe'),
  deepVlmExplanation: document.getElementById('deep-vlm-explanation'),
  deepVlmEnv: document.getElementById('deep-vlm-env'),
  deepVlmLight: document.getElementById('deep-vlm-light'),

  // Keyframe Gallery
  gallerySection: document.getElementById('keyframe-gallery-section'),
  galleryCount: document.getElementById('gallery-count'),
  galleryFilters: document.getElementById('gallery-filters'),
  btnExportJson: document.getElementById('btn-export-json'),
  keyframeGrid: document.getElementById('keyframe-grid'),
};

// Initialize Background Emotion Field
const fieldEngine = new EmotionFieldEngine(el.fieldCanvas, ({ emotion, energy }) => {
  el.fieldFxReadout.textContent = `${emotion.toUpperCase()} · ${energy.toFixed(2)}×`;
  el.fieldPills.forEach((btn) => {
    btn.classList.toggle('is-active', btn.dataset.emo === emotion);
  });
});
fieldEngine.start();

// ============================================================================
// Utilities
// ============================================================================

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function formatTime(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const mins = Math.floor(s / 60);
  const rem = (s % 60).toFixed(2).padStart(5, '0');
  return `${String(mins).padStart(2, '0')}:${rem}`;
}

function getContainedRect(containerW, containerH, mediaW, mediaH) {
  if (!mediaW || !mediaH) return { x: 0, y: 0, w: containerW, h: containerH, sx: 1, sy: 1 };
  const scale = Math.min(containerW / mediaW, containerH / mediaH);
  const w = mediaW * scale;
  const h = mediaH * scale;
  const x = (containerW - w) / 2;
  const y = (containerH - h) / 2;
  return { x, y, w, h, sx: w / mediaW, sy: h / mediaH };
}

function syncCanvasHiDPI(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.max(1, Math.round(rect.width * dpr));
  const targetH = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: rect.width, h: rect.height };
}

function syncFieldToEmotion(emotion, confidence = 0.85) {
  if (state.autoSync) {
    fieldEngine.setEmotion(emotion, confidence);
  }
}

// ============================================================================
// Health & Mode Navigation
// ============================================================================

async function checkHealth() {
  try {
    const res = await fetch('/api/health');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    el.healthDot.classList.add('is-ready');
    el.healthDot.classList.remove('is-error');
    const extras = [
      data.device ? data.device.toUpperCase() : 'CPU',
      data.yolo_available ? 'YOLO' : 'No-YOLO',
      data.deep_context_available ? 'Gemini VLM' : 'Local Context',
    ];
    el.healthLabel.textContent = `ONLINE · ${extras.join(' · ')}`;
  } catch (err) {
    el.healthDot.classList.add('is-error');
    el.healthDot.classList.remove('is-ready');
    el.healthLabel.textContent = `BACKEND OFFLINE (${err.message})`;
  }
}

function switchMode(newMode) {
  state.targetByMode[state.mode] = state.selectedTarget;
  state.mode = newMode;
  state.selectedTarget = state.targetByMode[newMode] || 'scene';

  el.modeTabs.forEach((tab) => {
    const active = tab.dataset.mode === newMode;
    tab.classList.toggle('is-active', active);
    tab.setAttribute('aria-selected', String(active));
  });
  Object.entries(el.panels).forEach(([key, panel]) => {
    const active = key === newMode;
    panel.hidden = !active;
    panel.classList.toggle('is-active', active);
  });

  if (newMode !== 'live' && state.live.active) {
    stopLiveCamera();
  }
  el.gallerySection.hidden = !(newMode === 'video' && state.video.result);

  const cached = state.payloadByMode[newMode];
  if (cached) {
    renderInspector(cached, newMode);
  } else {
    resetInspector(newMode);
  }

  if (newMode === 'photo' && state.photo.lastResponse) {
    requestAnimationFrame(() => drawPhotoOverlay());
  } else if (newMode === 'video' && state.video.result) {
    requestAnimationFrame(() => drawVideoTimeline());
  }
}

el.modeTabs.forEach((tab) => {
  tab.addEventListener('click', () => switchMode(tab.dataset.mode));
});

// Field Mood Simulator Strip
el.btnAutoSync.addEventListener('click', () => {
  state.autoSync = !state.autoSync;
  el.btnAutoSync.classList.toggle('is-active', state.autoSync);
  el.btnAutoSync.setAttribute('aria-pressed', String(state.autoSync));
  if (state.autoSync && state.currentPayload?.scene?.dominant_emotion) {
    fieldEngine.setEmotion(
      state.currentPayload.scene.dominant_emotion,
      state.currentPayload.scene.confidence || 0.85
    );
  }
});

el.fieldPills.forEach((pill) => {
  pill.addEventListener('click', () => {
    const emo = pill.dataset.emo;
    state.autoSync = false;
    state.manualEmotion = emo;
    el.btnAutoSync.classList.remove('is-active');
    el.btnAutoSync.setAttribute('aria-pressed', 'false');
    fieldEngine.setEmotion(emo, 1.0);
  });
});

// ============================================================================
// Inspector Rendering (Shared Across Live, Photo, Video)
// ============================================================================

function initEmotionBarsDOM() {
  el.emotionBars.innerHTML = EMOTIONS.map(
    (emo) => `
      <div class="emo-bar-row" data-emo="${emo}">
        <span class="emo-bar-label">${emo}</span>
        <div class="emo-bar-track">
          <div class="emo-bar-fill" style="width: 0%; background: ${EMOTION_COLORS[emo]}"></div>
        </div>
        <span class="emo-bar-pct">0%</span>
      </div>
    `
  ).join('');
}

function drawCircumplex(valence, arousal, emotion) {
  const { ctx, w, h } = syncCanvasHiDPI(el.circumplexCanvas);
  const cx = w / 2;
  const cy = h / 2;
  const rad = Math.min(w, h) * 0.34;

  ctx.clearRect(0, 0, w, h);

  // Outer rings
  ctx.strokeStyle = 'rgba(180, 198, 240, 0.16)';
  ctx.lineWidth = 1;
  [1, 0.55].forEach((s) => {
    ctx.beginPath();
    ctx.arc(cx, cy, rad * s, 0, Math.PI * 2);
    ctx.stroke();
  });

  // Crosshairs
  ctx.beginPath();
  ctx.moveTo(cx - rad, cy);
  ctx.lineTo(cx + rad, cy);
  ctx.moveTo(cx, cy - rad);
  ctx.lineTo(cx, cy + rad);
  ctx.stroke();

  // Concise axis labels (+V/-V valence, +A/-A arousal)
  ctx.fillStyle = '#8d9bb8';
  ctx.font = '600 8px "JetBrains Mono", monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('+A', cx, cy - rad - 9);
  ctx.fillText('-A', cx, cy + rad + 9);
  ctx.fillText('-V', cx - rad - 10, cy);
  ctx.fillText('+V', cx + rad + 10, cy);

  // Valence (-1..1) -> X, Arousal (0..1 mapped to -1..1 for visual symmetry) -> Y
  const vx = cx + Math.max(-1, Math.min(1, valence)) * rad;
  const ayNorm = (Math.max(0, Math.min(1, arousal)) - 0.5) * 2;
  const vy = cy - ayNorm * rad;

  const col = EMOTION_COLORS[emotion] || EMOTION_COLORS.neutral;

  // Glow dot
  ctx.fillStyle = col;
  ctx.shadowColor = col;
  ctx.shadowBlur = 12;
  ctx.beginPath();
  ctx.arc(vx, vy, 5.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.shadowBlur = 0;

  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 1.2;
  ctx.stroke();
}

function resetInspector(modeKey = state.mode) {
  state.currentPayload = null;
  state.selectedTarget = 'scene';
  const idleLabels = {
    live: 'AWAITING CAMERA STREAM',
    photo: 'AWAITING PHOTO UPLOAD',
    video: 'AWAITING VIDEO SCAN',
  };
  el.inspectorSourceTag.textContent = idleLabels[modeKey] || 'AWAITING INPUT';
  el.inspectorFaceCount.textContent = '0 PEOPLE';
  el.heroEmotionName.textContent = 'NEUTRAL';
  el.heroEmotionConf.textContent = '0%';
  el.heroMoodDesc.textContent = 'Calm & Balanced — No active analysis yet';
  el.heroValence.textContent = '0.00';
  el.heroArousal.textContent = '0.20';
  drawCircumplex(0, 0.2, 'neutral');

  el.personSelector.innerHTML =
    '<button type="button" class="person-pill is-active" data-target="scene">Scene Aggregate</button>';
  el.personPoseTag.textContent = '—';
  el.personMetaStrip.hidden = true;

  el.emotionBars.querySelectorAll('.emo-bar-row').forEach((row) => {
    row.classList.remove('is-dominant');
    row.querySelector('.emo-bar-fill').style.width = '0%';
    row.querySelector('.emo-bar-pct').textContent = '0%';
  });

  el.condLighting.textContent = '—';
  el.condTemp.textContent = '—';
  el.condBlur.textContent = '—';
  el.condQuality.textContent = '—';
  el.condQualityFill.style.width = '0%';
  el.condBrightness.textContent = '—';
  el.condContrast.textContent = '—';
  el.condSharpness.textContent = '—';
  el.rescueBadge.hidden = true;

  el.ctxPeopleEst.textContent = '—';
  el.ctxSetting.textContent = 'Awaiting scene telemetry';
  el.ctxSocial.textContent = '—';
  el.ctxCuesWrap.hidden = true;
  el.ctxObjectsWrap.hidden = true;
  el.ctxSummary.textContent =
    'Run Live Camera, Photo Lab, or Video Scanner to infer environment, lighting atmosphere, and interpersonal context.';
  el.deepVlmCallout.hidden = true;

  syncFieldToEmotion('neutral', 0.5);
}

function renderInspector(payload, modeKey = state.mode) {
  state.currentPayload = payload;
  if (modeKey && state.payloadByMode) {
    state.payloadByMode[modeKey] = payload;
  }
  if (!payload) return;

  const faces = payload.faces || [];
  const scene = payload.scene || {};
  const conditions = payload.conditions || {};
  const context = payload.context || {};

  // Ensure selectedTarget still exists
  if (
    state.selectedTarget !== 'scene' &&
    !faces.some((f) => f.person_id === state.selectedTarget)
  ) {
    state.selectedTarget = 'scene';
  }

  const activeFace =
    state.selectedTarget === 'scene'
      ? null
      : faces.find((f) => f.person_id === state.selectedTarget);

  const activeEmo = activeFace
    ? activeFace.emotion
    : scene.dominant_emotion || 'neutral';
  const activeConf = activeFace ? activeFace.confidence : scene.confidence || 0;
  const activeScores = activeFace ? activeFace.scores : scene.scores || {};
  const activeValence = activeFace ? activeFace.valence : scene.valence ?? 0;
  const activeArousal = activeFace ? activeFace.arousal : scene.arousal ?? 0.2;

  // Morph background emotion field!
  syncFieldToEmotion(scene.dominant_emotion || activeEmo, scene.confidence || activeConf);

  // 1. Hero Card
  el.inspectorSourceTag.textContent = payload.sourceTag || 'LIVE TELEMETRY';
  el.inspectorFaceCount.textContent = `${faces.length} ${faces.length === 1 ? 'PERSON' : 'PEOPLE'}`;
  el.heroEmotionName.textContent = activeEmo.toUpperCase();
  el.heroEmotionConf.textContent = `${Math.round(activeConf * 100)}%`;

  const paletteInfo = EMOTION_PALETTES[activeEmo] || EMOTION_PALETTES.neutral;
  const targetLabel = activeFace ? activeFace.person_id : 'Scene Aggregate';
  const blendNote =
    activeFace?.emotion_blend && activeFace.emotion_blend.includes('+')
      ? ` · Blend: ${activeFace.emotion_blend}`
      : '';
  el.heroMoodDesc.textContent =
    faces.length === 0
      ? 'No faces detected in current frame'
      : `${paletteInfo.mood} · ${targetLabel}${blendNote}`;

  el.heroValence.textContent = Number(activeValence).toFixed(2);
  el.heroArousal.textContent = Number(activeArousal).toFixed(2);
  drawCircumplex(activeValence, activeArousal, activeEmo);

  // 2. Person Selector Pills
  const pillsHtml = [
    `<button type="button" class="person-pill ${state.selectedTarget === 'scene' ? 'is-active' : ''}" data-target="scene">Scene Aggregate</button>`,
    ...faces.map(
      (f) => `
      <button type="button" class="person-pill ${state.selectedTarget === f.person_id ? 'is-active' : ''}" data-target="${escapeHtml(f.person_id)}">
        ${escapeHtml(f.person_id)} · ${escapeHtml(f.emotion.toUpperCase())}
      </button>`
    ),
  ].join('');
  el.personSelector.innerHTML = pillsHtml;
  el.personSelector.querySelectorAll('.person-pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.selectedTarget = btn.dataset.target;
      renderInspector(state.currentPayload);
      if (state.mode === 'photo') drawPhotoOverlay();
    });
  });

  // 7-Emotion Score Bars
  el.emotionBars.querySelectorAll('.emo-bar-row').forEach((row) => {
    const emo = row.dataset.emo;
    const val = Math.max(0, Math.min(1, Number(activeScores[emo] || 0)));
    const pct = Math.round(val * 100);
    row.classList.toggle('is-dominant', emo === activeEmo);
    row.querySelector('.emo-bar-fill').style.width = `${pct}%`;
    row.querySelector('.emo-bar-pct').textContent = `${pct}%`;
  });

  if (activeFace) {
    el.personPoseTag.textContent = activeFace.pose || 'Frontal';
    el.personMetaStrip.hidden = false;
    el.metaDetector.textContent = `Detector: ${activeFace.detector || 'YuNet'}`;
    el.metaSharpness.textContent = `Face Sharp: ${activeFace.face_sharpness ?? '—'}`;
    el.metaBrightness.textContent = `Face Luma: ${activeFace.face_brightness ?? '—'}`;
  } else {
    el.personPoseTag.textContent = faces.length ? `${faces.length} tracked` : '—';
    el.personMetaStrip.hidden = true;
  }

  // 3. Conditions & Adaptive Rescue
  el.condLighting.textContent = conditions.lighting || '—';
  el.condTemp.textContent = conditions.color_temperature || '—';
  el.condBlur.textContent = conditions.blur || '—';
  const hasQ = conditions.quality_score != null;
  const rawQ = Number(conditions.quality_score ?? 0);
  const qScore = Math.round(rawQ <= 1 ? rawQ * 100 : rawQ);
  el.condQuality.textContent = hasQ ? `${qScore}/100` : '—';
  el.condQualityFill.style.width = `${hasQ ? Math.max(0, Math.min(100, qScore)) : 0}%`;
  el.condBrightness.textContent =
    conditions.brightness != null ? Number(conditions.brightness).toFixed(1) : '—';
  el.condContrast.textContent =
    conditions.contrast != null ? Number(conditions.contrast).toFixed(1) : '—';
  el.condSharpness.textContent =
    conditions.sharpness != null ? Number(conditions.sharpness).toFixed(1) : '—';
  el.rescueBadge.hidden = !conditions.enhancement_applied;

  // 4. Environment & Context
  const pEst = context.people_estimated ?? faces.length;
  el.ctxPeopleEst.textContent = `${pEst} ${pEst === 1 ? 'SUBJECT' : 'SUBJECTS'}`;
  el.ctxSetting.textContent = context.setting || 'Undetermined Setting';
  el.ctxSocial.textContent = context.social_dynamic || '—';
  el.ctxSummary.textContent = context.summary || 'No context summary available.';

  const cues = context.activity_cues || [];
  el.ctxCuesWrap.hidden = cues.length === 0;
  el.ctxCuesList.innerHTML = cues
    .map((c) => `<span class="ctx-chip">${escapeHtml(c)}</span>`)
    .join('');

  const objs = context.objects || [];
  el.ctxObjectsWrap.hidden = objs.length === 0;
  el.ctxObjectsList.innerHTML = objs
    .map(
      (o) =>
        `<span class="ctx-chip">${escapeHtml(o.label)}${o.count > 1 ? ` ×${o.count}` : ''}</span>`
    )
    .join('');

  if (context.deep_context && context.deep_context.context_explanation) {
    const dc = context.deep_context;
    el.deepVlmCallout.hidden = false;
    el.deepVlmExplanation.textContent = dc.context_explanation;
    el.deepVlmVibe.textContent = dc.interpersonal_vibe || '';
    el.deepVlmEnv.textContent = dc.environment ? `Env: ${dc.environment}` : '';
    el.deepVlmLight.textContent = dc.lighting_and_conditions
      ? `Light: ${dc.lighting_and_conditions}`
      : '';
  } else {
    el.deepVlmCallout.hidden = true;
  }
}

// ============================================================================
// Shared Overlay Drawing (Face Boxes, Landmarks, YOLO Object Boxes)
// ============================================================================

function drawOverlayDetections(canvas, mediaW, mediaH, faces, objectBoxes, options = {}) {
  const { ctx, w, h } = syncCanvasHiDPI(canvas);
  ctx.clearRect(0, 0, w, h);
  if (!mediaW || !mediaH) return null;

  const rect = getContainedRect(w, h, mediaW, mediaH);
  const {
    mirror = false,
    showObjects = true,
    selectedPersonId = null,
    hoveredPersonId = null,
  } = options;

  const mapX = (px) =>
    mirror ? rect.x + rect.w - px * rect.sx : rect.x + px * rect.sx;
  const mapY = (py) => rect.y + py * rect.sy;

  // Draw YOLO object boxes subtly first
  if (showObjects && Array.isArray(objectBoxes)) {
    ctx.save();
    ctx.font = '600 11px "JetBrains Mono", monospace';
    for (const obj of objectBoxes) {
      if (!obj.bbox || obj.label === 'person') continue;
      const [ox, oy, ow, oh] = obj.bbox;
      const x1 = mapX(mirror ? ox + ow : ox);
      const y1 = mapY(oy);
      const bw = ow * rect.sx;
      const bh = oh * rect.sy;

      ctx.strokeStyle = 'rgba(166, 178, 203, 0.45)';
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.1;
      ctx.strokeRect(x1, y1, bw, bh);
      ctx.setLineDash([]);

      const tag = `${obj.label} ${Math.round((obj.confidence ?? obj.conf ?? 0) * 100)}%`;
      const tw = ctx.measureText(tag).width + 10;
      ctx.fillStyle = 'rgba(7, 9, 15, 0.78)';
      ctx.fillRect(x1, Math.max(0, y1 - 18), tw, 17);
      ctx.fillStyle = '#a6b2cb';
      ctx.fillText(tag, x1 + 5, Math.max(12, y1 - 5));
    }
    ctx.restore();
  }

  const mappedBoxes = [];

  // Draw face boxes with corner brackets, landmarks, and emotion badge
  for (const face of faces || []) {
    const [fx, fy, fw, fh] = face.bbox;
    const x1 = mapX(mirror ? fx + fw : fx);
    const y1 = mapY(fy);
    const bw = fw * rect.sx;
    const bh = fh * rect.sy;
    const color = EMOTION_COLORS[face.emotion] || EMOTION_COLORS.neutral;
    const isFocused =
      selectedPersonId === face.person_id || hoveredPersonId === face.person_id;

    mappedBoxes.push({ face, x: x1, y: y1, w: bw, h: bh });

    // Subtle box perimeter
    ctx.strokeStyle = isFocused ? '#ffffff' : `${color}88`;
    ctx.lineWidth = isFocused ? 2 : 1.2;
    ctx.strokeRect(x1, y1, bw, bh);

    // Corner brackets
    const corner = Math.max(10, Math.min(bw, bh) * 0.24);
    ctx.strokeStyle = color;
    ctx.lineWidth = isFocused ? 3.5 : 2.6;
    ctx.beginPath();
    // Top-left
    ctx.moveTo(x1, y1 + corner);
    ctx.lineTo(x1, y1);
    ctx.lineTo(x1 + corner, y1);
    // Top-right
    ctx.moveTo(x1 + bw - corner, y1);
    ctx.lineTo(x1 + bw, y1);
    ctx.lineTo(x1 + bw, y1 + corner);
    // Bottom-left
    ctx.moveTo(x1, y1 + bh - corner);
    ctx.lineTo(x1, y1 + bh);
    ctx.lineTo(x1 + corner, y1 + bh);
    // Bottom-right
    ctx.moveTo(x1 + bw - corner, y1 + bh);
    ctx.lineTo(x1 + bw, y1 + bh);
    ctx.lineTo(x1 + bw, y1 + bh - corner);
    ctx.stroke();

    // Landmarks
    if (face.landmarks) {
      ctx.fillStyle = color;
      for (const pt of Object.values(face.landmarks)) {
        if (!Array.isArray(pt) || pt.length < 2) continue;
        ctx.beginPath();
        ctx.arc(mapX(pt[0]), mapY(pt[1]), 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Label pill
    const confPct = Math.round((face.confidence || 0) * 100);
    const label = `${face.person_id} | ${face.emotion.toUpperCase()} ${confPct}%`;
    ctx.font = '700 11px "JetBrains Mono", monospace';
    const textW = ctx.measureText(label).width;
    const pillW = textW + 14;
    const pillH = 21;
    const pillY = Math.max(4, y1 - pillH - 3);

    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(x1, pillY, pillW, pillH, 5);
    ctx.fill();

    ctx.fillStyle = EMOTION_TEXT_ON_COLOR[face.emotion] || '#07090f';
    ctx.fillText(label, x1 + 7, pillY + 14);
  }

  return mappedBoxes;
}

// ============================================================================
// Mode 1: Live Camera (WebSocket + HTTP Fallback)
// ============================================================================

function updateLiveButtons() {
  el.btnLiveToggle.classList.toggle('is-recording', state.live.active);
  el.liveToggleLabel.textContent = state.live.active ? 'Stop Camera' : 'Start Camera';
  el.btnLiveSnap.disabled = !state.live.active;
  el.btnLiveMirror.textContent = `Mirror: ${state.live.mirror ? 'On' : 'Off'}`;
  el.btnLiveMirror.setAttribute('aria-pressed', String(state.live.mirror));
  el.liveVideo.classList.toggle('is-mirrored', state.live.mirror);

  el.btnLiveBoxes.textContent = `Objects: ${state.live.showObjects ? 'On' : 'Off'}`;
  el.btnLiveBoxes.setAttribute('aria-pressed', String(state.live.showObjects));

  el.btnLiveDeep.textContent = `Deep VLM: ${state.live.deepContext ? 'On' : 'Off'}`;
  el.btnLiveDeep.setAttribute('aria-pressed', String(state.live.deepContext));
}

async function startLiveCamera() {
  try {
    el.liveStatusText.textContent = 'Requesting camera permission...';
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
      audio: false,
    });
    state.live.stream = stream;
    el.liveVideo.srcObject = stream;
    await el.liveVideo.play();

    state.live.active = true;
    state.live.useHttpFallback = false;
    state.live.frameCount = 0;
    state.live.lastFpsTs = performance.now();
    el.livePlaceholder.hidden = true;
    el.liveViewport.classList.remove('has-placeholder');
    el.liveHudTop.hidden = false;
    updateLiveButtons();

    openLiveWebSocket();
    scheduleLiveLoop();
  } catch (err) {
    el.livePlaceholder.hidden = false;
    el.liveViewport.classList.add('has-placeholder');
    el.liveHudTop.hidden = true;
    el.livePlaceholderTitle.textContent = 'Camera Access Unavailable';
    el.livePlaceholderDesc.textContent =
      err.name === 'NotAllowedError'
        ? 'Camera permission was denied. Allow webcam access in your browser settings or switch to Photo Lab / Video Scanner.'
        : `Could not open webcam (${err.message}).`;
    el.liveConnChip.textContent = 'CAMERA ERROR';
    el.liveStatusText.textContent = `Camera error: ${err.message}`;
  }
}

function stopLiveCamera() {
  state.live.active = false;
  if (state.live.loopTimer) {
    clearTimeout(state.live.loopTimer);
    state.live.loopTimer = null;
  }
  if (state.live.ws) {
    try {
      state.live.ws.close();
    } catch (_) {}
    state.live.ws = null;
  }
  if (state.live.stream) {
    state.live.stream.getTracks().forEach((t) => t.stop());
    state.live.stream = null;
  }
  el.liveVideo.srcObject = null;
  const ctx = el.liveOverlay.getContext('2d');
  ctx.clearRect(0, 0, el.liveOverlay.width, el.liveOverlay.height);

  el.livePlaceholder.hidden = false;
  el.liveViewport.classList.add('has-placeholder');
  el.liveHudTop.hidden = true;
  el.livePlaceholderTitle.textContent = 'Camera Observatory Paused';
  el.livePlaceholderDesc.textContent =
    'Click below to resume live multi-person facial emotion and context telemetry.';
  el.liveConnChip.textContent = 'IDLE';
  el.liveFpsChip.textContent = '0.0 FPS';
  el.liveFacesChip.textContent = '0 FACES';
  el.liveStatusText.textContent = 'Camera stopped.';
  updateLiveButtons();
}

function openLiveWebSocket() {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const wsUrl = `${proto}//${window.location.host}/ws/live/${encodeURIComponent(state.live.sessionId)}`;
  el.liveConnChip.textContent = 'WS CONNECTING';

  const ws = new WebSocket(wsUrl);
  state.live.ws = ws;

  ws.onopen = () => {
    state.live.useHttpFallback = false;
    el.liveConnChip.textContent = 'WS LIVE';
    el.liveStatusText.textContent = 'WebSocket stream active — analyzing faces & context in real time.';
  };

  ws.onmessage = (evt) => {
    state.live.inFlight = false;
    try {
      const data = JSON.parse(evt.data);
      if (data.error) {
        el.liveStatusText.textContent = `Stream notice: ${data.error}`;
        return;
      }
      handleLiveResult(data);
    } catch (_) {}
  };

  ws.onerror = () => {
    state.live.inFlight = false;
    state.live.useHttpFallback = true;
    el.liveConnChip.textContent = 'HTTP FALLBACK';
  };

  ws.onclose = () => {
    state.live.inFlight = false;
    if (state.live.active) {
      state.live.useHttpFallback = true;
      el.liveConnChip.textContent = 'HTTP FALLBACK';
    }
  };
}

function scheduleLiveLoop() {
  if (!state.live.active) return;
  state.live.loopTimer = setTimeout(async () => {
    await sendNextLiveFrame();
    scheduleLiveLoop();
  }, 150);
}

async function sendNextLiveFrame() {
  if (!state.live.active || state.live.inFlight) return;
  const video = el.liveVideo;
  if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) return;

  // Capture downscaled frame (max 768px width) for low-latency inference
  const scale = Math.min(1, 768 / video.videoWidth);
  const cw = Math.round(video.videoWidth * scale);
  const ch = Math.round(video.videoHeight * scale);
  const capCanvas = state.live.captureCanvas;
  capCanvas.width = cw;
  capCanvas.height = ch;
  const capCtx = capCanvas.getContext('2d');
  capCtx.drawImage(video, 0, 0, cw, ch);

  const runCtx = state.live.frameCount % 6 === 0;
  state.live.inFlight = true;

  const ws = state.live.ws;
  if (!state.live.useHttpFallback && ws && ws.readyState === WebSocket.OPEN) {
    const dataUrl = capCanvas.toDataURL('image/jpeg', 0.82);
    ws.send(
      JSON.stringify({
        image: dataUrl,
        run_context: runCtx,
        enable_deep_context: state.live.deepContext && runCtx,
      })
    );
  } else {
    // HTTP fallback /api/analyze/frame
    try {
      el.liveConnChip.textContent = 'HTTP LIVE';
      const blob = await new Promise((resolve) => capCanvas.toBlob(resolve, 'image/jpeg', 0.82));
      const fd = new FormData();
      fd.append('file', blob, 'frame.jpg');
      fd.append('session_id', state.live.sessionId);
      fd.append('run_context', String(runCtx));
      fd.append('enable_deep_context', String(state.live.deepContext && runCtx));

      const res = await fetch('/api/analyze/frame', { method: 'POST', body: fd });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      handleLiveResult(data);
    } catch (err) {
      el.liveStatusText.textContent = `Frame error: ${err.message}`;
    } finally {
      state.live.inFlight = false;
    }
  }
}

function handleLiveResult(data) {
  if (!state.live.active) return;
  state.live.frameCount += 1;

  const now = performance.now();
  const elapsed = (now - state.live.lastFpsTs) / 1000;
  if (elapsed >= 1.0) {
    state.live.fps = state.live.frameCount / elapsed;
    state.live.frameCount = 0;
    state.live.lastFpsTs = now;
    el.liveFpsChip.textContent = `${state.live.fps.toFixed(1)} FPS`;
  }

  const faces = data.faces || [];
  el.liveFacesChip.textContent = `${faces.length} ${faces.length === 1 ? 'FACE' : 'FACES'}`;

  const fw = data.frame_size?.width || el.liveVideo.videoWidth;
  const fh = data.frame_size?.height || el.liveVideo.videoHeight;

  drawOverlayDetections(
    el.liveOverlay,
    fw,
    fh,
    faces,
    data.context?.object_boxes || [],
    {
      mirror: state.live.mirror,
      showObjects: state.live.showObjects,
      selectedPersonId: state.selectedTarget,
    }
  );

  renderInspector(
    {
      sourceTag: 'LIVE STREAM',
      faces,
      scene: data.scene,
      conditions: data.conditions,
      context: data.context,
    },
    'live'
  );
}

el.btnLiveToggle.addEventListener('click', () => {
  if (state.live.active) stopLiveCamera();
  else startLiveCamera();
});

el.btnLiveStartCta.addEventListener('click', startLiveCamera);

el.btnLiveMirror.addEventListener('click', () => {
  state.live.mirror = !state.live.mirror;
  updateLiveButtons();
});

el.btnLiveBoxes.addEventListener('click', () => {
  state.live.showObjects = !state.live.showObjects;
  updateLiveButtons();
});

el.btnLiveDeep.addEventListener('click', () => {
  state.live.deepContext = !state.live.deepContext;
  updateLiveButtons();
});

el.btnLiveReset.addEventListener('click', async () => {
  const fd = new FormData();
  fd.append('session_id', state.live.sessionId);
  try {
    await fetch('/api/live/reset', { method: 'POST', body: fd });
    el.liveStatusText.textContent = 'Tracker IDs reset.';
  } catch (_) {}
});

el.btnLiveSnap.addEventListener('click', () => {
  if (!state.live.active || !el.liveVideo.videoWidth) return;
  const snapCanvas = document.createElement('canvas');
  snapCanvas.width = el.liveVideo.videoWidth;
  snapCanvas.height = el.liveVideo.videoHeight;
  const sctx = snapCanvas.getContext('2d');
  if (state.live.mirror) {
    sctx.translate(snapCanvas.width, 0);
    sctx.scale(-1, 1);
  }
  sctx.drawImage(el.liveVideo, 0, 0);
  sctx.setTransform(1, 0, 0, 1, 0, 0);
  sctx.drawImage(el.liveOverlay, 0, 0, snapCanvas.width, snapCanvas.height);

  const link = document.createElement('a');
  link.download = `aura-live-snapshot-${Date.now()}.png`;
  link.href = snapCanvas.toDataURL('image/png');
  link.click();
});

// ============================================================================
// Mode 2: Photo Lab
// ============================================================================

let photoMappedBoxes = [];

function setupDropzone(zone, input, onFile) {
  zone.addEventListener('click', () => input.click());
  zone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      input.click();
    }
  });
  zone.addEventListener('dragover', (e) => {
    e.preventDefault();
    zone.classList.add('is-dragover');
  });
  zone.addEventListener('dragleave', () => zone.classList.remove('is-dragover'));
  zone.addEventListener('drop', (e) => {
    e.preventDefault();
    zone.classList.remove('is-dragover');
    const f = e.dataTransfer?.files?.[0];
    if (f) onFile(f);
  });
  input.addEventListener('change', () => {
    const f = input.files?.[0];
    if (f) onFile(f);
    input.value = '';
  });
}

async function analyzePhotoFile(file) {
  state.photo.file = file;
  el.photoError.hidden = true;
  el.photoDropzone.hidden = true;
  el.photoViewport.hidden = false;
  el.photoFooterBar.hidden = false;
  el.photoLoading.hidden = false;
  el.btnPhotoNew.hidden = false;
  el.photoViewSwitch.hidden = false;

  if (state.photo.originalObjectUrl) {
    URL.revokeObjectURL(state.photo.originalObjectUrl);
  }
  state.photo.originalObjectUrl = URL.createObjectURL(file);
  el.photoDisplayImg.src = state.photo.originalObjectUrl;

  const fd = new FormData();
  fd.append('file', file);
  fd.append('enable_deep_context', String(el.photoDeepToggle.checked));
  fd.append('session_id', state.live.sessionId);

  try {
    const res = await fetch('/api/analyze/image', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

    state.photo.lastResponse = data;
    state.selectedTarget = 'scene';
    updatePhotoViewImage();

    const w = data.image_size?.width || 0;
    const h = data.image_size?.height || 0;
    el.photoResChip.textContent = `${w} × ${h}`;
    el.photoFacesChip.textContent = `${data.face_count || 0} ${data.face_count === 1 ? 'FACE' : 'FACES'}`;

    renderInspector(
      {
        sourceTag: 'PHOTO LAB',
        faces: data.faces,
        scene: data.scene,
        conditions: data.conditions,
        context: data.context,
      },
      'photo'
    );
  } catch (err) {
    el.photoError.textContent = `Photo analysis failed: ${err.message}`;
    el.photoError.hidden = false;
  } finally {
    el.photoLoading.hidden = true;
  }
}

function updatePhotoViewImage() {
  const data = state.photo.lastResponse;
  if (!data) return;
  const isInteractive = state.photo.viewMode === 'interactive';
  el.photoOverlay.classList.toggle('is-interactive', isInteractive);
  if (!isInteractive && data.annotated_image_url) {
    el.photoDisplayImg.src = data.annotated_image_url;
    el.photoOverlay.style.opacity = '0';
    el.photoFooterHint.textContent = 'Showing backend-annotated export image.';
  } else {
    el.photoDisplayImg.src = state.photo.originalObjectUrl;
    el.photoOverlay.style.opacity = '1';
    el.photoFooterHint.textContent = 'Click any face box to inspect individual emotion breakdown & pose.';
  }
  requestAnimationFrame(() => drawPhotoOverlay());
}

function drawPhotoOverlay() {
  const data = state.photo.lastResponse;
  if (!data || state.photo.viewMode !== 'interactive') {
    const ctx = el.photoOverlay.getContext('2d');
    ctx.clearRect(0, 0, el.photoOverlay.width, el.photoOverlay.height);
    photoMappedBoxes = [];
    return;
  }
  const mw = data.image_size?.width || el.photoDisplayImg.naturalWidth;
  const mh = data.image_size?.height || el.photoDisplayImg.naturalHeight;
  photoMappedBoxes =
    drawOverlayDetections(
      el.photoOverlay,
      mw,
      mh,
      data.faces || [],
      data.context?.object_boxes || [],
      {
        mirror: false,
        showObjects: true,
        selectedPersonId: state.selectedTarget,
        hoveredPersonId: state.hoveredPersonId,
      }
    ) || [];
}

el.photoDisplayImg.addEventListener('load', () => drawPhotoOverlay());

el.photoOverlay.addEventListener('mousemove', (e) => {
  if (state.photo.viewMode !== 'interactive') return;
  const rect = el.photoOverlay.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  const hit = photoMappedBoxes.find(
    (b) => mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h
  );
  const newHover = hit ? hit.face.person_id : null;
  el.photoOverlay.style.cursor = hit ? 'pointer' : 'crosshair';
  if (newHover !== state.hoveredPersonId) {
    state.hoveredPersonId = newHover;
    drawPhotoOverlay();
  }
});

el.photoOverlay.addEventListener('click', (e) => {
  if (state.photo.viewMode !== 'interactive') return;
  const rect = el.photoOverlay.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  const hit = photoMappedBoxes.find(
    (b) => mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h
  );
  state.selectedTarget = hit ? hit.face.person_id : 'scene';
  renderInspector(state.currentPayload, 'photo');
  drawPhotoOverlay();
});

el.photoViewBtns.forEach((btn) => {
  btn.addEventListener('click', () => {
    state.photo.viewMode = btn.dataset.view;
    el.photoViewBtns.forEach((b) => b.classList.toggle('is-active', b === btn));
    updatePhotoViewImage();
  });
});

el.btnPhotoNew.addEventListener('click', () => {
  if (state.photo.originalObjectUrl) {
    URL.revokeObjectURL(state.photo.originalObjectUrl);
    state.photo.originalObjectUrl = null;
  }
  el.photoDisplayImg.removeAttribute('src');
  el.photoDropzone.hidden = false;
  el.photoViewport.hidden = true;
  el.photoFooterBar.hidden = true;
  el.btnPhotoNew.hidden = true;
  el.photoViewSwitch.hidden = true;
  el.photoError.hidden = true;
  state.photo.file = null;
  state.photo.lastResponse = null;
  state.payloadByMode.photo = null;
  resetInspector('photo');
});

setupDropzone(el.photoDropzone, el.photoFileInput, analyzePhotoFile);

// ============================================================================
// Mode 3: Video Scanner & Transition Keyframe Gallery
// ============================================================================

function selectVideoFile(file) {
  state.video.file = file;
  el.videoDropTitle.textContent = `Selected: ${file.name} (${(file.size / (1024 * 1024)).toFixed(1)} MB)`;
  el.btnVideoStart.disabled = false;
  el.videoError.hidden = true;
}

setupDropzone(el.videoDropzone, el.videoFileInput, selectVideoFile);

el.btnVideoStart.addEventListener('click', async () => {
  if (!state.video.file) return;
  el.videoError.hidden = true;
  el.videoSetup.hidden = true;
  el.videoProgressCard.hidden = false;
  el.videoPlayerStage.hidden = true;
  el.gallerySection.hidden = true;

  el.videoJobId.textContent = 'UPLOADING...';
  el.videoJobPct.textContent = '0%';
  el.videoProgressFill.style.width = '0%';
  el.videoProgressMsg.textContent = 'Uploading video to inference pipeline...';

  if (state.video.objectUrl) {
    URL.revokeObjectURL(state.video.objectUrl);
  }
  state.video.objectUrl = URL.createObjectURL(state.video.file);

  const fd = new FormData();
  fd.append('file', state.video.file);
  fd.append('sample_fps', el.videoFpsSelect.value);
  fd.append('sensitivity', el.videoSensSelect.value);
  fd.append('enable_deep_context', String(el.videoDeepToggle.checked));
  fd.append('session_id', state.live.sessionId);

  try {
    const res = await fetch('/api/analyze/video', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

    state.video.jobId = data.job_id;
    el.videoJobId.textContent = `JOB ${data.job_id.toUpperCase()}`;
    pollVideoJob(data.job_id);
  } catch (err) {
    el.videoProgressCard.hidden = true;
    el.videoSetup.hidden = false;
    el.videoError.textContent = `Video upload failed: ${err.message}`;
    el.videoError.hidden = false;
  }
});

function pollVideoJob(jobId) {
  if (state.video.pollTimer) clearInterval(state.video.pollTimer);
  state.video.pollTimer = setInterval(async () => {
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const job = await res.json();

      const pct = Math.round((job.progress || 0) * 100);
      el.videoJobPct.textContent = `${pct}%`;
      el.videoProgressFill.style.width = `${pct}%`;
      el.videoProgressMsg.textContent = job.message || 'Processing...';

      if (job.status === 'completed' && job.result) {
        clearInterval(state.video.pollTimer);
        state.video.pollTimer = null;
        loadCompletedVideoJob(job);
      } else if (job.status === 'failed') {
        clearInterval(state.video.pollTimer);
        state.video.pollTimer = null;
        el.videoProgressCard.hidden = true;
        el.videoSetup.hidden = false;
        el.videoError.textContent = job.error || 'Video analysis failed.';
        el.videoError.hidden = false;
      }
    } catch (err) {
      clearInterval(state.video.pollTimer);
      state.video.pollTimer = null;
      el.videoError.textContent = `Polling error: ${err.message}`;
      el.videoError.hidden = false;
    }
  }, 650);
}

function loadCompletedVideoJob(job) {
  state.video.result = job.result;
  state.video.filterPerson = 'all';
  state.video.selectedTransitionIdx = null;
  state.video.codecFallbackActive = false;
  el.videoCodecFallback.hidden = true;

  el.videoProgressCard.hidden = true;
  el.videoPlayerStage.hidden = false;
  el.btnVideoNew.hidden = false;
  el.gallerySection.hidden = false;

  el.videoPlayer.src = state.video.objectUrl || '';
  const meta = job.result.video_metadata || {};
  el.videoTransitionsChip.textContent = `${job.result.transition_count || 0} CHANGES`;
  el.timelineMetaReadout.textContent = `(${meta.duration_formatted || '00:00'} · ${meta.sampled_frames || 0} samples @ ${meta.sampled_fps || 3} fps)`;

  buildGalleryFilters(job.result);
  renderKeyframeGallery();
  drawVideoTimeline();

  // Select first transition if available
  if (job.result.transitions?.length > 0) {
    selectTransitionCard(job.result.transitions[0], false);
  } else {
    renderInspector(
      {
        sourceTag: 'VIDEO SUMMARY',
        faces: [],
        scene: {
          dominant_emotion: job.result.overall_emotion || 'neutral',
          confidence: 1,
          scores: job.result.overall_scores || {},
          valence: 0,
          arousal: 0.2,
        },
        conditions: {},
        context: { summary: 'No emotion changes detected across sampled frames.' },
      },
      'video'
    );
  }
}

function activateVideoCodecFallback() {
  if (!state.video.result) return;
  state.video.codecFallbackActive = true;
  el.videoCodecFallback.hidden = false;
  const transitions = state.video.result.transitions || [];
  const active =
    transitions.find((t) => t.index === state.video.selectedTransitionIdx) || transitions[0];
  if (active?.image_url) {
    el.videoFallbackImg.src = active.image_url;
  }
}

el.videoPlayer.addEventListener('error', () => {
  activateVideoCodecFallback();
});

el.videoPlayer.addEventListener('loadedmetadata', () => {
  if (el.videoPlayer.videoWidth === 0 || el.videoPlayer.videoHeight === 0) {
    activateVideoCodecFallback();
  } else {
    state.video.codecFallbackActive = false;
    el.videoCodecFallback.hidden = true;
  }
});

function buildGalleryFilters(result) {
  const personIds = new Set();
  (result.transitions || []).forEach((t) => {
    if (t.person_id && t.person_id !== 'Scene') personIds.add(t.person_id);
  });
  (result.people_summary || []).forEach((p) => personIds.add(p.person_id));

  const btns = [
    `<button type="button" class="filter-pill is-active" data-filter="all">All Transitions</button>`,
    ...Array.from(personIds).map(
      (pid) => `<button type="button" class="filter-pill" data-filter="${escapeHtml(pid)}">${escapeHtml(pid)}</button>`
    ),
  ];
  el.galleryFilters.innerHTML = btns.join('');
  el.galleryFilters.querySelectorAll('.filter-pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.video.filterPerson = btn.dataset.filter;
      el.galleryFilters.querySelectorAll('.filter-pill').forEach((b) =>
        b.classList.toggle('is-active', b === btn)
      );
      renderKeyframeGallery();
    });
  });
}

function renderKeyframeGallery() {
  const result = state.video.result;
  if (!result) return;

  const all = result.transitions || [];
  const filtered =
    state.video.filterPerson === 'all'
      ? all
      : all.filter(
          (t) =>
            t.person_id === state.video.filterPerson ||
            (t.faces || []).some((f) => f.person_id === state.video.filterPerson)
        );

  el.galleryCount.textContent = String(filtered.length);

  if (filtered.length === 0) {
    el.keyframeGrid.innerHTML = `<p class="mono-note">No emotion transitions matched this filter.</p>`;
    return;
  }

  el.keyframeGrid.innerHTML = filtered
    .map((t) => {
      const toEmo = t.to_emotion || 'neutral';
      const toCol = EMOTION_COLORS[toEmo] || EMOTION_COLORS.neutral;
      const chipText = t.from_emotion
        ? `${t.from_emotion.toUpperCase()} → ${toEmo.toUpperCase()}`
        : `ENTERED: ${toEmo.toUpperCase()}`;
      const confPct = Math.round((t.confidence || 0) * 100);
      const scores = t.scene?.scores || {};
      const miniBars = EMOTIONS.map((e) => {
        const hPct = Math.max(8, Math.round((scores[e] || 0) * 100));
        return `<div class="kf-mini-col" title="${e}: ${Math.round((scores[e] || 0) * 100)}%" style="height:${hPct}%;background:${EMOTION_COLORS[e]}"></div>`;
      }).join('');

      const envPill = `${t.context?.setting || 'Scene'} · ${t.conditions?.lighting || 'Analyzed'}`;
      const selected = state.video.selectedTransitionIdx === t.index ? 'is-selected' : '';

      return `
        <button type="button" class="keyframe-card ${selected}" data-idx="${t.index}">
          <div class="kf-thumb-wrap">
            <img src="${escapeHtml(t.image_url)}" alt="Transition ${t.index} at ${escapeHtml(t.timestamp_formatted)}" loading="lazy" />
            <span class="kf-ts-badge">${escapeHtml(t.timestamp_formatted)}</span>
            <span class="kf-frame-badge">Frame #${t.frame_number}</span>
          </div>
          <div class="kf-body">
            <div class="kf-transition-row">
              <span class="kf-shift-chip" style="background:${toCol};color:${EMOTION_TEXT_ON_COLOR[toEmo] || '#07090f'}">${escapeHtml(chipText)}</span>
              <span class="kf-person-conf">${escapeHtml(t.person_id || 'Scene')} · ${confPct}%</span>
            </div>
            <div class="kf-mini-bars">${miniBars}</div>
            <span class="kf-context-pill">${escapeHtml(envPill)}</span>
          </div>
        </button>
      `;
    })
    .join('');

  el.keyframeGrid.querySelectorAll('.keyframe-card').forEach((card) => {
    card.addEventListener('click', () => {
      const idx = Number(card.dataset.idx);
      const tr = all.find((x) => x.index === idx);
      if (tr) selectTransitionCard(tr, true);
    });
  });
}

function selectTransitionCard(tr, seekVideo = true) {
  state.video.selectedTransitionIdx = tr.index;
  if (seekVideo) {
    try {
      el.videoPlayer.currentTime = tr.timestamp_sec;
    } catch (_) {}
  }

  if (state.video.codecFallbackActive && tr.image_url) {
    el.videoFallbackImg.src = tr.image_url;
  }

  el.keyframeGrid.querySelectorAll('.keyframe-card').forEach((c) => {
    c.classList.toggle('is-selected', Number(c.dataset.idx) === tr.index);
  });

  el.videoSyncBadge.textContent = `${(tr.to_emotion || 'neutral').toUpperCase()} · ${Math.round((tr.confidence || 0) * 100)}%`;
  el.videoTimeChip.textContent = tr.timestamp_formatted;

  renderInspector(
    {
      sourceTag: `KEYFRAME #${tr.index} @ ${tr.timestamp_formatted}`,
      faces: tr.faces,
      scene: tr.scene,
      conditions: tr.conditions,
      context: tr.context,
    },
    'video'
  );
  drawVideoTimeline();
}

function drawVideoTimeline() {
  const result = state.video.result;
  if (!result) return;
  const { ctx, w, h } = syncCanvasHiDPI(el.videoTimelineCanvas);
  ctx.clearRect(0, 0, w, h);

  const timeline = result.timeline || [];
  const transitions = result.transitions || [];
  const duration = Math.max(0.1, result.video_metadata?.duration_sec || timeline[timeline.length - 1]?.timestamp_sec || 1);

  const padLeft = 36;
  const padRight = 14;
  const wrapLegend = w < 520;
  const padTop = wrapLegend ? 46 : 34;
  const padBot = 24;
  const plotW = Math.max(10, w - padLeft - padRight);
  const plotH = Math.max(10, h - padTop - padBot);

  // Wrapping 7-emotion color legend at top so all 7 swatches remain visible on mobile
  ctx.font = '600 9.5px "JetBrains Mono", monospace';
  ctx.textBaseline = 'middle';
  let lx = padLeft;
  let ly = 9;
  EMOTIONS.forEach((emo) => {
    const label = emo.toUpperCase();
    const lw = ctx.measureText(label).width;
    const itemW = lw + 22;
    if (lx > padLeft && lx + itemW > w - padRight) {
      lx = padLeft;
      ly += 15;
    }
    ctx.fillStyle = EMOTION_COLORS[emo];
    ctx.fillRect(lx, ly - 4, 8, 8);
    ctx.fillStyle = '#a6b2cb';
    ctx.fillText(label, lx + 12, ly);
    lx += itemW;
  });

  // Horizontal grid & percentage Y-axis ticks
  ctx.strokeStyle = 'rgba(180, 198, 240, 0.08)';
  ctx.lineWidth = 1;
  ctx.fillStyle = '#6f7c99';
  ctx.font = '500 9.5px "JetBrains Mono", monospace';
  [
    { frac: 0, label: '100%' },
    { frac: 0.5, label: '50%' },
    { frac: 1, label: '0%' },
  ].forEach(({ frac, label }) => {
    const y = padTop + plotH * frac;
    ctx.beginPath();
    ctx.moveTo(padLeft, y);
    ctx.lineTo(padLeft + plotW, y);
    ctx.stroke();
    ctx.fillText(label, 2, y);
  });

  // Plot emotion curves
  if (timeline.length > 1) {
    EMOTIONS.forEach((emo) => {
      ctx.beginPath();
      timeline.forEach((pt, idx) => {
        const x = padLeft + (pt.timestamp_sec / duration) * plotW;
        const val = pt.scores?.[emo] || 0;
        const y = padTop + plotH * (1 - val);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = `${EMOTION_COLORS[emo]}aa`;
      ctx.lineWidth = 1.6;
      ctx.stroke();
    });
  }

  // Clickable transition pins
  transitions.forEach((tr) => {
    const x = padLeft + (tr.timestamp_sec / duration) * plotW;
    const col = EMOTION_COLORS[tr.to_emotion] || '#64DFDF';
    const isSel = state.video.selectedTransitionIdx === tr.index;

    ctx.strokeStyle = isSel ? '#ffffff' : `${col}99`;
    ctx.lineWidth = isSel ? 2 : 1.2;
    ctx.beginPath();
    ctx.moveTo(x, padTop - 4);
    ctx.lineTo(x, padTop + plotH);
    ctx.stroke();

    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(x, padTop - 7, isSel ? 6 : 4.5, 0, Math.PI * 2);
    ctx.fill();
    if (isSel) {
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  });

  // Playhead line synced to video.currentTime or selected keyframe
  const selectedTr = transitions.find((t) => t.index === state.video.selectedTransitionIdx);
  const curT = state.video.codecFallbackActive && selectedTr
    ? selectedTr.timestamp_sec
    : (el.videoPlayer.currentTime || 0);
  const playX = padLeft + Math.min(1, Math.max(0, curT / duration)) * plotW;
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(playX, padTop - 12);
  ctx.lineTo(playX, padTop + plotH + 4);
  ctx.stroke();

  // Time labels
  ctx.fillStyle = '#6f7c99';
  ctx.font = '500 10px "JetBrains Mono", monospace';
  ctx.fillText('00:00', padLeft, h - 7);
  const endLbl = result.video_metadata?.duration_formatted || formatTime(duration);
  const endW = ctx.measureText(endLbl).width;
  ctx.fillText(endLbl, padLeft + plotW - endW, h - 7);
}

el.videoTimelineCanvas.addEventListener('click', (e) => {
  const result = state.video.result;
  if (!result) return;
  const rect = el.videoTimelineCanvas.getBoundingClientRect();
  const padLeft = 36;
  const padRight = 14;
  const plotW = Math.max(10, rect.width - padLeft - padRight);
  const duration = Math.max(0.1, result.video_metadata?.duration_sec || 1);
  const clickX = e.clientX - rect.left;

  // Check if user clicked close to a transition pin
  const transitions = result.transitions || [];
  let nearestTr = null;
  let minPx = 12;
  for (const tr of transitions) {
    const px = padLeft + (tr.timestamp_sec / duration) * plotW;
    const dist = Math.abs(px - clickX);
    if (dist < minPx) {
      minPx = dist;
      nearestTr = tr;
    }
  }

  if (nearestTr) {
    selectTransitionCard(nearestTr, true);
  } else {
    const frac = Math.max(0, Math.min(1, (clickX - padLeft) / plotW));
    const targetSec = frac * duration;
    if (!state.video.codecFallbackActive) {
      el.videoPlayer.currentTime = targetSec;
    } else if (transitions.length) {
      let best = transitions[0];
      let diff = Math.abs(best.timestamp_sec - targetSec);
      for (const t of transitions) {
        if (Math.abs(t.timestamp_sec - targetSec) < diff) {
          diff = Math.abs(t.timestamp_sec - targetSec);
          best = t;
        }
      }
      selectTransitionCard(best, false);
    }
    drawVideoTimeline();
  }
});

let lastSyncedTimelineSec = -1;
el.videoPlayer.addEventListener('timeupdate', () => {
  const result = state.video.result;
  if (!result) return;
  const curT = el.videoPlayer.currentTime;
  el.videoTimeChip.textContent = formatTime(curT);
  drawVideoTimeline();

  // Find closest timeline point
  const timeline = result.timeline || [];
  if (!timeline.length) return;
  let closest = timeline[0];
  let bestDiff = Math.abs(closest.timestamp_sec - curT);
  for (const pt of timeline) {
    const d = Math.abs(pt.timestamp_sec - curT);
    if (d < bestDiff) {
      bestDiff = d;
      closest = pt;
    }
  }

  if (closest && closest.timestamp_sec !== lastSyncedTimelineSec) {
    lastSyncedTimelineSec = closest.timestamp_sec;
    const emo = closest.scene_emotion || 'neutral';
    const conf = closest.scene_confidence || 0;
    el.videoSyncBadge.textContent = `${emo.toUpperCase()} · ${Math.round(conf * 100)}%`;
    syncFieldToEmotion(emo, conf);

    // Find most recent transition up to curT to keep Inspector rich with context/faces
    const transitions = result.transitions || [];
    let activeTr = null;
    for (const tr of transitions) {
      if (tr.timestamp_sec <= curT + 0.25) activeTr = tr;
    }
    if (activeTr && Math.abs(activeTr.timestamp_sec - curT) < 1.2) {
      renderInspector(
        {
          sourceTag: `VIDEO @ ${closest.timestamp_formatted}`,
          faces: activeTr.faces,
          scene: activeTr.scene,
          conditions: activeTr.conditions,
          context: activeTr.context,
        },
        'video'
      );
    } else {
      renderInspector(
        {
          sourceTag: `VIDEO @ ${closest.timestamp_formatted}`,
          faces: (closest.people || []).map((p) => ({
            person_id: p.person_id,
            emotion: p.emotion,
            confidence: p.confidence,
            scores: closest.scores,
            valence: closest.valence,
            arousal: closest.arousal,
            bbox: [0, 0, 0, 0],
          })),
          scene: {
            dominant_emotion: emo,
            confidence: conf,
            scores: closest.scores,
            valence: closest.valence,
            arousal: closest.arousal,
          },
          conditions: activeTr?.conditions || {},
          context: activeTr?.context || {
            summary: `Video playback at ${closest.timestamp_formatted} — ${closest.face_count} tracked face(s).`,
          },
        },
        'video'
      );
    }
  }
});

async function resetVideoScannerState(notifyPurge = false) {
  if (state.video.pollTimer) {
    clearInterval(state.video.pollTimer);
    state.video.pollTimer = null;
  }
  el.videoPlayer.pause();
  el.videoPlayer.removeAttribute('src');
  el.videoPlayer.load();
  if (state.video.objectUrl) {
    URL.revokeObjectURL(state.video.objectUrl);
    state.video.objectUrl = null;
  }
  el.videoFallbackImg.removeAttribute('src');
  el.videoCodecFallback.hidden = true;
  el.videoSetup.hidden = false;
  el.videoProgressCard.hidden = true;
  el.videoPlayerStage.hidden = true;
  el.btnVideoNew.hidden = true;
  el.gallerySection.hidden = true;
  el.videoDropTitle.textContent = 'Drop a video file or click to browse';
  el.btnVideoStart.disabled = true;
  state.video.file = null;
  state.video.jobId = null;
  state.video.result = null;
  state.video.codecFallbackActive = false;
  state.payloadByMode.video = null;
  if (notifyPurge) {
    try {
      await fetch(`/api/session/end?session_id=${encodeURIComponent(state.live.sessionId)}`, {
        method: 'POST',
      });
    } catch (_) {}
  }
  if (state.mode === 'video') resetInspector('video');
}

el.btnVideoNew.addEventListener('click', () => {
  resetVideoScannerState(true);
});

async function purgeEntireSession() {
  if (state.live.active) stopLiveCamera();
  if (state.photo.originalObjectUrl) {
    URL.revokeObjectURL(state.photo.originalObjectUrl);
    state.photo.originalObjectUrl = null;
  }
  el.photoDisplayImg.removeAttribute('src');
  el.photoDropzone.hidden = false;
  el.photoViewport.hidden = true;
  el.photoFooterBar.hidden = true;
  el.btnPhotoNew.hidden = true;
  el.photoViewSwitch.hidden = true;
  el.photoError.hidden = true;
  state.photo.file = null;
  state.photo.lastResponse = null;
  state.payloadByMode.photo = null;
  state.payloadByMode.live = null;

  const oldSid = state.live.sessionId;
  await resetVideoScannerState(false);

  try {
    await fetch(`/api/session/end?session_id=${encodeURIComponent(oldSid)}`, {
      method: 'POST',
    });
  } catch (_) {}

  state.live.sessionId = `sess_${Math.random().toString(36).slice(2, 10)}`;
  resetInspector(state.mode);
  if (el.privacyPill) {
    const prevText = el.privacyPill.textContent;
    el.privacyPill.textContent = 'SESSION PURGED ✓';
    setTimeout(() => {
      el.privacyPill.textContent = prevText;
    }, 2200);
  }
}

el.btnPurgeSession?.addEventListener('click', purgeEntireSession);

function sendSessionPurgeBeacon() {
  const sid = state.live.sessionId;
  if (!sid) return;
  try {
    navigator.sendBeacon(`/api/session/end?session_id=${encodeURIComponent(sid)}`, '');
  } catch (_) {}
}

window.addEventListener('pagehide', sendSessionPurgeBeacon);
window.addEventListener('beforeunload', sendSessionPurgeBeacon);

el.btnExportJson.addEventListener('click', () => {
  if (!state.video.result) return;
  const blob = new Blob([JSON.stringify(state.video.result, null, 2)], {
    type: 'application/json',
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `aura-video-report-${state.video.jobId || Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
});

window.addEventListener('resize', () => {
  if (state.mode === 'photo' && state.photo.lastResponse) drawPhotoOverlay();
  if (state.mode === 'video' && state.video.result) drawVideoTimeline();
  if (state.currentPayload) {
    const scene = state.currentPayload.scene || {};
    drawCircumplex(scene.valence ?? 0, scene.arousal ?? 0.2, scene.dominant_emotion || 'neutral');
  }
});

// ============================================================================
// Boot
// ============================================================================

initEmotionBarsDOM();
updateLiveButtons();
el.liveViewport.classList.add('has-placeholder');
resetInspector('live');
checkHealth();
