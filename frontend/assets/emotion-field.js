/**
 * AURA // Interactive Emotion-Reactive Physics Field Engine
 * 60fps HiDPI HTML5 Canvas engine that morphs particle physics, field ribbons,
 * plasma/shockwave geometry, pointer interactions, and CSS custom properties
 * across all 7 affective states.
 */

export const EMOTION_PALETTES = {
  happy: {
    primary: [255, 184, 0],     // #FFB800
    accent: [255, 107, 53],     // #FF6B35
    mood: 'Radiant & Uplifted',
    energy: 1.45,
  },
  surprise: {
    primary: [0, 245, 212],     // #00F5D4
    accent: [123, 44, 191],     // #7B2CBF
    mood: 'Electric & Alert',
    energy: 1.85,
  },
  neutral: {
    primary: [100, 223, 223],   // #64DFDF
    accent: [78, 168, 222],     // #4EA8DE
    mood: 'Calm & Balanced',
    energy: 1.0,
  },
  sad: {
    primary: [67, 97, 238],     // #4361EE
    accent: [58, 12, 163],      // #3A0CA3
    mood: 'Melancholic & Reflective',
    energy: 0.72,
  },
  angry: {
    primary: [255, 42, 84],     // #FF2A54
    accent: [255, 123, 0],      // #FF7B00
    mood: 'Intense & Charged',
    energy: 2.25,
  },
  fear: {
    primary: [157, 78, 221],    // #9D4EDD
    accent: [0, 187, 249],      // #00BBF9
    mood: 'Tense & Vigilant',
    energy: 1.7,
  },
  disgust: {
    primary: [128, 237, 153],   // #80ED99
    accent: [87, 204, 153],     // #57CC99
    mood: 'Aversive & Guarded',
    energy: 1.15,
  },
};

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function lerpColor(c1, c2, t) {
  return [
    Math.round(lerp(c1[0], c2[0], t)),
    Math.round(lerp(c1[1], c2[1], t)),
    Math.round(lerp(c1[2], c2[2], t)),
  ];
}

function rgbStr(rgb, alpha = 1) {
  return `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${alpha})`;
}

function hexFromRgb(rgb) {
  return (
    '#' +
    rgb
      .map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0'))
      .join('')
  );
}

export class EmotionFieldEngine {
  constructor(canvas, onReadoutChange = null) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d', { alpha: true });
    this.onReadoutChange = onReadoutChange;

    this.width = window.innerWidth;
    this.height = window.innerHeight;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);

    this.targetEmotion = 'neutral';
    this.intensity = 1.0;
    this.reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    // Interpolated live colors
    this.curPrimary = [...EMOTION_PALETTES.neutral.primary];
    this.curAccent = [...EMOTION_PALETTES.neutral.accent];
    this.curEnergy = EMOTION_PALETTES.neutral.energy;

    // Pointer physics state
    this.pointer = {
      x: this.width * 0.5,
      y: this.height * 0.5,
      vx: 0,
      vy: 0,
      active: false,
    };

    this.ripples = [];
    this.arcs = [];
    this.particles = [];
    this.particleCount = 115;

    this.time = 0;
    this.lastTs = performance.now();
    this.rafId = null;

    this._bindEvents();
    this.resize();
    this._initParticles();
    this._syncCssVars();
  }

  _bindEvents() {
    this._onResize = () => this.resize();
    this._onPointerMove = (e) => {
      const nx = e.clientX;
      const ny = e.clientY;
      this.pointer.vx = nx - this.pointer.x;
      this.pointer.vy = ny - this.pointer.y;
      this.pointer.x = nx;
      this.pointer.y = ny;
      this.pointer.active = true;
    };
    this._onPointerLeave = () => {
      this.pointer.active = false;
    };
    this._onPointerDown = (e) => {
      this.spawnRipple(e.clientX, e.clientY, 1.15);
      if (this.targetEmotion === 'angry' || this.targetEmotion === 'surprise') {
        this._spawnLightningBurst(e.clientX, e.clientY);
      }
    };

    window.addEventListener('resize', this._onResize, { passive: true });
    window.addEventListener('pointermove', this._onPointerMove, { passive: true });
    window.addEventListener('pointerleave', this._onPointerLeave, { passive: true });
    window.addEventListener('pointerdown', this._onPointerDown, { passive: true });
  }

  resize() {
    this.width = window.innerWidth;
    this.height = window.innerHeight;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.floor(this.width * this.dpr);
    this.canvas.height = Math.floor(this.height * this.dpr);
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

    // Adjust particle budget slightly for mobile screens while keeping richness
    const targetCount = this.width < 700 ? 75 : 120;
    if (this.particles.length && Math.abs(this.particles.length - targetCount) > 10) {
      this.particleCount = targetCount;
      this._initParticles();
    }
  }

  _initParticles() {
    this.particles = [];
    for (let i = 0; i < this.particleCount; i++) {
      this.particles.push({
        x: Math.random() * this.width,
        y: Math.random() * this.height,
        vx: (Math.random() - 0.5) * 1.2,
        vy: (Math.random() - 0.5) * 1.2,
        size: 1.4 + Math.random() * 3.4,
        alpha: 0.22 + Math.random() * 0.58,
        phase: Math.random() * Math.PI * 2,
        speed: 0.5 + Math.random() * 1.2,
        useAccent: Math.random() > 0.62,
        orbitAngle: Math.random() * Math.PI * 2,
      });
    }
  }

  setEmotion(emotion, confidence = 0.85) {
    const valid = EMOTION_PALETTES[emotion] ? emotion : 'neutral';
    const changed = valid !== this.targetEmotion;
    this.targetEmotion = valid;
    this.intensity = Math.max(0.65, Math.min(1.5, 0.75 + confidence * 0.65));

    document.body.setAttribute('data-emotion', valid);

    if (changed && !this.reducedMotion) {
      // Trigger dramatic transition shockwave from center-left stage
      this.spawnRipple(this.width * 0.36, this.height * 0.45, 1.35);
      if (valid === 'surprise' || valid === 'angry') {
        this._spawnLightningBurst(this.width * 0.36, this.height * 0.45);
      }
    }

    if (this.onReadoutChange) {
      const pal = EMOTION_PALETTES[valid];
      this.onReadoutChange({
        emotion: valid,
        energy: +(pal.energy * this.intensity).toFixed(2),
      });
    }
  }

  spawnRipple(x, y, scale = 1.0) {
    if (this.reducedMotion) return;
    this.ripples.push({
      x,
      y,
      radius: 10,
      maxRadius: Math.max(this.width, this.height) * 0.34 * scale,
      alpha: 0.68,
      speed: 4.5 * scale,
      isAccent: Math.random() > 0.5,
    });
    if (this.ripples.length > 10) this.ripples.shift();
  }

  _spawnLightningBurst(x, y) {
    const branches = 5;
    for (let b = 0; b < branches; b++) {
      const angle = (Math.PI * 2 * b) / branches + (Math.random() - 0.5) * 0.5;
      const pts = [{ x, y }];
      let cx = x;
      let cy = y;
      const steps = 6;
      for (let s = 0; s < steps; s++) {
        const stepLen = 24 + Math.random() * 34;
        const jitter = (Math.random() - 0.5) * 0.9;
        cx += Math.cos(angle + jitter) * stepLen;
        cy += Math.sin(angle + jitter) * stepLen;
        pts.push({ x: cx, y: cy });
      }
      this.arcs.push({ pts, life: 1.0 });
    }
  }

  _syncCssVars() {
    const root = document.documentElement.style;
    root.setProperty('--emo-primary', hexFromRgb(this.curPrimary));
    root.setProperty('--emo-accent', hexFromRgb(this.curAccent));
    root.setProperty('--emo-glow', rgbStr(this.curPrimary, 0.36));
    root.setProperty('--emo-bg-tint', rgbStr(this.curPrimary, 0.11));
  }

  start() {
    if (this.rafId) return;
    this.lastTs = performance.now();
    const tick = (now) => {
      const dt = Math.min(0.05, (now - this.lastTs) / 1000);
      this.lastTs = now;
      this.update(dt);
      this.render();
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  stop() {
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  update(dt) {
    const pal = EMOTION_PALETTES[this.targetEmotion];
    const colorLerp = this.reducedMotion ? 0.25 : Math.min(1, dt * 4.2);

    const prevHex = hexFromRgb(this.curPrimary);
    this.curPrimary = lerpColor(this.curPrimary, pal.primary, colorLerp);
    this.curAccent = lerpColor(this.curAccent, pal.accent, colorLerp);
    this.curEnergy = lerp(this.curEnergy, pal.energy * this.intensity, colorLerp);

    if (hexFromRgb(this.curPrimary) !== prevHex) {
      this._syncCssVars();
    }

    if (this.reducedMotion) {
      this.time += dt * 0.25;
      return;
    }

    this.time += dt * this.curEnergy;
    const emo = this.targetEmotion;
    const px = this.pointer.x;
    const py = this.pointer.y;
    const pActive = this.pointer.active;

    // Periodic emotion-specific ambient emitters
    if (emo === 'happy' && Math.random() < dt * 1.4) {
      this.spawnRipple(
        Math.random() * this.width,
        this.height * (0.45 + Math.random() * 0.45),
        0.55
      );
    } else if (emo === 'surprise' && Math.random() < dt * 2.1) {
      this.spawnRipple(Math.random() * this.width, Math.random() * this.height, 0.7);
    } else if (emo === 'angry' && Math.random() < dt * 2.8) {
      this._spawnLightningBurst(Math.random() * this.width, Math.random() * this.height);
    }

    // Update particles according to emotion physics mode
    for (let i = 0; i < this.particles.length; i++) {
      const p = this.particles[i];
      p.phase += dt * 2.2 * p.speed;

      if (emo === 'happy') {
        // Buoyant rising golden embers + harmonic sway
        p.vx += Math.sin(this.time * 1.4 + p.phase) * 0.04;
        p.vy -= 0.055 * p.speed;
        p.vx *= 0.985;
        p.vy = Math.max(-2.6, p.vy);
      } else if (emo === 'surprise') {
        // Radial expansion & electric pops
        const cx = this.width * 0.5;
        const cy = this.height * 0.5;
        const dx = p.x - cx;
        const dy = p.y - cy;
        const dist = Math.hypot(dx, dy) || 1;
        p.vx += (dx / dist) * 0.09 * p.speed;
        p.vy += (dy / dist) * 0.09 * p.speed;
        p.vx *= 0.96;
        p.vy *= 0.96;
      } else if (emo === 'neutral') {
        // Serene laminar wave drift
        p.vx = lerp(p.vx, 0.45 * p.speed, 0.05);
        p.vy = lerp(p.vy, Math.sin(p.x * 0.005 + this.time * 0.8) * 0.42, 0.05);
      } else if (emo === 'sad') {
        // Gentle descending cobalt rain streaks
        p.vx = lerp(p.vx, -0.18, 0.05);
        p.vy = lerp(p.vy, 1.55 * p.speed + 0.8, 0.06);
      } else if (emo === 'angry') {
        // High-velocity turbulent plasma vortex
        const cx = this.width * 0.5;
        const cy = this.height * 0.5;
        const dx = p.x - cx;
        const dy = p.y - cy;
        const angle = Math.atan2(dy, dx) + 1.15;
        p.vx += Math.cos(angle) * 0.19 * p.speed + (Math.random() - 0.5) * 0.35;
        p.vy += Math.sin(angle) * 0.19 * p.speed + (Math.random() - 0.5) * 0.35;
        p.vx *= 0.94;
        p.vy *= 0.94;
      } else if (emo === 'fear') {
        // High-frequency trembling jitter
        p.vx += (Math.random() - 0.5) * 0.72;
        p.vy += (Math.random() - 0.5) * 0.72;
        p.vx *= 0.88;
        p.vy *= 0.88;
      } else if (emo === 'disgust') {
        // Viscous undulating organic drift
        const wave = Math.sin(p.y * 0.012 + this.time) * 0.08;
        p.vx += wave;
        p.vy += Math.cos(p.x * 0.01 + this.time * 0.9) * 0.06;
        p.vx *= 0.95;
        p.vy *= 0.95;
      }

      // Interactive pointer physics
      if (pActive) {
        const dx = p.x - px;
        const dy = p.y - py;
        const dist = Math.hypot(dx, dy);
        const radius = emo === 'fear' ? 230 : 185;
        if (dist > 1 && dist < radius) {
          const force = (1 - dist / radius);
          if (emo === 'happy') {
            // Warm orbital attraction swirl
            p.vx += (-dx / dist * 0.25 + -dy / dist * 0.42) * force;
            p.vy += (-dy / dist * 0.25 + dx / dist * 0.42) * force;
          } else if (emo === 'fear' || emo === 'angry' || emo === 'disgust') {
            // Sharp scattering / repulsion away from cursor
            const strength = emo === 'fear' ? 1.45 : emo === 'angry' ? 1.1 : 0.65;
            p.vx += (dx / dist) * force * strength;
            p.vy += (dy / dist) * force * strength;
          } else {
            // Smooth laminar deflection
            p.vx += (dx / dist) * force * 0.45;
            p.vy += (dy / dist) * force * 0.45;
          }
        }
      }

      p.x += p.vx * (dt * 60);
      p.y += p.vy * (dt * 60);

      // Wrap around viewport cleanly
      if (p.x < -30) p.x = this.width + 30;
      if (p.x > this.width + 30) p.x = -30;
      if (p.y < -30) {
        p.y = this.height + 30;
        if (emo === 'happy') p.x = Math.random() * this.width;
      }
      if (p.y > this.height + 30) {
        p.y = -30;
        if (emo === 'sad') p.x = Math.random() * this.width;
      }
    }

    // Update ripples
    for (let i = this.ripples.length - 1; i >= 0; i--) {
      const r = this.ripples[i];
      r.radius += r.speed * (dt * 60);
      r.alpha *= Math.pow(0.955, dt * 60);
      if (r.radius >= r.maxRadius || r.alpha < 0.02) {
        this.ripples.splice(i, 1);
      }
    }

    // Update plasma/lightning arcs
    for (let i = this.arcs.length - 1; i >= 0; i--) {
      this.arcs[i].life -= dt * 3.2;
      if (this.arcs[i].life <= 0) this.arcs.splice(i, 1);
    }

    this.pointer.vx *= 0.85;
    this.pointer.vy *= 0.85;
  }

  render() {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    const emo = this.targetEmotion;

    ctx.clearRect(0, 0, w, h);

    // 1. Deep atmospheric radial aurora wash
    const grad = ctx.createRadialGradient(
      w * (0.28 + Math.sin(this.time * 0.25) * 0.08),
      h * (0.24 + Math.cos(this.time * 0.2) * 0.06),
      20,
      w * 0.5,
      h * 0.5,
      Math.max(w, h) * 0.85
    );
    grad.addColorStop(0, rgbStr(this.curPrimary, 0.14));
    grad.addColorStop(0.45, rgbStr(this.curAccent, 0.07));
    grad.addColorStop(1, 'rgba(7, 9, 15, 0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    // 2. Emotion-specific field ribbons / waves
    this._renderFieldGeometry(ctx, w, h, emo);

    // 3. Pointer aura halo
    if (this.pointer.active && !this.reducedMotion) {
      const pGrad = ctx.createRadialGradient(
        this.pointer.x,
        this.pointer.y,
        2,
        this.pointer.x,
        this.pointer.y,
        160
      );
      pGrad.addColorStop(0, rgbStr(this.curPrimary, 0.14));
      pGrad.addColorStop(1, rgbStr(this.curPrimary, 0));
      ctx.fillStyle = pGrad;
      ctx.beginPath();
      ctx.arc(this.pointer.x, this.pointer.y, 160, 0, Math.PI * 2);
      ctx.fill();
    }

    // 4. Expanding ripples / solar rings
    for (const r of this.ripples) {
      const col = r.isAccent ? this.curAccent : this.curPrimary;
      ctx.strokeStyle = rgbStr(col, r.alpha * 0.55);
      ctx.lineWidth = emo === 'surprise' ? 2.2 : 1.4;
      ctx.beginPath();
      ctx.arc(r.x, r.y, r.radius, 0, Math.PI * 2);
      ctx.stroke();
    }

    // 5. Particles + emotion-specific shapes
    for (const p of this.particles) {
      const col = p.useAccent ? this.curAccent : this.curPrimary;
      const pulse = 0.72 + 0.28 * Math.sin(p.phase);
      const alpha = p.alpha * pulse;

      if (emo === 'sad') {
        // Descending bokeh rain streak
        ctx.strokeStyle = rgbStr(col, alpha * 0.85);
        ctx.lineWidth = Math.max(1, p.size * 0.45);
        ctx.beginPath();
        ctx.moveTo(p.x, p.y);
        ctx.lineTo(p.x - p.vx * 4, p.y - p.vy * 8);
        ctx.stroke();
      } else if (emo === 'surprise') {
        // Crisp 4-point star sparks
        const s = p.size * 1.9;
        ctx.fillStyle = rgbStr(col, alpha);
        ctx.beginPath();
        ctx.moveTo(p.x, p.y - s);
        ctx.lineTo(p.x + s * 0.28, p.y - s * 0.28);
        ctx.lineTo(p.x + s, p.y);
        ctx.lineTo(p.x + s * 0.28, p.y + s * 0.28);
        ctx.lineTo(p.x, p.y + s);
        ctx.lineTo(p.x - s * 0.28, p.y + s * 0.28);
        ctx.lineTo(p.x - s, p.y);
        ctx.lineTo(p.x - s * 0.28, p.y - s * 0.28);
        ctx.closePath();
        ctx.fill();
      } else if (emo === 'disgust') {
        // Viscous soft cellular orbs
        ctx.fillStyle = rgbStr(col, alpha * 0.45);
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.size * 2.2, 0, Math.PI * 2);
        ctx.fill();
      } else {
        // Glowing ember / orbital node
        ctx.fillStyle = rgbStr(col, alpha);
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 6. Neural tether links (especially visible in neutral, fear, angry)
    if (emo === 'fear' || emo === 'neutral' || emo === 'angry') {
      const maxDist = emo === 'fear' ? 115 : 95;
      ctx.lineWidth = 0.8;
      for (let i = 0; i < this.particles.length; i += 2) {
        const a = this.particles[i];
        for (let j = i + 1; j < Math.min(this.particles.length, i + 14); j++) {
          const b = this.particles[j];
          const d = Math.hypot(a.x - b.x, a.y - b.y);
          if (d < maxDist) {
            const op = (1 - d / maxDist) * (emo === 'angry' ? 0.28 : 0.16);
            ctx.strokeStyle = rgbStr(this.curPrimary, op);
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();
          }
        }
      }
    }

    // 7. Jagged plasma / shock arcs (angry & surprise)
    for (const arc of this.arcs) {
      ctx.strokeStyle = rgbStr(this.curPrimary, arc.life * 0.78);
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      arc.pts.forEach((pt, idx) => {
        if (idx === 0) ctx.moveTo(pt.x, pt.y);
        else ctx.lineTo(pt.x, pt.y);
      });
      ctx.stroke();
    }
  }

  _renderFieldGeometry(ctx, w, h, emo) {
    const ribbonCount = emo === 'neutral' || emo === 'disgust' ? 4 : 3;
    for (let r = 0; r < ribbonCount; r++) {
      ctx.beginPath();
      const baseY = h * (0.28 + r * 0.18);
      const amp =
        emo === 'angry' ? 48 : emo === 'disgust' ? 42 : emo === 'sad' ? 18 : 28;
      const freq = emo === 'angry' ? 0.011 : emo === 'disgust' ? 0.007 : 0.0045;
      const speed = this.time * (0.6 + r * 0.2);

      for (let x = 0; x <= w; x += 28) {
        let yOffset = Math.sin(x * freq + speed + r * 1.4) * amp;
        if (emo === 'angry') {
          yOffset += Math.cos(x * 0.025 - speed * 1.8) * 14;
        }
        if (this.pointer.active) {
          const dist = Math.hypot(x - this.pointer.x, baseY + yOffset - this.pointer.y);
          if (dist < 220) {
            const bend = (1 - dist / 220) * (emo === 'happy' ? -28 : 34);
            yOffset += bend;
          }
        }
        const y = baseY + yOffset;
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }

      const col = r % 2 === 0 ? this.curPrimary : this.curAccent;
      ctx.strokeStyle = rgbStr(col, emo === 'neutral' ? 0.16 : 0.12);
      ctx.lineWidth = emo === 'disgust' ? 3.2 : 1.4;
      ctx.stroke();
    }
  }

  destroy() {
    this.stop();
    window.removeEventListener('resize', this._onResize);
    window.removeEventListener('pointermove', this._onPointerMove);
    window.removeEventListener('pointerleave', this._onPointerLeave);
    window.removeEventListener('pointerdown', this._onPointerDown);
  }
}
