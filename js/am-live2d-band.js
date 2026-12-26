/**
 * Official BanG Dream! Ave Mujica 5-Member Live2D Stage Engine
 * Powered by local Cubism 2 runtime (live2d.min.js) + PixiJS v6 + pixi-live2d-display
 * Models: Official Garupa event_297 Ave Mujica stage costume Live2D (.moc + physics.json + .mtn)
 *   - Oblivionis (Sakiko / 341) · Keyboards
 *   - Timoris    (Umiri  / 339) · Bass
 *   - Doloris    (Uika   / 337) · Vocals (real-time audio lip-sync!)
 *   - Mortis     (Mutsumi/ 338) · Guitar
 *   - Amoris     (Nyamu  / 340) · Drums
 */

const loadedScripts = new Map();

function loadScriptOnce(src) {
  if (loadedScripts.has(src)) return loadedScripts.get(src);
  const promise = new Promise((resolve, reject) => {
    const existing = document.querySelector(`script[src="${src}"]`);
    if (existing && existing.dataset.loaded === "1") {
      resolve();
      return;
    }
    const script = document.createElement("script");
    script.src = src;
    script.async = false;
    script.onload = () => {
      script.dataset.loaded = "1";
      resolve();
    };
    script.onerror = () => reject(new Error(`Failed to load ${src}`));
    document.head.appendChild(script);
  });
  loadedScripts.set(src, promise);
  return promise;
}

// Left wing (3 disjoint vertical bands inside the open left gutter, below the 108px top navbar)
// Right wing (2 disjoint vertical bands inside the open right gutter, below navbar & above bottom-right player pill)
const BAND_CONFIG = [
  { id: "timoris",    role: "bass",   url: "/live2d/ave-mujica/timoris/model.json",    side: "left",  slotCenter: 0.165, slotFrac: 0.34, z: 1 },
  { id: "amoris",     role: "drums",  url: "/live2d/ave-mujica/amoris/model.json",     side: "left",  slotCenter: 0.50,  slotFrac: 0.34, z: 2 },
  { id: "oblivionis", role: "piano",  url: "/live2d/ave-mujica/oblivionis/model.json", side: "left",  slotCenter: 0.835, slotFrac: 0.34, z: 3 },
  { id: "mortis",     role: "guitar", url: "/live2d/ave-mujica/mortis/model.json",     side: "right", slotCenter: 0.235, slotFrac: 0.46, z: 1 },
  { id: "doloris",    role: "vocals", url: "/live2d/ave-mujica/doloris/model.json",    side: "right", slotCenter: 0.765, slotFrac: 0.46, z: 2 },
];

export async function createAveMujicaLive2DBand(canvas) {
  await loadScriptOnce("/lib/live2d/live2d.min.js");
  await loadScriptOnce("/lib/live2d/pixi.min.js");
  await loadScriptOnce("/lib/live2d/cubism2.min.js");

  const PIXI = window.PIXI;
  const Live2DModel = PIXI?.live2d?.Live2DModel;
  if (!PIXI || !Live2DModel) {
    throw new Error("PIXI Live2D Cubism 2 runtime unavailable");
  }

  Live2DModel.registerTicker(PIXI.Ticker);

  const app = new PIXI.Application({
    view: canvas,
    transparent: true,
    backgroundAlpha: 0,
    antialias: true,
    autoStart: true,
    powerPreference: "high-performance",
    resolution: Math.min(window.devicePixelRatio || 1, 1.25),
    autoDensity: true,
    width: window.innerWidth || 1440,
    height: window.innerHeight || 900,
  });
  app.ticker.maxFPS = 30;
  app.stage.sortableChildren = true;

  const members = {};
  const liveState = {
    time: 0,
    kick: 0,
    bass: 0,
    vocal: 0,
    guitar: 0,
    piano: 0,
    rms: 0,
    isBurst: false,
    vocalBoost: 0,
    active: false,
    pointerX: 0,
    pointerY: 0,
    hasPointer: false,
  };

  let lastBurstMotionAt = 0;
  let viewW = window.innerWidth || 1440;
  let viewH = window.innerHeight || 900;

  const onPointerMove = (ev) => {
    if (!liveState.active) return;
    liveState.pointerX = (ev.clientX / viewW) * 2 - 1;
    liveState.pointerY = -((ev.clientY / viewH) * 2 - 1);
    liveState.hasPointer = true;
  };
  window.addEventListener("pointermove", onPointerMove, { passive: true });

  const layoutAll = () => {
    const w = window.innerWidth || 1440;
    const h = window.innerHeight || 900;
    viewW = w;
    viewH = h;
    app.renderer.resize(w, h);

    // Keep all 5 mascots strictly inside the open side gutters outside the 1100px center column,
    // strictly below the 108px fixed top header, and cleanly above the bottom-right player pill.
    const stageTop = 108;
    const gutterW = Math.max(96, Math.min(300, (w - 1112) / 2));
    const leftX = gutterW * 0.5;
    const rightX = w - gutterW * 0.5;
    const leftUsableH = Math.max(340, h - stageTop - 18);
    const rightUsableH = Math.max(300, h - stageTop - 104);
    const maxHByGutter = Math.max(150, (gutterW - 10) / 0.56);

    for (const cfg of BAND_CONFIG) {
      const entry = members[cfg.id];
      if (!entry?.model) continue;
      const model = entry.model;
      const natH = model.internalModel?.originalHeight || model.internalModel?.height || 1024;
      const isLeft = cfg.side === "left";
      const usableH = isLeft ? leftUsableH : rightUsableH;
      const maxCap = isLeft ? 275 : 300;
      const targetH = Math.max(145, Math.min(usableH * cfg.slotFrac, maxHByGutter, maxCap));
      const scale = targetH / natH;
      model.scale.set(scale);
      model.anchor.set(0.5, 0.52);
      model.zIndex = cfg.z || 1;
      model.x = isLeft ? leftX : rightX;
      model.y = stageTop + usableH * cfg.slotCenter;
    }
  };

  // Load all 5 official Ave Mujica models concurrently
  await Promise.all(
    BAND_CONFIG.map(async (cfg) => {
      try {
        const model = await Live2DModel.from(cfg.url, {
          autoInteract: false,
          autoUpdate: true,
        });
        model.alpha = 0.88;
        app.stage.addChild(model);

        // Hook right before Cubism 2 physics & draw so audio groove & lip-sync layer naturally on official motions!
        const internal = model.internalModel;
        internal?.on?.("beforeModelUpdate", () => {
          if (!liveState.active) return;
          const core = internal.coreModel;
          if (!core?.addToParamFloat) return;

          const t = liveState.time;
          const isBurst = liveState.isBurst;
          const role = cfg.role;
          const energy =
            role === "piano" ? liveState.piano :
            role === "bass" ? liveState.bass :
            role === "guitar" ? liveState.guitar :
            role === "drums" ? liveState.kick :
            liveState.vocal;

          // Subtle eye-tracking toward user pointer (keeps mascot alive without blocking clicks)
          if (liveState.hasPointer) {
            core.addToParamFloat("PARAM_EYE_BALL_X", liveState.pointerX * 0.45, 0.6);
            core.addToParamFloat("PARAM_EYE_BALL_Y", liveState.pointerY * 0.35, 0.6);
          }

          // Per-instrument authentic Live2D head/body rock rhythm (drives official hair & dress physics!)
          if (role === "drums") {
            const hz = isBurst ? 13.5 : 9.5;
            const headNod = Math.sin(t * hz) * (6 + liveState.kick * 14);
            const tilt = Math.sin(t * hz * 0.5) * (7 + liveState.kick * 12);
            core.addToParamFloat("PARAM_ANGLE_Y", headNod, 0.85);
            core.addToParamFloat("PARAM_ANGLE_Z", tilt, 0.85);
            core.addToParamFloat("PARAM_BODY_ANGLE_X", Math.sin(t * hz * 0.5) * (3 + liveState.kick * 5), 0.75);
          } else if (role === "piano") {
            const sweep = Math.sin(t * 4.4);
            core.addToParamFloat("PARAM_ANGLE_X", sweep * (7 + energy * 11), 0.75);
            core.addToParamFloat("PARAM_ANGLE_Z", sweep * (6 + energy * 10), 0.8);
            core.addToParamFloat("PARAM_ANGLE_Y", Math.sin(t * 8.8) * (4 + energy * 9), 0.75);
            core.addToParamFloat("PARAM_BODY_ANGLE_X", sweep * (3.5 + energy * 5), 0.75);
          } else if (role === "guitar") {
            const shred = Math.sin(t * (isBurst ? 14 : 9.2));
            core.addToParamFloat("PARAM_ANGLE_Z", -4 + shred * (5 + energy * 11), 0.8);
            core.addToParamFloat("PARAM_ANGLE_Y", Math.sin(t * 7.8) * (4 + energy * 10), 0.75);
            core.addToParamFloat("PARAM_BODY_ANGLE_X", Math.sin(t * 4.6) * (3 + energy * 5), 0.75);
          } else if (role === "bass") {
            const groove = Math.sin(t * 6.4);
            core.addToParamFloat("PARAM_ANGLE_Y", groove * (4 + energy * 10), 0.75);
            core.addToParamFloat("PARAM_ANGLE_Z", Math.sin(t * 3.2) * (4 + energy * 7), 0.75);
            core.addToParamFloat("PARAM_BODY_ANGLE_X", Math.sin(t * 3.2) * (2.5 + energy * 4), 0.7);
          } else if (role === "vocals") {
            const passion = Math.min(1, energy + liveState.vocalBoost * 0.6 + (isBurst ? 0.35 : 0));
            const sway = Math.sin(t * 3.2);
            core.addToParamFloat("PARAM_ANGLE_Z", sway * (6 + passion * 9), 0.8);
            core.addToParamFloat("PARAM_ANGLE_Y", 3 + passion * 10 + Math.sin(t * 6.4) * 3, 0.75);
            core.addToParamFloat("PARAM_BODY_ANGLE_X", sway * (3 + passion * 4.5), 0.75);
            // Real-time vocal lip-sync directly on official Doloris Live2D mouth!
            const mouthOpen = Math.min(1, Math.max(0, passion * 0.95 + Math.sin(t * 15) * 0.12 * passion));
            core.setParamFloat?.("PARAM_MOUTH_OPEN_Y", mouthOpen, 0.9);
          }
        });

        // Start official mask-on stage idle motion
        model.motion("idle").catch(() => {});
        members[cfg.id] = { cfg, model };
      } catch (err) {
        console.warn(`[AveMujica Live2D] Failed to load ${cfg.id}:`, err);
      }
    })
  );

  layoutAll();

  const triggerBurstMotions = (force = false) => {
    const now = performance.now();
    if (!force && now - lastBurstMotionAt < 4200) return;
    lastBurstMotionAt = now;
    Object.values(members).forEach(({ model }) => {
      if (!model) return;
      model.motion("burst").catch(() => {});
    });
  };

  const hiddenMembers = new Set();
  let running = true;

  return {
    setMemberHidden(id, hidden) {
      if (hidden) hiddenMembers.add(id);
      else hiddenMembers.delete(id);
      const m = members[id]?.model;
      if (m) m.visible = !hidden;
    },
    setActive(active) {
      liveState.active = Boolean(active);
      Object.entries(members).forEach(([id, entry]) => {
        if (entry?.model) entry.model.visible = !hiddenMembers.has(id);
      });
      if (active && !running) {
        running = true;
        app.start();
      } else if (!active && running) {
        running = false;
        app.stop();
      }
    },
    update(state) {
      liveState.time = state.time || 0;
      liveState.kick = state.kick || 0;
      liveState.bass = state.bass || 0;
      liveState.vocal = state.vocal || 0;
      liveState.guitar = state.guitar || 0;
      liveState.piano = state.piano || 0;
      liveState.rms = state.rms || 0;
      liveState.isBurst = Boolean(state.isBurst);
      liveState.vocalBoost = state.vocalBoost || 0;

      if (liveState.isBurst) {
        triggerBurstMotions(false);
      }

      // Dynamic spotlight alpha boost per musician
      const roleEnergy = {
        piano: liveState.piano,
        bass: liveState.bass,
        guitar: liveState.guitar,
        drums: liveState.kick,
        vocals: Math.min(1, liveState.vocal + liveState.vocalBoost * 0.4),
      };
      Object.values(members).forEach(({ cfg, model }) => {
        const e = roleEnergy[cfg.role] || 0;
        const targetAlpha = liveState.isBurst ? 1.0 : Math.min(1, 0.74 + e * 0.36);
        model.alpha += (targetAlpha - model.alpha) * 0.14;
      });
    },
    triggerVocalFlare() {
      const uika = members.doloris?.model;
      if (uika && performance.now() - lastBurstMotionAt > 2600) {
        uika.motion("burst").catch(() => {});
      }
    },
    triggerTrackChange() {
      triggerBurstMotions(true);
    },
    resize: layoutAll,
    dispose() {
      window.removeEventListener("pointermove", onPointerMove);
      app.destroy(false, { children: true, texture: true, baseTexture: true });
    },
  };
}
