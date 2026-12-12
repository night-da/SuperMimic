import { Q1Stage } from "./stage3d.js";
import { loadMotionIndex } from "./data_source.js";

const canvas = document.querySelector("#stage");
const stage = new Q1Stage(canvas);

const SPEEDS = [0.25, 0.5, 1.0, 1.5];
const DEFAULT_CAMERA = { yaw: 0.88, pitch: 0.22, zoom: 1 };

const ui = {
  world: document.querySelector("#worldToggle"),
  goal: document.querySelector("#goalToggle"),
  sim: document.querySelector("#simToggle"),
  step: document.querySelector("#stepReadout"),
  viewReset: document.querySelector("#viewResetButton"),
  reset: document.querySelector("#resetButton"),
  play: document.querySelector("#playButton"),
  timeline: document.querySelector("#timelineSlider"),
  timeReadout: document.querySelector("#timeReadout"),
  speed: document.querySelector("#speedButton"),
  context: document.querySelector("#contextButton"),
  motions: document.querySelector("#motionsButton"),
  sheet: document.querySelector("#motionSheet"),
  filter: document.querySelector("#motionFilter"),
  list: document.querySelector("#motionList"),
  category: document.querySelector("#motionCategory"),
  name: document.querySelector("#motionName"),
  notice: document.querySelector("#notice"),
  loader: document.querySelector("#loader"),
  loaderMessage: document.querySelector("#loaderMessage"),
  loaderBar: document.querySelector("#loaderBar"),
  caption: document.querySelector("#modeCaption"),
  captionTitle: document.querySelector("#modeCaptionTitle"),
  captionBody: document.querySelector("#modeCaptionBody"),
};

const state = {
  index: null,
  motion: null,
  motionMeta: null,
  frameFloat: 0,
  playing: true,
  scrubbing: false,
  speedIndex: 2,
  visible: { world: true, goal: false, sim: true },
  collapsedGroups: new Set(),
  yaw: DEFAULT_CAMERA.yaw,
  pitch: DEFAULT_CAMERA.pitch,
  zoom: DEFAULT_CAMERA.zoom,
  dragging: false,
  pointer: null,
  lastTime: performance.now(),
  noticeTimer: null,
  captionTimer: null,
};

const CAPTIONS = {
  sim: [
    "MuJoCo ground truth.",
    "solid robot: real MuJoCo policy rollout<br>blue ghost: neural world-model imagination",
  ],
};

function currentSpeed() {
  return SPEEDS[state.speedIndex];
}

function resize() {
  stage.resize();
  stage.setCamera(state.yaw, state.pitch, state.zoom);
}

function updateRangeFill(input) {
  const min = Number(input.min);
  const max = Number(input.max);
  const value = Number(input.value);
  const ratio = max > min ? (value - min) / (max - min) : 0;
  input.style.setProperty("--fill", `${Math.max(0, Math.min(100, ratio * 100))}%`);
}

function updateReadout() {
  if (!state.motion) return;
  const totalFrames = state.motion.frame_count;
  const maxIdx = Math.max(0, totalFrames - 1);
  const frameIdx = Math.min(maxIdx, Math.floor(state.frameFloat));
  const fps = state.motion.fps || 50;
  const curSec = frameIdx / fps;
  const totalSec = maxIdx / fps;
  ui.step.textContent = `FRAME ${frameIdx + 1} / ${totalFrames} · ${fps.toFixed(0)} HZ ROLLOUT`;
  ui.timeReadout.value = `${curSec.toFixed(2)}s / ${totalSec.toFixed(2)}s`;
  if (!state.scrubbing) {
    ui.timeline.value = String(state.frameFloat);
    updateRangeFill(ui.timeline);
  }
}

function updateSpeedUI() {
  const spd = currentSpeed();
  ui.speed.textContent = `${spd.toFixed(spd === 0.25 ? 2 : 1)}×`;
  ui.speed.classList.toggle("is-slow", spd < 1);
}

function showCaption(layer) {
  const copy = CAPTIONS[layer];
  if (!copy) return;
  clearTimeout(state.captionTimer);
  ui.captionTitle.textContent = copy[0];
  ui.captionBody.innerHTML = copy[1];
  ui.caption.classList.remove("is-visible");
  void ui.caption.offsetWidth;
  ui.caption.classList.add("is-visible");
  state.captionTimer = setTimeout(() => ui.caption.classList.remove("is-visible"), 2500);
}

function animate(now) {
  const dt = Math.min(0.1, Math.max(0, (now - state.lastTime) / 1000));
  state.lastTime = now;
  if (state.playing && !state.scrubbing && state.motion && state.motion.frame_count > 1) {
    const prev = state.frameFloat;
    const next = prev + dt * (state.motion.fps || 50) * currentSpeed();
    if (next >= state.motion.frame_count) {
      state.frameFloat = next % state.motion.frame_count;
      stage.snapCamera();
    } else {
      state.frameFloat = next;
    }
    updateReadout();
  }
  stage.render(state.motion, state.frameFloat, state.visible, dt);
  requestAnimationFrame(animate);
}

function setToggle(button, key, value) {
  state.visible[key] = value;
  button.classList.toggle("is-off", !value);
  button.setAttribute("aria-pressed", String(value));
  if (key === "sim") document.body.classList.toggle("comparison-mode", value);
}

function showNotice() {
  ui.notice.hidden = false;
  clearTimeout(state.noticeTimer);
  state.noticeTimer = setTimeout(() => { ui.notice.hidden = true; }, 3200);
}

function setPlaying(value) {
  state.playing = value;
  ui.play.classList.toggle("is-playing", value);
  ui.play.setAttribute("aria-label", value ? "Pause" : "Play");
}

function resetMotion() {
  state.frameFloat = 0;
  stage.snapCamera();
  updateReadout();
}

function resetCamera() {
  state.yaw = DEFAULT_CAMERA.yaw;
  state.pitch = DEFAULT_CAMERA.pitch;
  state.zoom = DEFAULT_CAMERA.zoom;
  stage.snapCamera();
  stage.setCamera(state.yaw, state.pitch, state.zoom);
}

function stepFrame(delta) {
  if (!state.motion) return;
  setPlaying(false);
  const maxIdx = Math.max(0, state.motion.frame_count - 1);
  state.frameFloat = Math.max(0, Math.min(maxIdx, Math.round(state.frameFloat) + delta));
  stage.snapCamera();
  updateReadout();
}

function renderMotionList(query = "") {
  const needle = query.trim().toLowerCase();
  ui.list.replaceChildren();

  const groups = new Map();
  for (const motion of state.index.motions) {
    const cat = (motion.category || "Motions").trim() || "Motions";
    if (needle && !`${motion.name} ${cat}`.toLowerCase().includes(needle)) continue;
    if (!groups.has(cat)) groups.set(cat, []);
    groups.get(cat).push(motion);
  }

  const showGroupHeaders = groups.size > 1;
  for (const [cat, items] of groups) {
    const groupEl = document.createElement("div");
    groupEl.className = "motion-group";
    const collapsed = showGroupHeaders && !needle && state.collapsedGroups.has(cat);
    groupEl.classList.toggle("is-collapsed", collapsed);

    if (showGroupHeaders) {
      const head = document.createElement("button");
      head.type = "button";
      head.className = "folder-head";
      head.innerHTML = `<span>${cat}</span><span class="folder-meta">${items.length}<svg class="folder-chev" viewBox="0 0 12 12" aria-hidden="true"><path d="M3 4.5 6 7.5 9 4.5"/></svg></span>`;
      head.addEventListener("click", () => {
        if (state.collapsedGroups.has(cat)) state.collapsedGroups.delete(cat);
        else state.collapsedGroups.add(cat);
        groupEl.classList.toggle("is-collapsed", state.collapsedGroups.has(cat));
      });
      groupEl.append(head);
    }

    const itemsWrap = document.createElement("div");
    itemsWrap.className = "folder-items";
    for (const motion of items) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "motion-item";
      button.textContent = motion.name;
      button.dataset.file = motion.file;
      button.classList.toggle("is-active", motion.file === state.motionMeta?.file);
      button.addEventListener("click", () => loadMotion(motion));
      itemsWrap.append(button);
    }
    groupEl.append(itemsWrap);
    ui.list.append(groupEl);
  }
}

function closeSheets() {
  ui.sheet.hidden = true;
  ui.motions.setAttribute("aria-expanded", "false");
  document.body.classList.remove("context-open");
}

async function loadMotion(meta) {
  closeSheets();
  ui.loader.classList.remove("is-hidden");
  ui.loaderMessage.textContent = "LOADING MOTION…";
  ui.loaderBar.style.width = "58%";
  const response = await fetch(`data/${meta.file}`);
  if (!response.ok) throw new Error(`Could not load ${meta.file}`);
  state.motion = await response.json();
  if (state.motion.schema_version < 2) {
    throw new Error("Demo data must be re-exported with body orientations");
  }
  state.motionMeta = meta;
  stage.setMotion(state.motion);
  state.frameFloat = 0;
  ui.timeline.max = String(Math.max(1, state.motion.frame_count - 1));
  ui.timeline.value = "0";
  updateRangeFill(ui.timeline);

  const uniqueCats = new Set(state.index.motions.map((m) => m.category || "Motions"));
  ui.category.textContent = uniqueCats.size > 1 ? (meta.category || "") : "";
  ui.name.textContent = meta.name;

  const hasWorld = Boolean(state.motion.has_world_model && state.motion.frames.world?.length);
  const hasGoal = Boolean(state.motion.frames.goal?.length);
  ui.world.disabled = !hasWorld;
  ui.goal.disabled = !hasGoal;
  setToggle(ui.world, "world", hasWorld && state.visible.world);
  if (!hasWorld && !state.visible.sim && !(hasGoal && state.visible.goal)) {
    setToggle(ui.sim, "sim", true);
  } else {
    setToggle(ui.sim, "sim", state.visible.sim);
  }
  setToggle(ui.goal, "goal", hasGoal && state.visible.goal);

  renderMotionList(ui.filter.value);
  ui.loaderBar.style.width = "100%";
  ui.loader.classList.add("is-hidden");
  if (!hasWorld) showNotice();
  updateReadout();
}

function showMissingData() {
  ui.loaderMessage.textContent = "NO DEMO DATA EXPORTED YET";
  ui.loaderBar.style.width = "100%";
  ui.step.textContent = "Run demo/tools/build_demo_dataset.py with --output-dir demo/data.";
}

async function boot() {
  try {
    ui.loaderMessage.textContent = "LOADING Q1 V3 (0/24)…";
    await stage.loadModel((progress, _name, done, total) => {
      ui.loaderMessage.textContent = `LOADING Q1 V3 (${done}/${total})…`;
      ui.loaderBar.style.width = `${Math.max(8, Math.round(progress * 78))}%`;
    });
    ui.loaderMessage.textContent = "LOADING MOTIONS…";
    ui.loaderBar.style.width = "82%";
    const index = await loadMotionIndex();
    if (!index) {
      showMissingData();
      return;
    }
    state.index = index;
    renderMotionList();
    await loadMotion(state.index.motions[0]);
    setPlaying(true);
  } catch (error) {
    ui.loaderMessage.textContent = "COULD NOT LOAD THE Q1 DEMO";
    ui.loaderBar.style.width = "100%";
    ui.step.textContent = error.message;
    console.warn(error);
  }
}

ui.world.addEventListener("click", () => {
  if (!state.motion?.has_world_model) { showNotice(); return; }
  setToggle(ui.world, "world", !state.visible.world);
});
ui.goal.addEventListener("click", () => {
  setToggle(ui.goal, "goal", !state.visible.goal);
});
ui.sim.addEventListener("click", () => {
  const visible = !state.visible.sim;
  setToggle(ui.sim, "sim", visible);
  if (visible) showCaption("sim");
});
ui.viewReset.addEventListener("click", resetCamera);
ui.reset.addEventListener("click", resetMotion);
ui.play.addEventListener("click", () => setPlaying(!state.playing));

ui.timeline.addEventListener("pointerdown", () => { state.scrubbing = true; });
ui.timeline.addEventListener("input", () => {
  state.frameFloat = Number(ui.timeline.value);
  stage.snapCamera();
  updateRangeFill(ui.timeline);
  updateReadout();
});
window.addEventListener("pointerup", () => { state.scrubbing = false; });

ui.speed.addEventListener("click", () => {
  state.speedIndex = (state.speedIndex + 1) % SPEEDS.length;
  updateSpeedUI();
});

ui.context.addEventListener("click", () => {
  ui.sheet.hidden = true;
  ui.motions.setAttribute("aria-expanded", "false");
  document.body.classList.toggle("context-open");
});
ui.motions.addEventListener("click", () => {
  document.body.classList.remove("context-open");
  const open = ui.sheet.hidden;
  ui.sheet.hidden = !open;
  ui.motions.setAttribute("aria-expanded", String(open));
  if (open) ui.filter.focus();
});
ui.filter.addEventListener("input", () => renderMotionList(ui.filter.value));

canvas.addEventListener("pointerdown", (event) => {
  state.dragging = true;
  state.pointer = [event.clientX, event.clientY];
  canvas.setPointerCapture(event.pointerId);
  closeSheets();
});
canvas.addEventListener("pointermove", (event) => {
  if (!state.dragging) return;
  const dx = event.clientX - state.pointer[0];
  const dy = event.clientY - state.pointer[1];
  state.yaw += dx * 0.006;
  state.pitch = Math.max(-0.18, Math.min(0.68, state.pitch + dy * 0.004));
  stage.setCamera(state.yaw, state.pitch, state.zoom);
  state.pointer = [event.clientX, event.clientY];
});
canvas.addEventListener("pointerup", () => { state.dragging = false; });
canvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  state.zoom = Math.max(0.55, Math.min(1.8, state.zoom * Math.exp(-event.deltaY * 0.001)));
  stage.setCamera(state.yaw, state.pitch, state.zoom);
}, { passive: false });

document.addEventListener("visibilitychange", () => {
  if (document.hidden && state.playing) setPlaying(false);
});

window.addEventListener("keydown", (event) => {
  if (event.target instanceof HTMLInputElement) return;
  const key = event.key.toLowerCase();
  if (event.key === " ") { event.preventDefault(); setPlaying(!state.playing); }
  else if (key === "r") resetMotion();
  else if (key === "v") resetCamera();
  else if (key === "w") ui.world.click();
  else if (key === "g") ui.goal.click();
  else if (key === "s") ui.sim.click();
  else if (event.key === "[") {
    state.speedIndex = Math.max(0, state.speedIndex - 1);
    updateSpeedUI();
  } else if (event.key === "]") {
    state.speedIndex = Math.min(SPEEDS.length - 1, state.speedIndex + 1);
    updateSpeedUI();
  } else if (event.key === ",") stepFrame(-1);
  else if (event.key === ".") stepFrame(1);
  else if (event.key === "Escape") closeSheets();
});
window.addEventListener("resize", resize);

document.body.classList.toggle("comparison-mode", state.visible.sim);
updateSpeedUI();
resize();
boot();
requestAnimationFrame(animate);
