const STORE_KEY = "shorts.workflows.v1";
const DRAFT_KEY = "shorts.workflow.draft.v1";
const NODES = [
  ["intake", "Intake"],
  ["brief", "Brief"],
  ["research", "Research"],
  ["write_script", "Write script"],
  ["script_critic", "Script critic"],
  ["build_scenes", "Build scenes"],
  ["visuals", "Visuals"],
  ["scene_critic", "Scene critic"],
  ["ready", "Ready for review"],
  ["needs_human", "Needs a person"],
  ["package", "Package"],
];

const graphEl = document.querySelector("#graph");
const form = document.querySelector("#run-form");
const statusLine = document.querySelector("#status-line");
const formError = document.querySelector("#form-error");
const runError = document.querySelector("#form-error-run");
const seconds = document.querySelector("#seconds");
const secondsLabel = document.querySelector("#seconds-label");
const runTiming = document.querySelector("#run-timing");
let runStartedAt = 0;
let activeId = "";
let pollTimer = 0;
let videoPollTimer = 0;
let activeVideoSlug = "";
let lastVideoData = null;
let lastLoggedStatus = "";
let lastLoggedError = "";

function renderGraph(active, done, rewrites) {
  graphEl.innerHTML = NODES.map(([id, label]) => {
    const state = active === id ? "active" : done.has(id) ? (rewrites.has(id) ? "rewrite" : "done") : "";
    const detail = active === id ? "Running" : done.has(id) ? "Done" : "Waiting";
    return `<li class="${state}" data-node="${id}"><span class="dot"></span><span><span class="node-name">${label}</span><span class="node-state">${detail}</span></span></li>`;
  }).join("");
}

renderGraph("", new Set(), new Set());

function loadStore() {
  try {
    const parsed = JSON.parse(localStorage.getItem(STORE_KEY) || "null");
    if (parsed && Array.isArray(parsed.workflows)) return parsed;
  } catch (_error) {
    return { workflows: [] };
  }
  return { workflows: [] };
}

function saveStore(store) {
  localStorage.setItem(STORE_KEY, JSON.stringify(store));
}

function upsertWorkflow(record) {
  const store = loadStore();
  const index = store.workflows.findIndex((item) => item.id === record.id);
  if (index >= 0) store.workflows[index] = record;
  else store.workflows.unshift(record);
  saveStore(store);
  return record;
}

function findWorkflow(id) {
  return loadStore().workflows.find((item) => item.id === id) || null;
}

function showView(name) {
  document.querySelector("#list-view").hidden = name !== "list";
  document.querySelector("#form-view").hidden = name !== "form";
  document.querySelector("#run-view").hidden = name !== "run";
}

async function loadBenchmarks() {
  const section = document.querySelector("#benchmark-section");
  const grid = document.querySelector("#benchmark-grid");
  if (!section || !grid) return;
  try {
    const res = await fetch("/api/benchmarks");
    if (!res.ok) return;
    const data = await res.json();
    const items = Array.isArray(data.items) ? data.items : [];
    section.hidden = items.length === 0;
    grid.innerHTML = items.map((item) => {
      const vidFile = item.preview_file || item.root_mp4 || "";
      const vidUrl = vidFile ? `/api/benchmarks/${encodeURIComponent(item.run_id)}/video/${encodeURIComponent(vidFile)}` : "";
      const resLabel = item.width && item.height ? `${item.width}×${item.height}` : "";
      const durLabel = item.duration_seconds ? `${Number(item.duration_seconds).toFixed(1)}s` : "";
      const costLabel = item.est_total_cost_usd != null ? `$${Number(item.est_total_cost_usd).toFixed(2)}` : "";
      const scoreBadge = item.score != null
        ? `<span class="bench-badge ${item.approved ? "ok" : ""}">${Number(item.score).toFixed(2)}/10${item.approved ? " · Approved" : ""}</span>`
        : `<span class="bench-badge">Gate clip</span>`;
      const meta = [item.model_profile, resLabel, durLabel, costLabel].filter(Boolean).join(" · ");
      const flags = [
        item.has_voiceover ? "Audio" : "Silent",
        item.has_captions ? "Captions" : "",
      ].filter(Boolean).join(" + ");
      return `
        <article class="bench-card">
          ${vidUrl ? `<video class="bench-video" controls preload="metadata" playsinline src="${escapeHtml(vidUrl)}"></video>` : ""}
          <div class="bench-body">
            <div class="bench-top">
              <strong>${escapeHtml(item.run_id)}</strong>
              ${scoreBadge}
            </div>
            <p class="bench-meta">${escapeHtml(meta || flags)}</p>
            <p class="bench-meta">${escapeHtml(flags)}</p>
            <div class="inline-actions">
              ${item.has_package ? `<button type="button" class="secondary bench-open" data-bench="${escapeHtml(item.run_id)}">Open workflow</button>` : `<button type="button" class="secondary bench-open" data-bench="${escapeHtml(item.run_id)}">View clip</button>`}
              ${vidUrl ? `<a class="bench-link" href="${escapeHtml(vidUrl)}" download="${escapeHtml(item.run_id)}_${escapeHtml(vidFile)}">Download</a>` : ""}
            </div>
          </div>
        </article>`;
    }).join("");
  } catch (_err) {
    return;
  }
}

function renderList() {
  const workflows = loadStore().workflows;
  const list = document.querySelector("#workflow-list");
  document.querySelector("#list-empty").hidden = workflows.length > 0;
  list.innerHTML = workflows.map((item) => (
    `<li><button type="button" data-id="${escapeHtml(item.id)}">${escapeHtml(item.name)}<span class="status">${escapeHtml(item.topic || "")} · ${escapeHtml(item.status || "saved")}</span></button></li>`
  )).join("");
  loadBenchmarks();
}

function readForm() {
  return {
    planner: document.querySelector("#planner").value,
    name: document.querySelector("#workflow-name").value.trim(),
    topic: document.querySelector("#topic").value.trim(),
    subject: document.querySelector("#subject").value.trim(),
    action: document.querySelector("#action").value.trim(),
    setting: document.querySelector("#setting").value.trim(),
    shot_type: document.querySelector("#shot-type").value.trim(),
    camera_move: document.querySelector("#camera-move").value.trim(),
    lighting: document.querySelector("#lighting").value.trim(),
    style: document.querySelector("#style").value.trim(),
    avoid: document.querySelector("#avoid").value.trim(),
    duration_seconds: Number(seconds.value),
    generate_images: document.querySelector("#images").checked,
  };
}

function writeForm(inputs) {
  document.querySelector("#workflow-name").value = inputs.name || "";
  document.querySelector("#topic").value = inputs.topic || "";
  document.querySelector("#subject").value = inputs.subject || "";
  document.querySelector("#action").value = inputs.action || "";
  document.querySelector("#setting").value = inputs.setting || "";
  document.querySelector("#shot-type").value = inputs.shot_type || "";
  document.querySelector("#camera-move").value = inputs.camera_move || "";
  document.querySelector("#lighting").value = inputs.lighting || "";
  document.querySelector("#style").value = inputs.style || "";
  document.querySelector("#avoid").value = inputs.avoid || "";
  document.querySelector("#planner").value = inputs.planner || "grok";
  seconds.value = String(inputs.duration_seconds || 40);
  secondsLabel.textContent = `${seconds.value}s`;
  document.querySelector("#images").checked = Boolean(inputs.generate_images);
  syncPlanner();
}

function saveDraft() {
  localStorage.setItem(DRAFT_KEY, JSON.stringify(readForm()));
}

function loadDraft() {
  try {
    const draft = JSON.parse(localStorage.getItem(DRAFT_KEY) || "null");
    if (draft) writeForm(draft);
  } catch (_error) {
    return;
  }
}

async function readError(response, fallback) {
  try {
    const payload = await response.json();
    if (payload.error) return payload.error;
  } catch (_error) {
    return fallback;
  }
  return fallback;
}

function rememberServerRun(record, payload) {
  const next = {
    ...record,
    id: payload.id || record.id,
    status: payload.status || record.status,
    last_node: payload.last_node || "",
    state: payload.state || record.state || {},
    error: payload.error || "",
    updatedAt: Date.now(),
  };
  upsertWorkflow(next);
  return next;
}

function paintRun(record) {
  activeId = record.id;
  document.querySelector("#run-name").textContent = record.name || "Workflow";
  document.querySelector("#run-topic").textContent = record.topic || "";
  const state = record.state || {};
  const done = new Set();
  const order = NODES.map(([id]) => id);
  const lastIndex = order.indexOf(record.last_node);
  const hasScenes = Boolean(state.scenes && Array.isArray(state.scenes.scenes) && state.scenes.scenes.length);
  const skipped = new Set();
  if (record.status === "awaiting_review") skipped.add("needs_human");
  if (record.status === "needs_human") {
    skipped.add("ready");
    if (!hasScenes) {
      skipped.add("build_scenes");
      skipped.add("visuals");
      skipped.add("scene_critic");
    }
  }
  order.forEach((id, index) => {
    if (lastIndex >= 0 && index <= lastIndex && !skipped.has(id)) done.add(id);
  });
  const running = record.status === "running";
  const next = running ? nextNode(record.last_node, state) : "";
  renderGraph(next, done, new Set());
  statusLine.textContent = statusText(record);
  if (record.status === "running") runTiming.textContent = "Running.";
  else runTiming.textContent = statusText(record);
  if (state.script || state.scenes) showResults(state);
  else {
    document.querySelector("#empty").hidden = false;
    document.querySelector("#results").hidden = true;
  }
  const canResume = ["paused", "stopped", "error"].includes(record.status);
  document.querySelector("#resume-run").hidden = !canResume;
  document.querySelector("#restart-run").hidden = running;
  document.querySelector("#pause-run").disabled = !running;
  document.querySelector("#stop-run").disabled = !running;
  document.querySelector("#cancel-run").disabled = !running;
  if (record.error) {
    runError.hidden = false;
    runError.textContent = record.error;
  } else {
    runError.hidden = true;
  }
}

function statusText(record) {
  if (record.status === "running") {
    const next = nextNode(record.last_node, record.state || {});
    return next ? `${labelFor(next)} is running.` : "Running.";
  }
  if (record.status === "paused") return "Paused. Resume to continue from the last finished step.";
  if (record.status === "stopped") return "Stopped. The finished steps are saved.";
  if (record.status === "cancelled") return "Cancelled.";
  if (record.status === "awaiting_review") return "Ready for your review.";
  if (record.status === "needs_human") return "Stopped for a person.";
  if (record.status === "error") return "The run stopped.";
  return record.status || "Saved.";
}

async function refreshActive() {
  if (!activeId) return;
  const record = findWorkflow(activeId);
  if (!record) return;
  try {
    const response = await fetch(`/api/runs/${activeId}`);
    if (response.status === 404) {
      if (record.status === "running") {
        record.status = record.last_node ? "stopped" : "saved";
        record.error = "This browser still has the workflow. Resume to continue from the last saved step.";
        upsertWorkflow(record);
      }
      paintRun(findWorkflow(activeId));
      return;
    }
    if (!response.ok) return;
    const payload = await response.json();
    const updated = rememberServerRun(record, payload);
    recordLogUpdate(updated);
    if (!document.querySelector("#run-view").hidden) paintRun(updated);
    renderList();
    if (updated.status !== "running") stopPolling();
  } catch (_error) {
    return;
  }
}

function startPolling() {
  stopPolling();
  pollTimer = window.setInterval(refreshActive, 1000);
}

function stopPolling() {
  if (pollTimer) window.clearInterval(pollTimer);
  pollTimer = 0;
}

function stopVideoPolling() {
  if (videoPollTimer) window.clearInterval(videoPollTimer);
  videoPollTimer = 0;
}

function startVideoPolling() {
  stopVideoPolling();
  videoPollTimer = window.setInterval(() => refreshVideoStatus(activeVideoSlug), 5000);
}

function selectedVideoTarget() {
  const raw = document.querySelector("#video-provider").value || "modal:h100_a14b_fast";
  if (raw.startsWith("modal:")) {
    return { provider: "modal", profile: raw.slice("modal:".length) };
  }
  return { provider: "kaggle", profile: "h100_a14b_fast" };
}

function updateVideoButton(data) {
  const btn = document.querySelector("#generate-video");
  const modeEl = document.querySelector("#video-mode");
  const providerEl = document.querySelector("#video-provider");
  const chainEl = document.querySelector("#video-chain");
  const hintEl = document.querySelector("#video-setup-hint");
  const target = selectedVideoTarget();
  const isModal = target.provider === "modal";
  const ready = isModal ? Boolean(data.modal_available) : Boolean(data.kaggle_available);
  const label = isModal ? "Modal" : "Kaggle";

  btn.disabled = Boolean(data.active) || !ready;
  modeEl.disabled = Boolean(data.active);
  providerEl.disabled = Boolean(data.active);
  if (chainEl) chainEl.disabled = Boolean(data.active) || !isModal;

  if (data.active) {
    btn.textContent = data.provider === "modal" ? "Running on Modal…" : "Running on Kaggle…";
  } else if (!ready) {
    btn.textContent = `${label} not configured`;
  } else if (data.final_video || (data.clips && data.clips.length)) {
    btn.textContent = `Regenerate on ${label}`;
  } else {
    btn.textContent = `Generate on ${label}`;
  }

  if (isModal && !data.modal_available) {
    hintEl.hidden = false;
    hintEl.textContent = "Run `.venv/bin/modal setup` then `.venv/bin/modal deploy modal_app/wan_video.py` to enable Modal.";
  } else {
    hintEl.hidden = true;
  }
}

function paintVideo(slug, data) {
  const section = document.querySelector("#video-section");
  const statusEl = document.querySelector("#video-status");
  const providerEl = document.querySelector("#video-provider");
  const modeEl = document.querySelector("#video-mode");
  const chainEl = document.querySelector("#video-chain");
  const errEl = document.querySelector("#video-error");
  const metaEl = document.querySelector("#video-meta");
  const playerWrap = document.querySelector("#video-player-wrap");
  const player = document.querySelector("#video-player");
  const dl = document.querySelector("#video-download");
  const dlClean = document.querySelector("#video-download-clean");
  const clipsEl = document.querySelector("#video-clips");

  if (!slug) {
    section.hidden = true;
    return;
  }
  lastVideoData = data;
  section.hidden = false;
  statusEl.textContent = data.message || "Ready to generate video.";

  if (data.provider && providerEl.dataset.slug !== slug) {
    providerEl.value = data.provider === "modal" ? `modal:${data.profile || "h100_a14b_fast"}` : "kaggle";
    providerEl.dataset.slug = slug;
  }
  if (chainEl && typeof data.chain === "boolean" && chainEl.dataset.slug !== slug) {
    chainEl.checked = data.chain;
    chainEl.dataset.slug = slug;
  }

  if (data.mode && !data.active && modeEl.dataset.slug !== slug) {
    modeEl.value = data.has_stills ? data.mode : "t2v";
    modeEl.dataset.slug = slug;
  }
  const i2vOption = modeEl.querySelector('option[value="i2v"]');
  if (i2vOption) i2vOption.disabled = !data.has_stills;
  if (!data.has_stills) modeEl.value = "t2v";

  updateVideoButton(data);

  if (data.error) {
    errEl.hidden = false;
    errEl.textContent = data.error;
  } else {
    errEl.hidden = true;
  }

  if (data.kernel_url) {
    metaEl.hidden = false;
    const prefix = data.provider === "modal" ? "Modal" : "Kernel";
    metaEl.innerHTML = `${prefix}: <a href="${escapeHtml(data.kernel_url)}" target="_blank" rel="noopener">${escapeHtml(data.kernel || data.kernel_url)}</a>`;
  } else {
    metaEl.hidden = true;
  }

  if (data.final_video) {
    const stamp = encodeURIComponent(String(Math.round(data.finished_at || data.updated_at || 0)));
    const url = `/api/output/${encodeURIComponent(slug)}/video/${encodeURIComponent(data.final_video)}?v=${stamp}`;
    playerWrap.hidden = false;
    if (player.dataset.key !== url) {
      player.dataset.key = url;
      player.muted = false;
      player.src = url;
      player.load();
      dl.href = url;
    }
    if (dlClean) {
      if (data.final_clean) {
        dlClean.hidden = false;
        dlClean.href = `/api/output/${encodeURIComponent(slug)}/video/${encodeURIComponent(data.final_clean)}?v=${stamp}`;
      } else {
        dlClean.hidden = true;
      }
    }
  } else {
    playerWrap.hidden = true;
    player.dataset.key = "";
    player.removeAttribute("src");
    if (dlClean) dlClean.hidden = true;
  }

  const clips = Array.isArray(data.clips) ? data.clips : [];
  if (clips.length) {
    clipsEl.hidden = false;
    const stamp = encodeURIComponent(String(Math.round(data.finished_at || data.updated_at || 0)));
    clipsEl.innerHTML = clips
      .map((name) => {
        const url = `/api/output/${encodeURIComponent(slug)}/video/${encodeURIComponent(name)}?v=${stamp}`;
        const match = String(name).match(/scene_(\d+)/);
        const num = match ? Number(match[1]) : 0;
        const reroll = num && !data.active && data.modal_available
          ? ` <button type="button" class="secondary mini-btn" data-reroll-clip="${num}">Reroll</button>`
          : "";
        const take = data.takes?.[name];
        const review = take && !data.active
          ? `<details><summary>${escapeHtml(take.review.decision || "Review take")}</summary>
               <label>Timecode and feedback <input maxlength="1200" value="${escapeHtml(take.review.note || "")}"></label>
               <button type="button" data-review="approved" data-shot="${num}" data-take="${escapeHtml(take.version)}">Approve</button>
               <button type="button" data-review="revise" data-shot="${num}" data-take="${escapeHtml(take.version)}">Request change</button>
               <span role="status"></span></details>` : "";
        return `<li><a href="${url}" target="_blank" rel="noopener">${escapeHtml(name)}</a>${reroll}${review}</li>`;
      })
      .join("");
  } else {
    clipsEl.hidden = true;
    clipsEl.innerHTML = "";
  }
}

document.addEventListener("click", async (event) => {
  const button = event.target.closest("button[data-review]");
  if (!button) return;
  const panel = button.closest("details");
  const status = panel.querySelector("[role=status]");
  const note = panel.querySelector("input").value.trim();
  try {
    const response = await fetch(`/api/output/${encodeURIComponent(activeVideoSlug)}/review/${button.dataset.shot}`, {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({take: button.dataset.take, decision: button.dataset.review, note}),
    });
    if (!response.ok) throw new Error(await readError(response, "Review could not be saved."));
    panel.querySelector("summary").textContent = button.dataset.review;
    status.textContent = "Saved";
  } catch (error) {
    status.textContent = error.message;
  }
});

function paintAudio(slug, data) {
  const wrap = document.querySelector("#audio-player-wrap");
  const player = document.querySelector("#audio-player");
  const dl = document.querySelector("#audio-download");
  const dlAss = document.querySelector("#captions-download");
  const statusEl = document.querySelector("#audio-status");
  if (!slug || !data) return;
  if (data.has_voiceover) {
    const stamp = encodeURIComponent(String(Math.round(Date.now() / 1000)));
    const url = `/api/output/${encodeURIComponent(slug)}/audio/voiceover.wav?v=${stamp}`;
    wrap.hidden = false;
    player.muted = false;
    player.src = url;
    player.load();
    dl.href = url;
    if (data.has_captions) {
      dlAss.hidden = false;
      dlAss.href = `/api/output/${encodeURIComponent(slug)}/audio/captions.ass?v=${stamp}`;
    } else {
      dlAss.hidden = true;
    }
    statusEl.textContent = "Voiceover & captions ready.";
  } else {
    wrap.hidden = true;
    dlAss.hidden = true;
    statusEl.textContent = "Generate voiceover first so video lengths match real narration.";
  }
}

async function refreshAudioInfo(slug) {
  if (!slug || slug !== activeVideoSlug) return;
  try {
    const response = await fetch(`/api/output/${encodeURIComponent(slug)}/audio`);
    if (!response.ok) return;
    const data = await response.json();
    paintAudio(slug, data);
  } catch (_error) {
    return;
  }
}

async function triggerVideoRun(onlyScene) {
  if (!activeVideoSlug) return;
  const target = selectedVideoTarget();
  const mode = document.querySelector("#video-mode").value || "i2v";
  const aspect_ratio = (document.querySelector("#video-aspect") && document.querySelector("#video-aspect").value) || "9:16";
  const upscale = document.querySelector("#video-upscale") ? Boolean(document.querySelector("#video-upscale").checked) : true;
  const rife = document.querySelector("#video-rife") ? Boolean(document.querySelector("#video-rife").checked) : true;
  const colormatch = document.querySelector("#video-colormatch") ? Boolean(document.querySelector("#video-colormatch").checked) : true;
  const ambience = (document.querySelector("#audio-ambience") && document.querySelector("#audio-ambience").value) || "auto";
  const chain = Boolean(document.querySelector("#video-chain").checked);
  const errEl = document.querySelector("#video-error");
  errEl.hidden = true;
  const btn = document.querySelector("#generate-video");
  btn.disabled = true;
  btn.textContent = "Starting…";
  try {
    const body = { provider: target.provider, profile: target.profile, mode, aspect_ratio, upscale, rife, colormatch, ambience, chain };
    if (onlyScene) {
      body.provider = "modal";
      body.only_scene = Number(onlyScene);
    }
    const response = await fetch(`/api/output/${encodeURIComponent(activeVideoSlug)}/video`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Could not start video generation.");
    paintVideo(activeVideoSlug, payload);
    startVideoPolling();
  } catch (error) {
    if (lastVideoData) updateVideoButton(lastVideoData);
    else {
      btn.disabled = false;
      btn.textContent = "Generate video";
    }
    errEl.hidden = false;
    errEl.textContent = error.message;
  }
}

async function triggerKeyframes(onlyScene) {
  if (!activeVideoSlug) return;
  const statusEl = document.querySelector("#keyframe-status");
  const btn = document.querySelector("#generate-keyframes");
  btn.disabled = true;
  statusEl.textContent = onlyScene ? `Regenerating scene ${onlyScene} keyframe…` : "Generating consistent keyframes on Modal…";
  try {
    const aspect_ratio = (document.querySelector("#video-aspect") && document.querySelector("#video-aspect").value) || "9:16";
    const body = onlyScene
      ? { only_scene: Number(onlyScene), aspect_ratio, i2v_only: false }
      : { aspect_ratio, i2v_only: true };
    const response = await fetch(`/api/output/${encodeURIComponent(activeVideoSlug)}/keyframes`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Keyframe generation failed.");
    statusEl.textContent = `Updated ${payload.updated.length} keyframe(s).`;
    const pkgRes = await fetch(`/api/output/${encodeURIComponent(activeVideoSlug)}/package`);
    if (pkgRes.ok) {
      const pkg = await pkgRes.json();
      const rec = findWorkflow(activeId);
      if (rec) {
        rec.state = { ...(rec.state || {}), scenes: pkg.scenes, creative_bible: pkg.creative_bible };
        upsertWorkflow(rec);
        document.querySelector("#stills-grid").dataset.key = "";
        showResults(rec.state);
      }
    }
    refreshVideoStatus(activeVideoSlug);
  } catch (error) {
    statusEl.textContent = error.message;
  } finally {
    btn.disabled = false;
  }
}

async function refreshVideoStatus(slug) {
  if (!slug || slug !== activeVideoSlug) return;
  try {
    const response = await fetch(`/api/output/${encodeURIComponent(slug)}/video`);
    if (!response.ok) return;
    const data = await response.json();
    if (slug !== activeVideoSlug) return;
    paintVideo(slug, data);
    if (data.active) startVideoPolling();
    else stopVideoPolling();
  } catch (_error) {
    return;
  }
}

async function openWorkflow(id) {
  const record = findWorkflow(id);
  if (!record) return;
  stopVideoPolling();
  activeVideoSlug = "";
  showView("run");
  paintRun(record);
  startLog();
  await refreshActive();
  if ((findWorkflow(id) || {}).status === "running") startPolling();
}

seconds.addEventListener("input", () => {
  secondsLabel.textContent = `${seconds.value}s`;
  saveDraft();
});

form.addEventListener("input", saveDraft);

fetch("/api/health")
  .then((response) => response.json())
  .then((payload) => {
    const modeEl = document.querySelector("#mode");
    modeEl.textContent = payload.grok ? "Grok ready" : "Offline · fixtures";
    modeEl.classList.toggle("live", Boolean(payload.grok));
    modeEl.classList.toggle("offline", !payload.grok);
  })
  .catch(() => {
    const modeEl = document.querySelector("#mode");
    modeEl.textContent = "Server unavailable";
    modeEl.classList.add("offline");
  });

function syncPlanner() {
  const images = document.querySelector("#images");
  images.disabled = document.querySelector("#planner").value === "modal_fiction";
  if (images.disabled) images.checked = false;
}
document.querySelector("#planner").addEventListener("change", () => {
  syncPlanner();
  saveDraft();
});

document.querySelector("#new-workflow").addEventListener("click", () => {
  formError.hidden = true;
  loadDraft();
  showView("form");
});

document.querySelector("#back-to-list").addEventListener("click", () => {
  saveDraft();
  renderList();
  showView("list");
});

document.querySelector("#run-back").addEventListener("click", () => {
  stopPolling();
  stopVideoPolling();
  activeVideoSlug = "";
  renderList();
  showView("list");
});

document.querySelector("#workflow-list").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-id]");
  if (button) openWorkflow(button.dataset.id);
});

const benchGridEl = document.querySelector("#benchmark-grid");
if (benchGridEl) {
  benchGridEl.addEventListener("click", async (event) => {
    const btn = event.target.closest("button[data-bench]");
    if (!btn) return;
    const runId = btn.dataset.bench;
    try {
      const res = await fetch(`/api/benchmarks/${encodeURIComponent(runId)}/package`);
      if (!res.ok) return;
      const pkg = await res.json();
      activeVideoSlug = "";
      document.querySelector("#run-name").textContent = `Benchmark · ${runId}`;
      document.querySelector("#run-topic").textContent = pkg.topic || runId;
      const reg = pkg.registry || {};
      const m = reg.measured || {};
      const rev = reg.subjective_review || {};
      const timingParts = [];
      if (m.final_width && m.final_height) timingParts.push(`${m.final_width}×${m.final_height}`);
      if (m.final_duration_seconds) timingParts.push(`${Number(m.final_duration_seconds).toFixed(1)}s`);
      if (m.est_total_cost_usd != null) timingParts.push(`est. $${Number(m.est_total_cost_usd).toFixed(2)}`);
      if (rev.overall_weighted != null) timingParts.push(`score ${Number(rev.overall_weighted).toFixed(2)}/10`);
      document.querySelector("#status-line").textContent = rev.approved ? "Approved benchmark (read-only)" : "Saved benchmark (read-only)";
      document.querySelector("#run-timing").textContent = timingParts.join(" · ") || "Loaded from output/benchmarks/";
      showView("run");
      showResults(pkg);

      // Populate Graph panel with completed LangGraph + GPU pipeline stages.
      const graphEl = document.querySelector("#graph");
      const doneList = Array.isArray(pkg.nodes_done) ? pkg.nodes_done : [];
      if (graphEl) {
        const displayNodes = doneList.length ? doneList : ["render_wan22", "qa"];
        graphEl.innerHTML = displayNodes.map((n) => (
          `<li class="done"><span class="dot"></span><div><span class="node-name">${escapeHtml(n)}</span><span class="node-state">Completed</span></div></li>`
        )).join("");
      }

      // Populate Critic panel with measured metrics + subjective review findings.
      if (rev.overall_weighted != null || m.est_total_cost_usd != null) {
        const cl = document.querySelector("#critic-line");
        const cf = document.querySelector("#critic-feedback");
        if (cl) cl.textContent = `Score: ${rev.overall_weighted ?? "—"}/10 (${rev.approved ? "Approved" : "Recorded"}) · Cost: $${m.est_total_cost_usd ?? "—"} · Motion Δ: ${m.avg_motion_delta ?? "—"}`;
        if (cf && Array.isArray(rev.findings)) {
          cf.innerHTML = rev.findings.map((f) => `<li>${escapeHtml(f)}</li>`).join("");
        }
      }

      // Populate Audio player when voiceover.wav exists.
      const audSection = document.querySelector("#audio-section");
      if (audSection && pkg.has_voiceover) {
        audSection.hidden = false;
        const ap = document.querySelector("#audio-player");
        const aw = document.querySelector("#audio-player-wrap");
        const ad = document.querySelector("#audio-download");
        const cd = document.querySelector("#captions-download");
        const voUrl = `/api/benchmarks/${encodeURIComponent(runId)}/audio/voiceover.wav`;
        if (ap && aw && ad) {
          ap.src = voUrl;
          ad.href = voUrl;
          aw.hidden = false;
        }
        if (cd && pkg.has_captions) {
          cd.href = `/api/benchmarks/${encodeURIComponent(runId)}/audio/captions.ass`;
          cd.hidden = false;
        }
      }

      // Populate Video player with the real preview file (final.mp4, final_clean.mp4, or gate clip).
      const vidSection = document.querySelector("#video-section");
      if (vidSection && pkg.preview_file) {
        vidSection.hidden = false;
        const vidUrl = `/api/benchmarks/${encodeURIComponent(runId)}/video/${encodeURIComponent(pkg.preview_file)}`;
        const player = document.querySelector("#video-player");
        const wrap = document.querySelector("#video-player-wrap");
        const dl = document.querySelector("#video-download");
        const dlc = document.querySelector("#video-download-clean");
        if (player && wrap && dl) {
          player.src = vidUrl;
          dl.href = vidUrl;
          dl.download = `${runId}_${pkg.preview_file}`;
          wrap.hidden = false;
        }
        if (dlc && pkg.has_clean) {
          dlc.href = `/api/benchmarks/${encodeURIComponent(runId)}/video/final_clean.mp4`;
          dlc.hidden = false;
        }
        const st = document.querySelector("#video-status");
        if (st) st.textContent = `Loaded benchmark video: ${runId}/${pkg.preview_file}`;
      }
      const stillsWrap = document.querySelector("#stills-wrap");
      const stillsGrid = document.querySelector("#stills-grid");
      if (stillsWrap && stillsGrid && Array.isArray(pkg.stills) && pkg.stills.length > 0) {
        stillsWrap.hidden = false;
        stillsGrid.innerHTML = pkg.stills.map((name) => {
          const url = `/api/benchmarks/${encodeURIComponent(runId)}/stills/${encodeURIComponent(name)}`;
          return `<figure class="still-card"><img src="${escapeHtml(url)}" alt="${escapeHtml(name)}" loading="lazy" /><figcaption>${escapeHtml(name)}</figcaption></figure>`;
        }).join("");
      }
    } catch (_err) {
      return;
    }
  });
}

function workflowInputs(record) {
  const saved = record.inputs || {};
  const state = record.state || {};
  return {
    planner: saved.planner || state.planner || "grok",
    name: saved.name || record.name || state.workflow_name || "",
    topic: saved.topic || record.topic || state.topic || "",
    subject: saved.subject ?? state.subject ?? "",
    action: saved.action ?? state.action ?? "",
    setting: saved.setting ?? state.setting ?? "",
    shot_type: saved.shot_type ?? state.shot_type ?? "",
    camera_move: saved.camera_move ?? state.camera_move ?? "",
    lighting: saved.lighting ?? state.lighting ?? "",
    style: saved.style ?? state.style ?? "",
    avoid: saved.avoid ?? state.avoid ?? "",
    duration_seconds: Number(saved.duration_seconds || state.duration_seconds || 40),
    generate_images: Boolean(saved.generate_images ?? state.generate_images),
  };
}

async function startRun(inputs, clearDraft) {
  const response = await fetch("/api/runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      planner: inputs.planner,
      topic: inputs.topic,
      workflow_name: inputs.name,
      subject: inputs.subject,
      action: inputs.action,
      setting: inputs.setting,
      shot_type: inputs.shot_type,
      camera_move: inputs.camera_move,
      lighting: inputs.lighting,
      style: inputs.style,
      avoid: inputs.avoid,
      duration_seconds: inputs.duration_seconds,
      generate_images: inputs.generate_images,
    }),
  });
  if (!response.ok) throw new Error(await readError(response, "The workflow server refused the run."));
  const payload = await response.json();
  const record = rememberServerRun({
    id: payload.id,
    name: inputs.name,
    topic: inputs.topic,
    inputs,
    status: payload.status,
    last_node: "",
    state: payload.state || {},
  }, payload);
  if (clearDraft) localStorage.removeItem(DRAFT_KEY);
  showView("run");
  paintRun(record);
  renderList();
  startLog();
  startPolling();
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const inputs = readForm();
  formError.hidden = true;
  if (!inputs.name) {
    formError.hidden = false;
    formError.textContent = "Name this workflow before starting it.";
    return;
  }
  if (!inputs.topic) {
    formError.hidden = false;
    formError.textContent = "Type a topic before running the workflow.";
    return;
  }
  saveDraft();
  try {
    await startRun(inputs, true);
  } catch (error) {
    formError.hidden = false;
    formError.textContent = error.message;
    showView("form");
  }
});

async function sendControl(action) {
  if (!activeId) return;
  runError.hidden = true;
  const response = await fetch(`/api/runs/${activeId}/${action}`, { method: "POST" });
  if (!response.ok) {
    runError.hidden = false;
    runError.textContent = await readError(response, "That control was refused.");
    return;
  }
  const payload = await response.json();
  const record = findWorkflow(activeId);
  if (record) paintRun(rememberServerRun(record, payload));
  if (action === "resume") startPolling();
  else startPolling();
}

document.querySelector("#pause-run").addEventListener("click", () => sendControl("pause"));
document.querySelector("#stop-run").addEventListener("click", () => sendControl("stop"));
document.querySelector("#cancel-run").addEventListener("click", () => sendControl("cancel"));
document.querySelector("#resume-run").addEventListener("click", async () => {
  const record = findWorkflow(activeId);
  if (!record) return;
  const response = await fetch(`/api/runs/${activeId}/resume`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ state: record.state || {}, last_node: record.last_node || "" }),
  });
  if (!response.ok) {
    runError.hidden = false;
    runError.textContent = await readError(response, "Could not resume that workflow.");
    return;
  }
  const payload = await response.json();
  paintRun(rememberServerRun(record, payload));
  startPolling();
});

document.querySelector("#restart-run").addEventListener("click", async () => {
  const record = findWorkflow(activeId);
  if (!record) return;
  const inputs = workflowInputs(record);
  runError.hidden = true;
  if (!inputs.topic) {
    runError.hidden = false;
    runError.textContent = "This workflow has no saved topic to restart.";
    return;
  }
  try {
    await startRun(inputs, false);
  } catch (error) {
    runError.hidden = false;
    runError.textContent = error.message;
  }
});

document.querySelector("#edit-run").addEventListener("click", () => {
  const record = findWorkflow(activeId);
  if (!record) return;
  stopPolling();
  stopVideoPolling();
  activeVideoSlug = "";
  formError.hidden = true;
  writeForm(workflowInputs(record));
  showView("form");
});

document.querySelector("#video-provider").addEventListener("change", () => {
  if (lastVideoData) updateVideoButton(lastVideoData);
});

document.querySelector("#generate-video").addEventListener("click", () => triggerVideoRun(null));

document.querySelector("#video-clips").addEventListener("click", (event) => {
  const btn = event.target.closest("button[data-reroll-clip]");
  if (btn) triggerVideoRun(Number(btn.dataset.rerollClip));
});

document.querySelector("#stills-grid").addEventListener("click", (event) => {
  const btn = event.target.closest("button[data-reroll-still]");
  if (btn) triggerKeyframes(Number(btn.dataset.rerollStill));
});

document.querySelector("#generate-keyframes").addEventListener("click", () => triggerKeyframes(null));

document.querySelector("#audio-speed").addEventListener("input", (event) => {
  document.querySelector("#audio-speed-label").textContent = `${Number(event.target.value).toFixed(2)}×`;
});

document.querySelector("#generate-audio").addEventListener("click", async () => {
  if (!activeVideoSlug) return;
  const btn = document.querySelector("#generate-audio");
  const statusEl = document.querySelector("#audio-status");
  const errEl = document.querySelector("#audio-error");
  errEl.hidden = true;
  btn.disabled = true;
  const provider = (document.querySelector("#audio-provider") && document.querySelector("#audio-provider").value) || "qwen3_tts";
  const ambience = (document.querySelector("#audio-ambience") && document.querySelector("#audio-ambience").value) || "auto";
  statusEl.textContent = provider === "qwen3_tts"
    ? "Synthesizing Qwen3-TTS 1.7B voiceover & verbatim captions…"
    : "Synthesizing Kokoro voiceover & verbatim captions on CPU…";
  try {
    const response = await fetch(`/api/output/${encodeURIComponent(activeVideoSlug)}/audio`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        tts_provider: provider,
        voice_id: document.querySelector("#audio-voice").value,
        speaking_speed: Number(document.querySelector("#audio-speed").value),
        ambience,
      }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Voiceover generation failed.");
    statusEl.textContent = `Ready (${payload.duration_seconds}s · ${payload.word_count} words · ${payload.voice_id}).`;
    paintAudio(activeVideoSlug, { has_voiceover: true, has_captions: true });
    if (payload.assembled && payload.assembled.final_video) refreshVideoStatus(activeVideoSlug);
    const pkgRes = await fetch(`/api/output/${encodeURIComponent(activeVideoSlug)}/package`);
    if (pkgRes.ok) {
      const pkg = await pkgRes.json();
      const rec = findWorkflow(activeId);
      if (rec) {
        rec.state = { ...(rec.state || {}), scenes: pkg.scenes };
        upsertWorkflow(rec);
        showResults(rec.state);
      }
    }
  } catch (error) {
    errEl.hidden = false;
    errEl.textContent = error.message;
    statusEl.textContent = "";
  } finally {
    btn.disabled = false;
  }
});

document.querySelector("#save-bible").addEventListener("click", async () => {
  if (!activeVideoSlug) return;
  const statusEl = document.querySelector("#bible-status");
  try {
    const parsed = JSON.parse(document.querySelector("#bible-json").value);
    const response = await fetch(`/api/output/${encodeURIComponent(activeVideoSlug)}/bible`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ creative_bible: parsed }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Could not save Creative Bible.");
    statusEl.textContent = "Saved.";
    const rec = findWorkflow(activeId);
    if (rec) {
      rec.state = { ...(rec.state || {}), creative_bible: payload.creative_bible };
      upsertWorkflow(rec);
    }
  } catch (error) {
    statusEl.textContent = error.message;
  }
});

function nextNode(node, state) {
  if (!node) return "intake";
  if (node === "script_critic") {
    if (state.script_critic && !state.script_critic.approved) {
      return Number(state.revision_count || 0) >= 3 ? "needs_human" : "write_script";
    }
    return "build_scenes";
  }
  if (node === "scene_critic") {
    if (state.scene_critic && !state.scene_critic.approved) {
      return Number(state.scene_revision_count || 0) >= 3 ? "needs_human" : "build_scenes";
    }
    return "ready";
  }
  if (node === "ready" || node === "needs_human") return "package";
  if (node === "package") return "";
  const order = ["intake", "brief", "research", "write_script", "script_critic", "build_scenes", "visuals", "scene_critic"];
  const index = order.indexOf(node);
  return order[index + 1] || "";
}

function labelFor(node) {
  return (NODES.find(([id]) => id === node) || [node, node])[1];
}

function showResults(state) {
  if (!state.script && !state.scenes) return;
  document.querySelector("#empty").hidden = true;
  document.querySelector("#results").hidden = false;
  const bibleSection = document.querySelector("#bible-section");
  if (state.creative_bible) {
    bibleSection.hidden = false;
    const bible = state.creative_bible;
    const entCount = Array.isArray(bible.entities) ? bible.entities.length : 0;
    document.querySelector("#bible-summary").textContent = `${bible.genre || "general"} · ${bible.continuity_mode || "single_subject"} · ${entCount} entit${entCount === 1 ? "y" : "ies"}`;
    const bibleInput = document.querySelector("#bible-json");
    if (document.activeElement !== bibleInput) {
      bibleInput.value = JSON.stringify(bible, null, 2);
    }
    if (bible.audio) {
      const voiceEl = document.querySelector("#audio-voice");
      const provEl = document.querySelector("#audio-provider");
      if (voiceEl.dataset.slug !== outputSlug(state.output_dir)) {
        const prov = (provEl && provEl.value) || "qwen3_tts";
        if (prov === "qwen3_tts") {
          const desc = String(bible.audio.voice_description || "").toLowerCase();
          voiceEl.value = bible.audio.qwen_speaker || (/(female|woman|she|her)/.test(desc) ? "Serena" : "Ryan");
        } else if (bible.audio.voice_id) {
          voiceEl.value = bible.audio.voice_id;
        }
        voiceEl.dataset.slug = outputSlug(state.output_dir);
      }
    }
    if (bible.audio && bible.audio.speaking_speed) {
      const speedEl = document.querySelector("#audio-speed");
      if (speedEl.dataset.slug !== outputSlug(state.output_dir)) {
        speedEl.value = String(bible.audio.speaking_speed);
        document.querySelector("#audio-speed-label").textContent = `${Number(bible.audio.speaking_speed).toFixed(2)}×`;
        speedEl.dataset.slug = outputSlug(state.output_dir);
      }
    }
  } else {
    bibleSection.hidden = true;
  }
  const script = state.script || {};
  document.querySelector("#script-title").textContent = script.title || "Script";
  document.querySelector("#script-hook").textContent = script.hook ? `Hook: ${script.hook}` : "";
  document.querySelector("#script-lines").innerHTML = (script.lines || [])
    .map((line) => `<li><strong>${escapeHtml(line.speaker_id || line.role)}</strong> ${escapeHtml(line.text || "Silent beat")}}</li>`)
    .join("");
  const scenes = (state.scenes && state.scenes.scenes) || [];
  const stillsWrap = document.querySelector("#stills-wrap");
  const stillsGrid = document.querySelector("#stills-grid");
  const slug = outputSlug(state.output_dir);
  const version = encodeURIComponent(String(state.scene_revision_count || 0));
  const withStills = slug ? scenes.filter((scene) => scene.still_path) : [];
  if (withStills.length) {
    stillsWrap.hidden = false;
    const stillsKey = `${slug}|${version}|${withStills.map((scene) => scene.still_path).join(",")}`;
    if (stillsGrid.dataset.key !== stillsKey) {
      stillsGrid.dataset.key = stillsKey;
      stillsGrid.innerHTML = withStills
        .map((scene) => {
          const url = `/api/output/${encodeURIComponent(slug)}/stills/${encodeURIComponent(scene.still_path)}?v=${version}`;
          const label = `Scene ${scene.number}`;
          return `<figure class="still-card"><a href="${url}" target="_blank" rel="noopener"><img src="${url}" alt="${escapeHtml(label)}" loading="lazy" /></a><figcaption><span>${escapeHtml(label)}</span><button type="button" class="secondary mini-btn" data-reroll-still="${scene.number}">Reroll</button></figcaption></figure>`;
        })
        .join("");
    }
  } else {
    stillsWrap.hidden = true;
    stillsGrid.dataset.key = "";
    stillsGrid.innerHTML = "";
  }
  document.querySelector("#scene-rows").innerHTML = scenes
    .map((scene) => `<tr><td>${scene.number}</td><td>${scene.duration_seconds}</td><td>${escapeHtml([scene.speaker_id, scene.voiceover].filter(Boolean).join(" · ") || "Silent beat")}</td><td>${escapeHtml(scene.on_screen_text)}</td></tr>`)
    .join("");
  document.querySelector("#video-prompts").innerHTML = scenes
    .filter((scene) => scene.video_prompt)
    .map((scene) => `<li><strong>Scene ${scene.number}.</strong> ${escapeHtml(scene.video_prompt)}</li>`)
    .join("");
  const critic = state.scene_critic || state.script_critic || {};
  document.querySelector("#critic-line").textContent = critic.approved ? "Approved for review." : "Needs another pass or a person.";
  document.querySelector("#critic-feedback").innerHTML = (critic.feedback || [])
    .map((item) => `<li>${escapeHtml(item)}</li>`)
    .join("");
  document.querySelector("#package-line").textContent = state.output_dir ? `Saved in ${state.output_dir}` : "Package not written yet.";
  const videoSection = document.querySelector("#video-section");
  const audioSection = document.querySelector("#audio-section");
  const keyframeActions = document.querySelector("#keyframe-actions");
  const finished = ["awaiting_review", "needs_human"].includes(state.status);
  if (slug && finished && scenes.length) {
    videoSection.hidden = false;
    audioSection.hidden = false;
    keyframeActions.hidden = false;
    if (activeVideoSlug !== slug) {
      activeVideoSlug = slug;
      refreshVideoStatus(slug);
      refreshAudioInfo(slug);
    }
  } else {
    videoSection.hidden = true;
    audioSection.hidden = true;
    keyframeActions.hidden = true;
    stopVideoPolling();
    activeVideoSlug = "";
  }
}

function startLog() {
  runStartedAt = Date.now() / 1000;
  runTiming.textContent = `Started ${formatClock(runStartedAt)}. Live logs print in the terminal.`;
}

function recordLogUpdate(record) {
  if (record.status && record.status !== "running") {
    runTiming.textContent = statusText(record);
  }
}

function formatClock(epochSeconds) {
  return new Date(epochSeconds * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit", second: "2-digit" });
}

function formatElapsed(seconds) {
  const total = Math.max(0, Math.round(Number(seconds) || 0));
  const minutes = Math.floor(total / 60);
  const rest = total % 60;
  return `${minutes}:${String(rest).padStart(2, "0")}`;
}

function outputSlug(outputDir) {
  const parts = String(outputDir || "").split("/").filter(Boolean);
  const idx = parts.indexOf("output");
  if (idx >= 0 && parts[idx + 1]) return parts[idx + 1];
  return parts.length === 1 ? parts[0] : "";
}

function escapeHtml(value) {
  return String(value || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

renderList();
loadDraft();
showView("list");
