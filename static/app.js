(() => {
  "use strict";

  const state = {
    project: null,
    audioUrl: null,
    exportUrl: null,
    looseRootAudio: [],
    references: [],
    looseRootImages: [],
    folders: {},
    projects: [],
    activeProject: "",
    apiKeyConfigured: false,
    step: 0,
    step0Mode: "upload", // "upload" | "generate"
    showReplaceTrack: false,
    kfFilter: "all",
    animFilter: "approved",
    lsFilter: "all",
    mediaView: {}, // shotId -> "keyframe" | "clip"
    editingShotId: null,
    editingShotRefs: new Set(),
    selectedTimelineClipId: null,
    busyShots: new Set(),
    analyzingAudio: false,
    pollingAnimIds: new Set(),
    pollingLipsyncIds: new Set(),
    audioPollTimer: null,
    batchPollTimer: null,
    lastBatchDone: -1,
    pendingGridRefresh: false,
    animPollTimer: null,
    lipsyncPollTimer: null,
    renderPollTimer: null,
    tlPlaying: false,
    tlCurrentSec: 0,
    tlRafId: null,
    tlLastTickMs: 0,
    tlActiveClipUrl: "",
    lsAudioPreviewEl: null,
    lsPreviewTimer: null,
    lsPreviewShotId: null,
  };

  const $ = (id) => document.getElementById(id);

  function toast(message, kind = "ok") {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = message;
    $("toastContainer").appendChild(el);
    setTimeout(() => el.remove(), 4200);
  }

  function openModal(id) {
    $(id).classList.remove("hidden");
  }

  function closeModal(id) {
    $(id).classList.add("hidden");
  }

  async function api(path, options = {}) {
    const sep = path.includes("?") ? "&" : "?";
    const url = state.activeProject
      ? `${path}${sep}project=${encodeURIComponent(state.activeProject)}`
      : path;
    const res = await fetch(url, options);
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errBody = await res.json();
        detail = errBody.detail || JSON.stringify(errBody);
      } catch (_) {
        detail = await res.text();
      }
      throw new Error(detail);
    }
    const ct = res.headers.get("content-type") || "";
    return ct.includes("application/json") ? res.json() : res.text();
  }

  function setStep(stepNum, persist = true) {
    stopLipsyncSongPreview();
    const clamped = Math.max(0, Math.min(6, Number(stepNum) || 0));
    state.step = clamped;
    if (persist && state.activeProject) {
      try {
        localStorage.setItem(`mv_step_${state.activeProject}`, String(clamped));
      } catch (_) {}
    }
    renderStepper();
    for (let i = 0; i <= 6; i++) {
      $(`viewStep${i}`).classList.toggle("hidden", i !== clamped);
    }
    if (clamped === 6 && state.project) {
      syncTimelineQuiet();
    }
    renderActiveStep();
  }

  function inferInitialStep() {
    if (!state.project) return 0;
    try {
      const saved = localStorage.getItem(`mv_step_${state.activeProject}`);
      if (saved !== null) return Number(saved);
    } catch (_) {}
    const shots = state.project.shots || [];
    if (shots.some((s) => s.clip_filename)) return 4;
    if (shots.some((s) => s.keyframe_filename)) return 3;
    if (shots.some((s) => (s.keyframe_prompt || "").trim())) return 2;
    if (shots.length > 0) return 1;
    return 0;
  }

  function applyProjectPayload(data, autoPickStep = false) {
    const prevProject = state.activeProject;
    state.project = data.state;
    state.audioUrl = data.audio_url || null;
    state.exportUrl = data.export_url || null;
    state.looseRootAudio = data.loose_root_audio || [];
    state.references = data.references || [];
    state.looseRootImages = data.loose_root_images || [];
    state.folders = data.folders || {};
    state.projects = data.projects || [];
    state.activeProject = data.active_project || data.state.project_name;
    state.apiKeyConfigured = !!data.api_key_configured;

    // Track active background jobs
    if (state.project.audio_gen_status === "running") {
      ensureAudioPoller();
    }
    if (state.project.timeline?.render_status === "running") {
      ensureRenderPoller();
    }
    state.pollingAnimIds.clear();
    state.pollingLipsyncIds.clear();
    for (const s of state.project.shots || []) {
      if (s.animation_status === "running") state.pollingAnimIds.add(s.id);
      if (s.lipsync_status === "running") state.pollingLipsyncIds.add(s.id);
    }
    if (state.pollingAnimIds.size > 0) ensureAnimationPoller();
    if (state.pollingLipsyncIds.size > 0) ensureLipsyncPoller();

    if (autoPickStep || prevProject !== state.activeProject) {
      state.showReplaceTrack = false;
      state.step = inferInitialStep();
    }
    renderAll();
  }

  async function loadProject(projectName = null, autoPickStep = false) {
    try {
      const path = projectName
        ? `/api/projects/${encodeURIComponent(projectName)}/select`
        : "/api/project";
      const opts = projectName ? { method: "POST" } : {};
      const res = await fetch(path, opts);
      if (!res.ok) throw new Error(`Failed to load project (${res.status})`);
      const data = await res.json();
      applyProjectPayload(data, autoPickStep);
    } catch (err) {
      toast(err.message, "err");
    }
  }

  function isAnyCardVideoPlaying() {
    if (state.tlPlaying) return true;
    for (const v of document.querySelectorAll(".step-view:not(.hidden) video")) {
      if (!v.paused && !v.ended && v.readyState > 2) return true;
    }
    return false;
  }

  function renderAll(forceGrid = false) {
    renderHeader();
    renderStepper();
    for (let i = 0; i <= 6; i++) {
      $(`viewStep${i}`).classList.toggle("hidden", i !== state.step);
    }
    if (!forceGrid && isAnyCardVideoPlaying()) {
      state.pendingGridRefresh = true;
      return;
    }
    state.pendingGridRefresh = false;
    renderActiveStep();
  }

  function renderHeader() {
    const sel = $("projectSelect");
    sel.innerHTML = "";
    for (const name of state.projects) {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name;
      if (name === state.activeProject) opt.selected = true;
      sel.appendChild(opt);
    }

    $("refCountBadge").textContent = String(state.references.length);

    const dot = $("apiDot");
    dot.className = `api-dot ${state.apiKeyConfigured ? "ok" : "err"}`;
    dot.title = state.apiKeyConfigured
      ? "GEMINI_API_KEY configured (.env)"
      : "GEMINI_API_KEY missing in .env";

    const miniWrap = $("miniAudioWrap");
    if (state.audioUrl && state.project?.audio_filename) {
      miniWrap.classList.remove("hidden");
      $("miniAudioName").textContent = state.project.audio_filename;
      const src = `${state.audioUrl}?v=${encodeURIComponent(state.project.audio_updated_at || "1")}`;
      if ($("miniAudioEl").dataset.src !== src) {
        $("miniAudioEl").src = src;
        $("miniAudioEl").dataset.src = src;
      }
    } else {
      miniWrap.classList.add("hidden");
    }
  }

  function renderStepper() {
    const shots = state.project?.shots || [];
    const hasAudio = !!state.project?.audio_filename;
    const promptsReady = shots.filter((s) => (s.keyframe_prompt || "").trim()).length;
    const approvedCount = shots.filter((s) => s.keyframe_approved).length;
    const clipsCount = shots.filter((s) => !!s.clip_filename).length;
    const syncedCount = shots.filter((s) => !!s.lipsync_applied).length;
    const hasExport = !!state.exportUrl;

    $("stepSub0").textContent = hasAudio ? "✓ Track ready" : "Optional / MP3";
    $("stepSub1").textContent = `${shots.length} shot${shots.length === 1 ? "" : "s"}`;
    $("stepSub2").textContent = `${promptsReady}/${shots.length} ready`;
    $("stepSub3").textContent = `${approvedCount}/${shots.length} approved`;
    $("stepSub4").textContent = `${clipsCount} clip${clipsCount === 1 ? "" : "s"}`;
    $("stepSub5").textContent = `${syncedCount}/${clipsCount} synced`;
    $("stepSub6").textContent = hasExport ? "✓ MP4 ready" : "OTIO & MP4";

    const doneFlags = [
      hasAudio,
      shots.length > 0,
      shots.length > 0 && promptsReady === shots.length,
      shots.length > 0 && approvedCount > 0,
      clipsCount > 0,
      syncedCount > 0,
      hasExport,
    ];

    for (const btn of $("stepperNav").querySelectorAll(".step-pill")) {
      const idx = Number(btn.dataset.step);
      btn.classList.toggle("active", idx === state.step);
      btn.classList.toggle("done", doneFlags[idx]);
    }
  }

  function renderActiveStep() {
    if (!state.project) return;
    if (state.step === 0) renderStep0();
    else if (state.step === 1) renderStep1();
    else if (state.step === 2) renderStep2();
    else if (state.step === 3) renderStep3();
    else if (state.step === 4) renderStep4();
    else if (state.step === 5) renderStep5Lipsync();
    else if (state.step === 6) renderStep6Assemble();
  }

  // ==================== STEP 0: TRACK ====================
  function renderStep0() {
    const p = state.project;
    const hasAudio = !!(p.audio_filename && state.audioUrl);

    if (hasAudio) {
      $("activeTrackCard").classList.remove("hidden");
      $("activeTrackName").textContent = p.audio_filename;
      $("activeTrackBypassPill").textContent = p.audio_prompt
        ? "Generated with Lyria 3.5"
        : "Song generation bypassed";
      $("btnToggleReplaceTrack").textContent = state.showReplaceTrack
        ? "Hide Replace Options"
        : "↻ Replace / Generate New";
      const src = `${state.audioUrl}?v=${encodeURIComponent(p.audio_updated_at || "1")}`;
      if ($("step0AudioPlayer").dataset.src !== src) {
        $("step0AudioPlayer").src = src;
        $("step0AudioPlayer").dataset.src = src;
      }
    } else {
      $("activeTrackCard").classList.add("hidden");
    }

    // Hide the upload/generate panel automatically once an MP3 is loaded (unless user clicks Replace)
    const showSourcePanel = !hasAudio || state.showReplaceTrack || p.audio_gen_status === "running";
    $("trackSourcePanel").classList.toggle("hidden", !showSourcePanel);

    // If generating is actively running, ensure Generate tab is visible
    if (p.audio_gen_status === "running") {
      state.step0Mode = "generate";
    }

    for (const tab of $("step0ModeSwitch").querySelectorAll(".mode-tab")) {
      tab.classList.toggle("active", tab.dataset.step0Mode === state.step0Mode);
    }
    $("step0UploadPane").classList.toggle("hidden", state.step0Mode !== "upload");
    $("step0GeneratePane").classList.toggle("hidden", state.step0Mode !== "generate");

    // Loose audio files detected in project folder (e.g. BiffyChorus/The_Biffy_Chorus.mp3)
    const banner = $("looseAudioBanner");
    const btns = $("looseAudioBtns");
    btns.innerHTML = "";
    const looseNotLoaded = state.looseRootAudio.filter((f) => f !== p.audio_filename);
    if (looseNotLoaded.length > 0) {
      banner.classList.remove("hidden");
      $("looseAudioTitle").textContent = `Found ${looseNotLoaded.length} audio file(s) in ${state.activeProject}/`;
      for (const fname of looseNotLoaded) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "btn btn-primary btn-sm";
        b.textContent = `Use ${fname} & Skip Generation`;
        b.addEventListener("click", async () => {
          try {
            const data = await api("/api/audio/import-loose", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ filename: fname }),
            });
            state.showReplaceTrack = false;
            applyProjectPayload(data);
            toast(`Loaded ${fname} — song generation bypassed!`);
          } catch (err) {
            toast(err.message, "err");
          }
        });
        btns.appendChild(b);
      }
    } else {
      banner.classList.add("hidden");
    }

    if (!$("musicPromptInput").value && p.audio_prompt) {
      $("musicPromptInput").value = p.audio_prompt;
    }

    const genBtn = $("btnGenerateMusic");
    const statusEl = $("musicGenStatus");
    if (p.audio_gen_status === "running") {
      genBtn.disabled = true;
      genBtn.innerHTML = `<span class="spinner"></span> Generating MP3...`;
      statusEl.className = "status-line running";
      statusEl.textContent = "Lyria 3.5 is composing your song... this usually takes 20–60 seconds.";
      statusEl.classList.remove("hidden");
    } else if (p.audio_gen_status === "failed" && p.audio_gen_error) {
      genBtn.disabled = false;
      genBtn.textContent = "✨ Generate Track";
      statusEl.className = "status-line failed";
      statusEl.textContent = `Music generation failed: ${p.audio_gen_error}`;
      statusEl.classList.remove("hidden");
    } else {
      genBtn.disabled = false;
      genBtn.textContent = "✨ Generate Track";
      statusEl.classList.add("hidden");
    }
  }

  // ==================== STEP 1: STORY & SHOTS ====================
  function renderStep1() {
    const p = state.project;
    if (!$("visualConceptInput").value && p.visual_concept) {
      $("visualConceptInput").value = p.visual_concept;
    }

    const analyzeBtn = $("btnAnalyzeAudio");
    const hint = $("autoPlanHint");
    if (!p.audio_filename) {
      analyzeBtn.disabled = true;
      hint.innerHTML = `Upload or generate a track in <strong>Step 0</strong> to unlock automatic audio-to-storyboard planning — or paste your own shot list now.`;
    } else if (state.analyzingAudio) {
      analyzeBtn.disabled = true;
      analyzeBtn.innerHTML = `<span class="spinner"></span> Listening to song...`;
      hint.textContent = `Gemini is analyzing ${p.audio_filename} to draft your Style Bible and timestamped shots...`;
    } else {
      analyzeBtn.disabled = false;
      analyzeBtn.textContent = "✨ Auto-Build Shots from Song";
      hint.textContent = `Ready to analyze ${p.audio_filename} — generates Style Bible, Character Bible, and beat-synced shots.`;
    }

    const biblePrev = (p.style_bible || "").trim();
    $("biblePreviewText").textContent = biblePrev
      ? biblePrev.slice(0, 90) + (biblePrev.length > 90 ? "…" : "")
      : "Not set — click to configure";

    const activeCount = (p.active_references || []).length;
    const looseHint = state.looseRootImages.length > 0 ? ` • ${state.looseRootImages.length} loose image(s) found!` : "";
    $("refsPreviewText").textContent = `${activeCount} active of ${state.references.length} image(s)${looseHint}`;

    const list = $("step1ShotsList");
    list.innerHTML = "";
    const shots = p.shots || [];
    $("step1Empty").classList.toggle("hidden", shots.length > 0);

    for (const shot of shots) {
      const row = document.createElement("div");
      row.className = "shot-row";
      const numStr = String(shot.shot_num).padStart(2, "0");

      row.innerHTML = `
        <span class="shot-num-badge">#${numStr}</span>
        <span class="pill" style="text-align:center;font-family:ui-monospace,monospace">${escapeHtml(shot.timestamp || "0:00-0:06")}</span>
        <span class="pill" style="text-align:center">${escapeHtml(shot.section || "Scene")}</span>
        <div class="shot-dir-preview">${escapeHtml(shot.scene_direction || "(No scene direction yet — click Edit)")}</div>
      `;

      const actions = document.createElement("div");
      actions.className = "btn-group";
      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "btn btn-ghost btn-xs";
      editBtn.textContent = "Edit";
      editBtn.addEventListener("click", () => openShotModal(shot.id));
      actions.appendChild(editBtn);

      row.appendChild(actions);
      list.appendChild(row);
    }
  }

  // ==================== STEP 2: PROMPTS ====================
  function renderStep2() {
    const shots = state.project?.shots || [];
    const list = $("step2PromptList");
    list.innerHTML = "";
    $("step2Empty").classList.toggle("hidden", shots.length > 0);

    for (const shot of shots) {
      const card = document.createElement("div");
      card.className = "prompt-card";
      const numStr = String(shot.shot_num).padStart(2, "0");
      const isBusy = state.busyShots.has(shot.id);
      const hasPrompt = !!(shot.keyframe_prompt || "").trim();

      const top = document.createElement("div");
      top.className = "prompt-card-top";

      const meta = document.createElement("div");
      meta.className = "prompt-card-meta";
      meta.innerHTML = `
        <span class="shot-num-badge">Shot #${numStr}</span>
        <span class="pill" style="font-family:ui-monospace,monospace">${escapeHtml(shot.timestamp)}</span>
        <span class="pill">${escapeHtml(shot.section || "Scene")}</span>
        <span class="pill pill-cyan">${escapeHtml(shot.recommended_veo_mode)}</span>
        ${(shot.selected_references || []).length > 0 ? `<span class="pill">${shot.selected_references.length} ref(s)</span>` : ""}
      `;

      const btns = document.createElement("div");
      btns.className = "btn-group";

      const genBtn = document.createElement("button");
      genBtn.type = "button";
      genBtn.className = "btn btn-primary btn-xs";
      genBtn.disabled = isBusy;
      genBtn.innerHTML = isBusy
        ? `<span class="spinner"></span> Generating...`
        : hasPrompt
          ? "↻ Regenerate Prompt"
          : "✨ Generate Prompt";
      genBtn.addEventListener("click", () => runSinglePrompt(shot.id));

      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "btn btn-ghost btn-xs";
      editBtn.textContent = "Edit Details";
      editBtn.addEventListener("click", () => openShotModal(shot.id));

      btns.append(genBtn, editBtn);
      top.append(meta, btns);

      const dirLine = document.createElement("div");
      dirLine.className = "muted small";
      dirLine.textContent = shot.scene_direction || "(No scene direction)";

      const prevGrid = document.createElement("div");
      prevGrid.className = "prompt-preview-grid";

      const kfSnip = document.createElement("div");
      kfSnip.className = "prompt-snippet";
      kfSnip.title = "Click to edit full prompt";
      kfSnip.innerHTML = `
        <div class="prompt-snippet-label">Keyframe Prompt (16:9 Still)</div>
        <div class="prompt-snippet-text">${escapeHtml(shot.keyframe_prompt || "Not generated yet — click Generate Prompt.")}</div>
      `;
      kfSnip.addEventListener("click", () => openShotModal(shot.id));

      const moSnip = document.createElement("div");
      moSnip.className = "prompt-snippet";
      moSnip.title = "Click to edit motion prompt";
      moSnip.innerHTML = `
        <div class="prompt-snippet-label">Motion Prompt</div>
        <div class="prompt-snippet-text">${escapeHtml(shot.veo_motion_prompt || "Not generated yet.")}</div>
      `;
      moSnip.addEventListener("click", () => openShotModal(shot.id));

      prevGrid.append(kfSnip, moSnip);
      card.append(top, dirLine, prevGrid);
      list.appendChild(card);
    }
  }

  // ==================== STEP 3: KEYFRAMES ====================
  function renderStep3() {
    const allShots = state.project?.shots || [];
    const shots = allShots.filter((s) => {
      if (state.kfFilter === "approved") return s.keyframe_approved;
      if (state.kfFilter === "unapproved") return !s.keyframe_approved;
      return true;
    });

    const grid = $("step3KeyframeGrid");
    grid.innerHTML = "";
    $("step3Empty").classList.toggle("hidden", allShots.length > 0);
    if (allShots.length > 0 && shots.length === 0) {
      grid.innerHTML = `<div class="empty-state" style="grid-column:1/-1"><p>No shots match this filter.</p></div>`;
      return;
    }

    for (const shot of shots) {
      const card = document.createElement("article");
      card.className = `visual-card ${shot.keyframe_approved ? "approved-card" : ""}`;
      const numStr = String(shot.shot_num).padStart(2, "0");
      const isBusy = state.busyShots.has(shot.id);
      const hasPrompt = !!(shot.keyframe_prompt || "").trim();

      const frame = document.createElement("div");
      frame.className = "frame-box";

      if (shot.keyframe_filename) {
        const imgUrl = `/media/${encodeURIComponent(state.activeProject)}/02_Keyframes/${encodeURIComponent(shot.keyframe_filename)}?v=${encodeURIComponent(shot.keyframe_updated_at || "1")}`;
        const img = document.createElement("img");
        img.src = imgUrl;
        img.alt = `Shot ${numStr}`;
        img.addEventListener("click", () => openLightbox(imgUrl, `Shot #${numStr} — ${shot.keyframe_filename}`));
        frame.appendChild(img);

        const badge = document.createElement("span");
        badge.className = `frame-badge ${shot.keyframe_approved ? "approved" : ""}`;
        badge.textContent = shot.keyframe_approved ? `✓ Approved` : `Draft`;
        frame.appendChild(badge);
      } else {
        const ph = document.createElement("div");
        ph.className = "frame-placeholder";
        ph.innerHTML = hasPrompt
          ? `<strong>Ready to Render</strong><br/>Click <em>Generate</em> below.`
          : `<strong>Needs Prompt</strong><br/>Generate prompts in Step 2 or click <em>Edit</em>.`;
        frame.appendChild(ph);
      }

      const rightBadge = document.createElement("span");
      rightBadge.className = "frame-badge-right";
      rightBadge.textContent = `#${numStr} · ${shot.timestamp}`;
      frame.appendChild(rightBadge);

      const body = document.createElement("div");
      body.className = "visual-card-body";

      const meta = document.createElement("div");
      meta.className = "visual-card-meta";
      meta.innerHTML = `
        <span class="visual-card-title">${escapeHtml(shot.section || "Scene")} — <span class="muted">${escapeHtml(shot.scene_direction || "")}</span></span>
      `;

      const actions = document.createElement("div");
      actions.className = "visual-card-actions";

      const genBtn = document.createElement("button");
      genBtn.type = "button";
      genBtn.className = "btn btn-accent btn-sm";
      genBtn.disabled = isBusy || !hasPrompt;
      genBtn.innerHTML = isBusy
        ? `<span class="spinner"></span> Rendering...`
        : shot.keyframe_filename
          ? "↻ Regenerate"
          : "🖼️ Generate";
      genBtn.addEventListener("click", () => runSingleKeyframe(shot.id));

      const appBtn = document.createElement("button");
      appBtn.type = "button";
      appBtn.className = `btn btn-success btn-sm ${shot.keyframe_approved ? "approved" : ""}`;
      appBtn.disabled = !shot.keyframe_filename || isBusy;
      appBtn.textContent = shot.keyframe_approved ? "✓ Approved" : "Approve";
      appBtn.addEventListener("click", () => toggleApprove(shot.id, !shot.keyframe_approved));

      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "btn btn-ghost btn-sm";
      editBtn.textContent = "Edit Prompt";
      editBtn.addEventListener("click", () => openShotModal(shot.id));

      actions.append(genBtn, appBtn, editBtn);
      body.append(meta, actions);
      card.append(frame, body);
      grid.appendChild(card);
    }
  }

  // ==================== STEP 4: ANIMATE ====================
  function renderStep4() {
    const allShots = state.project?.shots || [];
    const shots = allShots.filter((s) => {
      if (state.animFilter === "approved") return s.keyframe_approved;
      if (state.animFilter === "animated") return !!s.clip_filename;
      return true;
    });

    const grid = $("step4AnimateGrid");
    grid.innerHTML = "";
    const approvedCount = allShots.filter((s) => s.keyframe_approved).length;
    $("step4Empty").classList.toggle("hidden", approvedCount > 0 || state.animFilter === "all");

    if (shots.length === 0 && (approvedCount > 0 || state.animFilter === "all")) {
      grid.innerHTML = `<div class="empty-state" style="grid-column:1/-1"><p>No shots match this filter.</p></div>`;
      return;
    }

    for (const shot of shots) {
      const card = document.createElement("article");
      card.className = `visual-card ${shot.clip_filename ? "approved-card" : ""}`;
      const numStr = String(shot.shot_num).padStart(2, "0");
      const isAnimating = shot.animation_status === "running";
      const viewMode = state.mediaView[shot.id] || (shot.clip_filename ? "clip" : "keyframe");

      const frame = document.createElement("div");
      frame.className = "frame-box";
      const bust = encodeURIComponent(shot.clip_updated_at || shot.keyframe_updated_at || "1");

      if (viewMode === "clip" && shot.clip_filename) {
        const video = document.createElement("video");
        video.controls = true;
        video.playsInline = true;
        video.src = `/media/${encodeURIComponent(state.activeProject)}/03_Clips/${encodeURIComponent(shot.clip_filename)}?v=${bust}`;
        frame.appendChild(video);

        const badge = document.createElement("span");
        badge.className = "frame-badge approved";
        badge.textContent = `MP4 · ${shot.clip_filename}`;
        frame.appendChild(badge);
      } else if (shot.keyframe_filename) {
        const imgUrl = `/media/${encodeURIComponent(state.activeProject)}/02_Keyframes/${encodeURIComponent(shot.keyframe_filename)}?v=${bust}`;
        const img = document.createElement("img");
        img.src = imgUrl;
        img.alt = `Shot ${numStr}`;
        img.addEventListener("click", () => openLightbox(imgUrl, `Shot #${numStr} — ${shot.keyframe_filename}`));
        frame.appendChild(img);

        const badge = document.createElement("span");
        badge.className = `frame-badge ${shot.keyframe_approved ? "approved" : ""}`;
        badge.textContent = shot.keyframe_approved ? "✓ Ready to Animate" : "Unapproved Still";
        frame.appendChild(badge);
      } else {
        const ph = document.createElement("div");
        ph.className = "frame-placeholder";
        ph.textContent = "Generate & approve a keyframe in Step 3 first.";
        frame.appendChild(ph);
      }

      const rightBadge = document.createElement("span");
      rightBadge.className = "frame-badge-right";
      rightBadge.textContent = `#${numStr} · ${shot.timestamp}`;
      frame.appendChild(rightBadge);

      const body = document.createElement("div");
      body.className = "visual-card-body";

      const meta = document.createElement("div");
      meta.className = "visual-card-meta";
      meta.innerHTML = `
        <span class="visual-card-title">${escapeHtml(shot.section || "Scene")}</span>
        <span class="pill pill-cyan">${escapeHtml(shot.recommended_veo_mode)}</span>
      `;

      const actions = document.createElement("div");
      actions.className = "visual-card-actions";

      const animBtn = document.createElement("button");
      animBtn.type = "button";
      animBtn.className = "btn btn-cyan btn-sm";
      animBtn.disabled = !shot.keyframe_approved || isAnimating;
      animBtn.innerHTML = isAnimating
        ? `<span class="spinner"></span> Animating...`
        : shot.clip_filename
          ? "↻ Re-Animate"
          : "🎬 Animate Shot";
      animBtn.addEventListener("click", () => runAnimateShot(shot.id));

      actions.appendChild(animBtn);

      if (shot.clip_filename) {
        const isSyncing = shot.lipsync_status === "running";
        const lsBtn = document.createElement("button");
        lsBtn.type = "button";
        lsBtn.className = `btn btn-sm ${shot.lipsync_applied ? "btn-success approved" : "btn-secondary"}`;
        lsBtn.disabled = isSyncing || isAnimating || !state.project?.audio_filename;
        lsBtn.title = state.project?.audio_filename
          ? "Local Apple Silicon MLX Lip-Sync (Demucs vocals + MuseTalk 1.5)"
          : "Load an MP3 in Step 0 first";
        lsBtn.innerHTML = isSyncing
          ? `<span class="spinner"></span> Lip-Syncing...`
          : shot.lipsync_applied
            ? "🎤 ✓ Lip-Synced"
            : "🎤 Lip-Sync to MP3";
        lsBtn.addEventListener("click", () => runLipsyncShot(shot.id));
        actions.appendChild(lsBtn);
      }

      if (shot.clip_filename && shot.keyframe_filename) {
        const toggleBtn = document.createElement("button");
        toggleBtn.type = "button";
        toggleBtn.className = "btn btn-ghost btn-sm";
        toggleBtn.textContent = viewMode === "clip" ? "Show Still" : "▶ Show Clip";
        toggleBtn.addEventListener("click", () => {
          state.mediaView[shot.id] = viewMode === "clip" ? "keyframe" : "clip";
          renderStep4();
        });
        actions.appendChild(toggleBtn);
      }

      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "btn btn-ghost btn-sm";
      editBtn.textContent = "Edit Motion";
      editBtn.addEventListener("click", () => openShotModal(shot.id));
      actions.appendChild(editBtn);

      const regenKfBtn = document.createElement("button");
      regenKfBtn.type = "button";
      regenKfBtn.className = "btn btn-ghost btn-sm";
      regenKfBtn.disabled = state.busyShots.has(shot.id) || isAnimating || !(shot.keyframe_prompt || "").trim();
      regenKfBtn.title = "Regenerate a fresh 16:9 keyframe still (auto-approved so you can re-animate right here)";
      regenKfBtn.innerHTML = state.busyShots.has(shot.id)
        ? `<span class="spinner"></span> Still...`
        : "🖼️ Regen Keyframe";
      regenKfBtn.addEventListener("click", () => runSingleKeyframe(shot.id, true));
      actions.appendChild(regenKfBtn);

      body.append(meta, actions);

      if (shot.animation_status === "running") {
        const st = document.createElement("div");
        st.className = "status-line running";
        st.textContent = "Rendering 16:9 MP4 via Gemini Omni 1.2 Flash...";
        body.appendChild(st);
      } else if (shot.animation_status === "failed" && shot.animation_error) {
        const st = document.createElement("div");
        st.className = "status-line failed";
        st.textContent = `Error: ${shot.animation_error}`;
        body.appendChild(st);
      }
      if (shot.lipsync_status === "running") {
        const st = document.createElement("div");
        st.className = "status-line running";
        st.textContent = "Running local Apple MLX Lip-Sync (Demucs vocals + MuseTalk 1.5)...";
        body.appendChild(st);
      } else if (shot.lipsync_status === "failed" && shot.lipsync_error) {
        const st = document.createElement("div");
        st.className = "status-line failed";
        st.textContent = `Lip-Sync error: ${shot.lipsync_error}`;
        body.appendChild(st);
      }

      card.append(frame, body);
      grid.appendChild(card);
    }
  }

  // ==================== STEP 5: LIP-SYNC (LOCAL APPLE MLX) ====================
  function renderStep5Lipsync() {
    const allClips = (state.project?.shots || []).filter((s) => !!s.clip_filename);
    const shots = allClips.filter((s) => {
      if (state.lsFilter === "synced") return !!s.lipsync_applied;
      if (state.lsFilter === "unsynced") return !s.lipsync_applied;
      return true;
    });

    const grid = $("step5LipsyncGrid");
    grid.innerHTML = "";
    $("step5Empty").classList.toggle("hidden", allClips.length > 0);
    if (allClips.length > 0 && shots.length === 0) {
      grid.innerHTML = `<div class="empty-state" style="grid-column:1/-1"><p>No clips match this filter.</p></div>`;
      return;
    }

    for (const shot of shots) {
      const card = document.createElement("article");
      card.className = `visual-card ${shot.lipsync_applied ? "approved-card" : ""}`;
      const numStr = String(shot.shot_num).padStart(2, "0");
      const isSyncing = shot.lipsync_status === "running";
      const bust = encodeURIComponent(shot.clip_updated_at || "1");

      const frame = document.createElement("div");
      frame.className = "frame-box";

      const video = document.createElement("video");
      video.controls = true;
      video.playsInline = true;
      video.src = `/media/${encodeURIComponent(state.activeProject)}/03_Clips/${encodeURIComponent(shot.clip_filename)}?v=${bust}`;
      frame.appendChild(video);

      const badge = document.createElement("span");
      badge.className = `frame-badge ${shot.lipsync_applied ? "approved" : ""}`;
      badge.textContent = shot.hd_polished
        ? "🎤 ✓ Synced · ✨ HD Polished"
        : shot.lipsync_applied
          ? "🎤 ✓ Lip-Synced"
          : "Raw Animated Clip";
      frame.appendChild(badge);

      const rightBadge = document.createElement("span");
      rightBadge.className = "frame-badge-right";
      rightBadge.textContent = `#${numStr} · ${shot.timestamp}`;
      frame.appendChild(rightBadge);

      const body = document.createElement("div");
      body.className = "visual-card-body";

      const meta = document.createElement("div");
      meta.className = "visual-card-meta";
      meta.innerHTML = `
        <span class="visual-card-title">${escapeHtml(shot.section || "Scene")} — <span class="muted">${escapeHtml(shot.scene_direction || "")}</span></span>
      `;

      const actions = document.createElement("div");
      actions.className = "visual-card-actions";

      const lsBtn = document.createElement("button");
      lsBtn.type = "button";
      lsBtn.className = `btn btn-sm ${shot.lipsync_applied ? "btn-success approved" : "btn-primary"}`;
      lsBtn.disabled = isSyncing || !state.project?.audio_filename;
      lsBtn.innerHTML = isSyncing
        ? `<span class="spinner"></span> Lip-Syncing...`
        : shot.lipsync_applied
          ? "↻ Re-Sync to MP3"
          : "🎤 Lip-Sync to MP3";
      lsBtn.addEventListener("click", () => runLipsyncShot(shot.id));
      actions.appendChild(lsBtn);

      if (state.audioUrl) {
        const isPlayingSong = state.lsPreviewShotId === shot.id;
        const songBtn = document.createElement("button");
        songBtn.type = "button";
        songBtn.className = `btn btn-sm ${isPlayingSong ? "btn-accent" : "btn-secondary"}`;
        songBtn.title = `Play this clip synced to ${shot.timestamp} of your master MP3`;
        songBtn.textContent = isPlayingSong ? "■ Stop Song" : "🎵 Preview w/ Song";
        songBtn.addEventListener("click", () => toggleLipsyncSongPreview(shot, video));
        actions.appendChild(songBtn);
      }

      if (shot.lipsync_applied) {
        const shBtn = document.createElement("button");
        shBtn.type = "button";
        shBtn.className = `btn btn-sm ${shot.hd_polished ? "btn-success approved" : "btn-success"}`;
        shBtn.disabled = isSyncing;
        shBtn.title = "100% Free local GFPGAN v1.4 ONNX 512x512 mouth sharpening ($0 API cost)";
        shBtn.innerHTML = isSyncing
          ? `<span class="spinner"></span> Working...`
          : shot.hd_polished
            ? "✨ ✓ Sharpened (Local $0)"
            : "✨ Local Sharpen ($0)";
        shBtn.addEventListener("click", () => runSharpenLocalShot(shot.id));
        actions.appendChild(shBtn);

        const polBtn = document.createElement("button");
        polBtn.type = "button";
        polBtn.className = "btn btn-ghost btn-sm";
        polBtn.disabled = isSyncing;
        polBtn.title = "Optional paid Gemini Omni 1.2 Flash video-to-video HD detail pass";
        polBtn.textContent = "Omni Polish";
        polBtn.addEventListener("click", () => runPolishShot(shot.id));
        actions.appendChild(polBtn);
      }

      const regenKfBtn5 = document.createElement("button");
      regenKfBtn5.type = "button";
      regenKfBtn5.className = "btn btn-ghost btn-sm";
      regenKfBtn5.disabled = state.busyShots.has(shot.id) || isSyncing || !(shot.keyframe_prompt || "").trim();
      regenKfBtn5.title = "Regenerate this shot's 16:9 keyframe still";
      regenKfBtn5.innerHTML = state.busyShots.has(shot.id)
        ? `<span class="spinner"></span> Still...`
        : "🖼️ Regen Keyframe";
      regenKfBtn5.addEventListener("click", () => runSingleKeyframe(shot.id, true));
      actions.appendChild(regenKfBtn5);

      body.append(meta, actions);

      if (shot.lipsync_status === "running") {
        const st = document.createElement("div");
        st.className = "status-line running";
        st.textContent = "Running local Apple MLX Lip-Sync (Demucs vocals + MuseTalk 1.5)...";
        body.appendChild(st);
      } else if (shot.lipsync_status === "failed" && shot.lipsync_error) {
        const st = document.createElement("div");
        st.className = "status-line failed";
        st.textContent = `Lip-Sync error: ${shot.lipsync_error}`;
        body.appendChild(st);
      }

      card.append(frame, body);
      grid.appendChild(card);
    }
  }

  // ==================== STEP 6: ASSEMBLE (GARAGEBAND-STYLE LIVE EDITOR + OTIO) ====================
  const PX_PER_SEC = 20;

  async function syncTimelineQuiet() {
    try {
      const data = await api("/api/timeline/sync", { method: "POST" });
      applyProjectPayload(data);
    } catch (_) {}
  }

  function getTimelineClipsWithOffsets() {
    const clips = state.project?.timeline?.clips || [];
    let cursor = 0;
    return clips.map((c) => {
      const dur = Math.max(0.5, Number(c.duration_sec) || 6);
      const item = { ...c, tlStart: cursor, tlEnd: cursor + dur, dur };
      cursor += dur;
      return item;
    });
  }

  function formatTimecode(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const m = Math.floor(s / 60);
    const rem = (s % 60).toFixed(1).padStart(4, "0");
    return `${m}:${rem}`;
  }

  function updatePlayheadUI() {
    const items = getTimelineClipsWithOffsets();
    const totalSec = items.length ? items[items.length - 1].tlEnd : 0;
    $("tlTimecode").textContent = `${formatTimecode(state.tlCurrentSec)} / ${formatTimecode(totalSec)}`;
    const scrollLeft = $("tlVideoTrack")?.scrollLeft || 0;
    const leftPx = 112 + 8 + state.tlCurrentSec * PX_PER_SEC - scrollLeft;
    const ph = $("tlPlayhead");
    if (ph) {
      ph.style.left = `${Math.max(112, leftPx)}px`;
    }
  }

  function syncLiveMediaToTime(sec, forceSeek = false) {
    const items = getTimelineClipsWithOffsets();
    const totalSec = items.length ? items[items.length - 1].tlEnd : 0;
    const clamped = Math.max(0, Math.min(totalSec, sec));
    state.tlCurrentSec = clamped;

    const tl = state.project?.timeline || { music_volume: 1.0, sfx_volume: 0.15 };
    const vid = $("livePreviewVideo");
    const aud = $("livePreviewMusic");

    // Sync Master Music (A1)
    if (state.audioUrl) {
      const aSrc = `${state.audioUrl}?v=${encodeURIComponent(state.project?.audio_updated_at || "1")}`;
      if (aud.dataset.src !== aSrc) {
        aud.src = aSrc;
        aud.dataset.src = aSrc;
      }
      aud.volume = Math.max(0, Math.min(1, Number(tl.music_volume ?? 1.0)));
      if (forceSeek || Math.abs((aud.currentTime || 0) - clamped) > 0.35) {
        try { aud.currentTime = clamped; } catch (_) {}
      }
    }

    // Find active V1 clip (or held keyframe still placeholder) at current playhead
    const active = items.find((c) => clamped >= c.tlStart && clamped < c.tlEnd) || items[items.length - 1];
    if (active) {
      if (active.clip_filename && !active.is_still_placeholder) {
        const clipUrl = `/media/${encodeURIComponent(state.activeProject)}/03_Clips/${encodeURIComponent(active.clip_filename)}`;
        const localOffset = Math.max(0, (active.trim_start_sec || 0) + (clamped - active.tlStart));
        $("liveMonitorBadge").textContent = `Shot #${String(active.shot_num).padStart(2, "0")} · ${active.label || ""}`;

        const sfxVol = active.mute_sfx ? 0 : Math.max(0, Math.min(1, Number(tl.sfx_volume ?? 0.15)));
        vid.muted = sfxVol <= 0.001;
        vid.volume = sfxVol;
        vid.poster = "";

        if (state.tlActiveClipUrl !== clipUrl) {
          state.tlActiveClipUrl = clipUrl;
          vid.src = clipUrl;
          vid.onloadedmetadata = () => {
            try { vid.currentTime = localOffset; } catch (_) {}
            if (state.tlPlaying) vid.play().catch(() => {});
          };
        } else if (forceSeek || Math.abs((vid.currentTime || 0) - localOffset) > 0.4) {
          try { vid.currentTime = localOffset; } catch (_) {}
        }
      } else {
        // Keyframe still placeholder for un-animated shot — keeps song timestamps locked!
        $("liveMonitorBadge").textContent = `Shot #${String(active.shot_num).padStart(2, "0")} · Still Placeholder`;
        vid.pause();
        state.tlActiveClipUrl = "";
        vid.removeAttribute("src");
        vid.load();
        vid.poster = active.keyframe_filename
          ? `/media/${encodeURIComponent(state.activeProject)}/02_Keyframes/${encodeURIComponent(active.keyframe_filename)}`
          : "";
      }
    }
    updatePlayheadUI();
  }

  function stopTimelinePlayback() {
    state.tlPlaying = false;
    if (state.tlRafId) {
      cancelAnimationFrame(state.tlRafId);
      state.tlRafId = null;
    }
    $("livePreviewVideo")?.pause();
    $("livePreviewMusic")?.pause();
    const btn = $("btnTlPlayPause");
    if (btn) btn.textContent = "▶ Play Synced Preview";
  }

  function startTimelinePlayback() {
    const items = getTimelineClipsWithOffsets();
    const totalSec = items.length ? items[items.length - 1].tlEnd : 0;
    if (totalSec <= 0) return toast("No clips on timeline to preview.", "err");
    if (state.tlCurrentSec >= totalSec - 0.1) state.tlCurrentSec = 0;

    state.tlPlaying = true;
    state.tlLastTickMs = performance.now();
    $("btnTlPlayPause").textContent = "⏸ Pause";
    syncLiveMediaToTime(state.tlCurrentSec, true);

    const aud = $("livePreviewMusic");
    const vid = $("livePreviewVideo");
    if (state.audioUrl) aud.play().catch(() => {});
    vid.play().catch(() => {});

    const tick = (now) => {
      if (!state.tlPlaying) return;
      const dt = (now - state.tlLastTickMs) / 1000;
      state.tlLastTickMs = now;
      const nextSec = state.audioUrl && !aud.paused ? aud.currentTime : state.tlCurrentSec + dt;
      if (nextSec >= totalSec) {
        state.tlCurrentSec = totalSec;
        updatePlayheadUI();
        stopTimelinePlayback();
        return;
      }
      syncLiveMediaToTime(nextSec, false);
      state.tlRafId = requestAnimationFrame(tick);
    };
    state.tlRafId = requestAnimationFrame(tick);
  }

  function renderStep6Assemble() {
    const tl = state.project?.timeline || { music_volume: 1.0, sfx_volume: 0.15, clips: [] };
    const clips = tl.clips || [];

    // Download link if a final MP4 has been rendered
    const dlBtn = $("btnDownloadFinal");
    if (state.exportUrl && tl.export_filename) {
      dlBtn.classList.remove("hidden");
      dlBtn.href = `${state.exportUrl}?v=${encodeURIComponent(tl.export_updated_at || "1")}`;
    } else {
      dlBtn.classList.add("hidden");
    }

    // Render status banner
    const stLine = $("renderStatusLine");
    const renderBtn = $("btnRenderFinal");
    if (tl.render_status === "running") {
      renderBtn.disabled = true;
      renderBtn.innerHTML = `<span class="spinner"></span> Rendering MP4...`;
      stLine.className = "status-line running";
      stLine.textContent = "Stitching clips + mixing audio via ffmpeg...";
      stLine.classList.remove("hidden");
    } else if (tl.render_status === "failed" && tl.render_error) {
      renderBtn.disabled = false;
      renderBtn.textContent = "🎬 Render Final MP4";
      stLine.className = "status-line failed";
      stLine.textContent = `Render failed: ${tl.render_error}`;
      stLine.classList.remove("hidden");
    } else {
      renderBtn.disabled = clips.length === 0;
      renderBtn.textContent = "🎬 Render Final MP4";
      stLine.classList.add("hidden");
    }

    // Mixer sliders & transitions
    const mPct = Math.round((tl.music_volume ?? 1.0) * 100);
    const sPct = Math.round((tl.sfx_volume ?? 0.15) * 100);
    $("musicVolRange").value = String(mPct);
    $("musicVolVal").textContent = `${mPct}%`;
    $("sfxVolRange").value = String(sPct);
    $("sfxVolVal").textContent = `${sPct}%`;
    if ($("tlTransitionSelect")) {
      $("tlTransitionSelect").value = tl.transition_type || "none";
    }
    if ($("tlTransitionDurSelect")) {
      $("tlTransitionDurSelect").value = String(tl.transition_duration ?? 0.5);
    }

    const items = getTimelineClipsWithOffsets();
    const totalSec = items.length ? items[items.length - 1].tlEnd : 0;
    const mins = Math.floor(totalSec / 60);
    const secs = Math.round(totalSec % 60);
    $("tlTotalDuration").textContent = `Total: ${mins}:${String(secs).padStart(2, "0")}`;
    $("tlClipCount").textContent = `${clips.length} clip${clips.length === 1 ? "" : "s"}`;

    $("step6Empty").classList.toggle("hidden", clips.length > 0);
    $("timelineWrap").classList.toggle("hidden", clips.length === 0);
    $("liveMonitorCard").classList.toggle("hidden", clips.length === 0);

    // Time Ruler (every 6 seconds)
    const ruler = $("tlRulerTrack");
    ruler.innerHTML = "";
    const stepSec = 6;
    for (let t = 0; t < Math.max(stepSec, Math.ceil(totalSec)); t += stepSec) {
      const tick = document.createElement("div");
      tick.className = "ruler-tick";
      tick.style.width = `${stepSec * PX_PER_SEC}px`;
      const tm = Math.floor(t / 60);
      const ts = String(t % 60).padStart(2, "0");
      tick.textContent = `${tm}:${ts}`;
      ruler.appendChild(tick);
    }

    // V1 Video Clips Lane
    const vLane = $("tlVideoTrack");
    vLane.innerHTML = "";
    for (const clip of items) {
      const el = document.createElement("div");
      el.className = `tl-clip ${clip.id === state.selectedTimelineClipId ? "selected" : ""}`;
      el.style.width = `${Math.max(40, Math.round(clip.dur * PX_PER_SEC))}px`;
      const numStr = String(clip.shot_num).padStart(2, "0");

      if (clip.keyframe_filename) {
        const img = document.createElement("img");
        img.src = `/media/${encodeURIComponent(state.activeProject)}/02_Keyframes/${encodeURIComponent(clip.keyframe_filename)}`;
        img.alt = "";
        el.appendChild(img);
      }
      const info = document.createElement("div");
      info.className = "tl-clip-info";
      info.innerHTML = `<strong>#${numStr} ${escapeHtml(clip.label || "")}</strong><span>${Number(clip.dur).toFixed(1)}s${clip.mute_sfx ? " · muted" : ""}</span>`;
      el.appendChild(info);

      el.addEventListener("click", () => {
        state.selectedTimelineClipId = clip.id;
        syncLiveMediaToTime(clip.tlStart, true);
        renderStep6Assemble();
      });
      vLane.appendChild(el);
    }

    // A1 Master Music Lane
    const mLane = $("tlMusicTrack");
    const totalPx = Math.max(200, Math.round(totalSec * PX_PER_SEC));
    mLane.innerHTML = state.project?.audio_filename
      ? `<div class="tl-audio-bar" style="min-width:${totalPx}px"><span>🎵 ${escapeHtml(state.project.audio_filename)}</span><span>${mPct}% vol</span></div>`
      : `<div class="muted small" style="padding:8px">No master audio track loaded (add in Step 0).</div>`;

    // A2 Ambient SFX Lane (individual per-clip blocks aligned with V1 — click to mute/unmute)
    const sLane = $("tlSfxTrack");
    sLane.innerHTML = "";
    for (const clip of items) {
      const sfxEl = document.createElement("div");
      sfxEl.className = `tl-sfx-clip ${clip.mute_sfx ? "muted-sfx" : ""}`;
      sfxEl.style.width = `${Math.max(40, Math.round(clip.dur * PX_PER_SEC))}px`;
      sfxEl.title = clip.mute_sfx
        ? "Click to unmute this clip's ambient SFX"
        : "Click to mute this clip's ambient SFX";
      const numStr = String(clip.shot_num).padStart(2, "0");
      sfxEl.innerHTML = `<span>${clip.mute_sfx ? "🔇" : "🔊"} #${numStr}</span><span>${clip.mute_sfx ? "Muted" : `${sPct}%`}</span>`;
      sfxEl.addEventListener("click", () => {
        const updated = clips.map((c) =>
          c.id === clip.id ? { ...c, mute_sfx: !c.mute_sfx } : c
        );
        saveTimelinePatch({ clips: updated });
      });
      sLane.appendChild(sfxEl);
    }

    // Selected Clip Trim Bar
    const selectedClip = clips.find((c) => c.id === state.selectedTimelineClipId);
    const trimBar = $("clipTrimBar");
    if (selectedClip) {
      trimBar.classList.remove("hidden");
      $("trimClipTitle").textContent = `Shot #${String(selectedClip.shot_num).padStart(2, "0")} — ${selectedClip.clip_filename}`;
      $("trimStartInput").value = String(selectedClip.trim_start_sec ?? 0);
      $("trimDurInput").value = String(selectedClip.duration_sec ?? 6);
      $("trimMuteCheck").checked = !!selectedClip.mute_sfx;
    } else {
      trimBar.classList.add("hidden");
    }

    if (clips.length > 0 && !state.tlPlaying) {
      syncLiveMediaToTime(state.tlCurrentSec, false);
    }
  }

  async function saveTimelinePatch(patch) {
    try {
      const data = await api("/api/timeline", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      applyProjectPayload(data);
    } catch (err) {
      toast(err.message, "err");
    }
  }

  function ensureRenderPoller() {
    if (state.renderPollTimer) return;
    state.renderPollTimer = setInterval(async () => {
      try {
        const st = await api("/api/timeline/render-status");
        if (st.render_status === "completed" || st.render_status === "failed") {
          clearInterval(state.renderPollTimer);
          state.renderPollTimer = null;
          await loadProject();
          if (st.render_status === "completed") {
            toast(`Rendered 04_Export/${st.export_filename}!`);
          } else {
            toast(`Render failed: ${st.render_error}`, "err");
          }
        }
      } catch (_) {}
    }, 2500);
  }

  // ==================== POPUP MODALS ====================
  function openBibleModal() {
    if (!state.project) return;
    $("modalStyleBible").value = state.project.style_bible || "";
    $("modalCharacterBible").value = state.project.character_bible || "";
    openModal("bibleModal");
  }

  function renderRefsModal() {
    const banner = $("looseRefsBanner");
    if (state.looseRootImages.length > 0) {
      banner.classList.remove("hidden");
      $("looseRefsText").textContent =
        `Found ${state.looseRootImages.length} image(s) in ${state.activeProject}/ (${state.looseRootImages.join(", ")}).`;
    } else {
      banner.classList.add("hidden");
    }

    const grid = $("refsModalGrid");
    grid.innerHTML = "";
    if (state.references.length === 0) {
      grid.innerHTML = `<div class="muted small" style="grid-column:1/-1;padding:12px">No images in 01_References/ yet. Click "+ Upload Reference Images" above.</div>`;
      return;
    }

    const activeSet = new Set(state.project?.active_references || []);
    for (const ref of state.references) {
      const isActive = activeSet.has(ref.filename);
      const card = document.createElement("div");
      card.className = `ref-thumb ${isActive ? "active" : ""}`;
      card.innerHTML = `
        <img src="${ref.url}" alt="${escapeHtml(ref.filename)}" loading="lazy" />
        <span class="ref-check">${isActive ? "✓" : ""}</span>
        <div class="ref-name">${escapeHtml(ref.filename)}</div>
      `;
      card.addEventListener("click", async () => {
        if (activeSet.has(ref.filename)) activeSet.delete(ref.filename);
        else activeSet.add(ref.filename);
        state.project.active_references = Array.from(activeSet);
        renderRefsModal();
        renderActiveStep();
        try {
          await api("/api/project", {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ active_references: state.project.active_references }),
          });
        } catch (err) {
          toast(err.message, "err");
        }
      });
      grid.appendChild(card);
    }
  }

  function openRefsModal() {
    renderRefsModal();
    openModal("refsModal");
  }

  function openShotModal(shotId) {
    const shot = (state.project?.shots || []).find((s) => s.id === shotId);
    if (!shot) return;
    state.editingShotId = shot.id;
    state.editingShotRefs = new Set(shot.selected_references || []);

    const numStr = String(shot.shot_num).padStart(2, "0");
    $("shotModalBadge").textContent = `Shot #${numStr}`;
    $("shotModalTitle").textContent = shot.section || "Shot Details";
    $("smTimestamp").value = shot.timestamp || "0:00-0:06";
    $("smSection").value = shot.section || "";
    $("smMode").value = shot.recommended_veo_mode || "photo_to_video";
    $("smDirection").value = shot.scene_direction || "";
    $("smKeyframePrompt").value = shot.keyframe_prompt || "";
    $("smMotionPrompt").value = shot.veo_motion_prompt || "";

    const wrap = $("smRefsWrap");
    const chips = $("smRefChips");
    chips.innerHTML = "";
    if (state.references.length === 0) {
      wrap.classList.add("hidden");
    } else {
      wrap.classList.remove("hidden");
      for (const ref of state.references) {
        const chip = document.createElement("span");
        chip.className = `ref-chip ${state.editingShotRefs.has(ref.filename) ? "selected" : ""}`;
        chip.innerHTML = `<img src="${ref.url}" alt="" /><span>${escapeHtml(ref.filename)}</span>`;
        chip.addEventListener("click", () => {
          if (state.editingShotRefs.has(ref.filename)) state.editingShotRefs.delete(ref.filename);
          else state.editingShotRefs.add(ref.filename);
          chip.classList.toggle("selected");
        });
        chips.appendChild(chip);
      }
    }

    openModal("shotModal");
  }

  function openSettingsModal() {
    if (!state.project) return;
    const cfg = state.project.settings || {};
    $("setMusicModel").value = cfg.music_model || "lyria-3.5";
    $("setTextModel").value = cfg.text_model || "gemini-4-hydrogen";
    $("setImageModel").value = cfg.image_model || "gemini-nano-banana-2.1";
    $("setImageSize").value = cfg.image_size || "2K";
    $("setVideoModel").value = cfg.video_model || "gemini-omni-1.2-flash";
    $("setVideoRes").value = cfg.video_resolution || "720p";
    $("setBatchTier").value = cfg.batch_service_tier || "flex";
    $("settingsApiStatus").textContent = state.apiKeyConfigured
      ? "Configured in workspace .env"
      : "Missing — add GEMINI_API_KEY to .env";
    $("settingsFolderRoot").textContent = state.folders.root || state.activeProject;
    openModal("settingsModal");
  }

  function openLightbox(src, caption) {
    $("lightboxImg").src = src;
    $("lightboxCaption").textContent = caption;
    openModal("lightboxModal");
  }

  // ==================== ACTIONS & POLLERS ====================
  function updateLocalShot(updatedShot) {
    const idx = (state.project?.shots || []).findIndex((s) => s.id === updatedShot.id);
    if (idx >= 0) state.project.shots[idx] = updatedShot;
    renderStepper();
    renderActiveStep();
  }

  async function uploadAudioFile(file) {
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    try {
      toast(`Uploading ${file.name}...`);
      const data = await api("/api/audio/upload", { method: "POST", body: fd });
      state.showReplaceTrack = false;
      applyProjectPayload(data);
      toast(`Saved ${file.name} — song generation bypassed!`);
    } catch (err) {
      toast(err.message, "err");
    }
  }

  function ensureAudioPoller() {
    if (state.audioPollTimer) return;
    state.audioPollTimer = setInterval(async () => {
      try {
        const st = await api("/api/audio/status");
        if (st.audio_gen_status === "completed" || st.audio_gen_status === "failed") {
          clearInterval(state.audioPollTimer);
          state.audioPollTimer = null;
          await loadProject();
          if (st.audio_gen_status === "completed") {
            toast(`Generated song saved to 00_Audio/${st.audio_filename}`);
          } else {
            toast(`Music generation failed: ${st.audio_gen_error}`, "err");
          }
        }
      } catch (_) {}
    }, 3000);
  }

  async function runSinglePrompt(shotId) {
    state.busyShots.add(shotId);
    renderActiveStep();
    try {
      const res = await api(`/api/shots/${shotId}/generate-prompt`, { method: "POST" });
      updateLocalShot(res.shot);
      toast(`Generated prompt for Shot #${String(res.shot.shot_num).padStart(2, "0")}`);
    } catch (err) {
      toast(`Prompt error: ${err.message}`, "err");
    } finally {
      state.busyShots.delete(shotId);
      renderActiveStep();
    }
  }

  async function runSingleKeyframe(shotId, autoApprove = false) {
    state.busyShots.add(shotId);
    renderActiveStep();
    try {
      const qs = autoApprove ? "?auto_approve=true" : "";
      const res = await api(`/api/shots/${shotId}/generate-keyframe${qs}`, { method: "POST" });
      if (autoApprove) state.mediaView[shotId] = "keyframe";
      updateLocalShot(res.shot);
      toast(
        autoApprove
          ? `Regenerated & approved ${res.shot.keyframe_filename} — ready to animate!`
          : `Saved 02_Keyframes/${res.shot.keyframe_filename}`
      );
    } catch (err) {
      toast(`Keyframe error: ${err.message}`, "err");
    } finally {
      state.busyShots.delete(shotId);
      renderActiveStep();
    }
  }

  async function toggleApprove(shotId, approved) {
    try {
      const res = await api(`/api/shots/${shotId}/approve?approved=${approved}`, { method: "POST" });
      updateLocalShot(res.shot);
      toast(approved ? "Approved — ready in Step 4!" : "Marked unapproved");
    } catch (err) {
      toast(err.message, "err");
    }
  }

  function stopLipsyncSongPreview() {
    if (state.lsPreviewTimer) {
      clearInterval(state.lsPreviewTimer);
      state.lsPreviewTimer = null;
    }
    if (state.lsAudioPreviewEl) {
      state.lsAudioPreviewEl.pause();
    }
    state.lsPreviewShotId = null;
  }

  function toggleLipsyncSongPreview(shot, videoEl) {
    if (state.lsPreviewShotId === shot.id) {
      stopLipsyncSongPreview();
      videoEl.pause();
      renderStep5Lipsync();
      return;
    }
    stopLipsyncSongPreview();
    if (!state.audioUrl) return toast("No master MP3 loaded in Step 0.", "err");

    if (!state.lsAudioPreviewEl) {
      state.lsAudioPreviewEl = new Audio();
    }
    const aud = state.lsAudioPreviewEl;
    const src = `${state.audioUrl}?v=${encodeURIComponent(state.project?.audio_updated_at || "1")}`;
    if (aud.dataset.src !== src) {
      aud.src = src;
      aud.dataset.src = src;
    }

    const startSec = Math.max(0, Number(shot.start_sec) || 0);
    const endSec = Math.max(startSec + 1, Number(shot.end_sec) || startSec + 6);
    state.lsPreviewShotId = shot.id;

    // Mute video's embedded audio so only the exact master MP3 window plays
    videoEl.muted = true;
    try { videoEl.currentTime = 0; } catch (_) {}

    const startPlayback = () => {
      try { aud.currentTime = startSec; } catch (_) {}
      aud.volume = 1.0;
      aud.play().catch(() => {});
      videoEl.play().catch(() => {});

      state.lsPreviewTimer = setInterval(() => {
        if (aud.paused || aud.currentTime >= endSec) {
          stopLipsyncSongPreview();
          videoEl.pause();
          videoEl.muted = false;
          renderStep5Lipsync();
        }
      }, 150);
    };

    if (aud.readyState >= 1) {
      startPlayback();
    } else {
      aud.onloadedmetadata = () => startPlayback();
      aud.load();
    }

    // Update button label immediately without re-creating the playing video element
    const card = videoEl.closest(".visual-card");
    if (card) {
      for (const b of document.querySelectorAll("#step5LipsyncGrid .visual-card button")) {
        if (b.textContent === "■ Stop Song") {
          b.textContent = "🎵 Preview w/ Song";
          b.className = "btn btn-sm btn-secondary";
        }
      }
      const btn = Array.from(card.querySelectorAll("button")).find((b) =>
        b.textContent.includes("Preview w/ Song")
      );
      if (btn) {
        btn.textContent = "■ Stop Song";
        btn.className = "btn btn-sm btn-accent";
      }
    }
  }

  async function runLipsyncShot(shotId) {
    try {
      const res = await api(`/api/shots/${shotId}/lipsync`, { method: "POST" });
      updateLocalShot(res.shot);
      state.pollingLipsyncIds.add(shotId);
      ensureLipsyncPoller();
      toast("Started local Apple MLX Lip-Sync...");
    } catch (err) {
      toast(`Lip-Sync error: ${err.message}`, "err");
    }
  }

  async function runSharpenLocalShot(shotId) {
    try {
      const res = await api(`/api/shots/${shotId}/sharpen-local`, { method: "POST" });
      updateLocalShot(res.shot);
      state.pollingLipsyncIds.add(shotId);
      ensureLipsyncPoller();
      toast("Started free local GFPGAN v1.4 mouth sharpening...");
    } catch (err) {
      toast(`Local Sharpen error: ${err.message}`, "err");
    }
  }

  async function runPolishShot(shotId) {
    try {
      const res = await api(`/api/shots/${shotId}/polish`, { method: "POST" });
      updateLocalShot(res.shot);
      state.pollingLipsyncIds.add(shotId);
      ensureLipsyncPoller();
      toast("Started Gemini Omni 1.2 Flash HD mouth polish...");
    } catch (err) {
      toast(`HD Polish error: ${err.message}`, "err");
    }
  }

  function ensureLipsyncPoller() {
    if (state.lipsyncPollTimer) return;
    state.lipsyncPollTimer = setInterval(async () => {
      if (state.pollingLipsyncIds.size === 0) {
        clearInterval(state.lipsyncPollTimer);
        state.lipsyncPollTimer = null;
        return;
      }
      for (const shotId of Array.from(state.pollingLipsyncIds)) {
        try {
          const st = await api(`/api/shots/${shotId}/lipsync-status`);
          if (st.lipsync_status === "completed" || st.lipsync_status === "failed") {
            state.pollingLipsyncIds.delete(shotId);
            await loadProject();
            if (st.lipsync_status === "completed") {
              state.mediaView[shotId] = "clip";
              renderActiveStep();
              toast(`Lip-sync complete for ${st.clip_filename}!`);
            } else {
              toast(`Lip-sync failed: ${st.lipsync_error || "Unknown error"}`, "err");
            }
          }
        } catch (_) {}
      }
    }, 3000);
  }

  async function runAnimateShot(shotId) {
    try {
      const res = await api(`/api/shots/${shotId}/animate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      updateLocalShot(res.shot);
      state.pollingAnimIds.add(shotId);
      ensureAnimationPoller();
      toast("Started Gemini Omni 1.2 Flash animation...");
    } catch (err) {
      toast(err.message, "err");
    }
  }

  function ensureAnimationPoller() {
    if (state.animPollTimer) return;
    state.animPollTimer = setInterval(async () => {
      if (state.pollingAnimIds.size === 0) {
        clearInterval(state.animPollTimer);
        state.animPollTimer = null;
        return;
      }
      for (const shotId of Array.from(state.pollingAnimIds)) {
        try {
          const st = await api(`/api/shots/${shotId}/animation-status`);
          if (st.animation_status === "completed" || st.animation_status === "failed") {
            state.pollingAnimIds.delete(shotId);
            await loadProject();
            if (st.animation_status === "completed") {
              state.mediaView[shotId] = "clip";
              renderActiveStep();
              toast(`Saved video clip: 03_Clips/${st.clip_filename}`);
            } else {
              toast(`Animation failed: ${st.animation_error}`, "err");
            }
          }
        } catch (_) {}
      }
    }, 4000);
  }

  // Batch Runner
  async function startBatch(endpoint) {
    try {
      const status = await api(endpoint, { method: "POST" });
      renderBatchStatus(status);
      ensureBatchPoller();
    } catch (err) {
      toast(err.message, "err");
    }
  }

  function renderBatchStatus(st) {
    const bar = $("batchProgressBar");
    const stopBtn = $("btnStopBatch");
    const btnP = $("btnBatchPrompts");
    const btnK = $("btnBatchKeyframes");
    const btnC = $("btnBatchClips");
    const btnC10 = $("btnBatchClips10");
    const btnLS = $("btnBatchLipsync");
    const btnPol = $("btnBatchPolish");

    if (!st.running && st.total === 0) {
      bar.classList.add("hidden");
      btnP.disabled = false;
      btnK.disabled = false;
      btnC.disabled = false;
      btnC10.disabled = false;
      if (btnLS) btnLS.disabled = false;
      if (btnPol) btnPol.disabled = false;
      return;
    }

    bar.classList.remove("hidden");
    const done = (st.completed || 0) + (st.failed || 0);
    const pct = st.total > 0 ? Math.min(100, Math.round((done / st.total) * 100)) : 0;
    $("batchMessage").textContent = st.current_message || (st.running ? "Running..." : "Finished");
    $("batchCounts").textContent = `${done} / ${st.total}${st.failed ? ` (${st.failed} failed)` : ""}`;
    $("batchProgressFill").style.width = `${pct}%`;

    const errBox = $("batchErrors");
    if (st.errors && st.errors.length > 0) {
      errBox.classList.remove("hidden");
      errBox.textContent = st.errors.join(" | ");
    } else {
      errBox.classList.add("hidden");
    }

    stopBtn.classList.toggle("hidden", !st.running);
    stopBtn.disabled = !!st.stop_requested;
    btnP.disabled = !!st.running;
    btnK.disabled = !!st.running;
    btnC.disabled = !!st.running;
    btnC10.disabled = !!st.running;
    if (btnLS) btnLS.disabled = !!st.running;
    if (btnPol) btnPol.disabled = !!st.running;
  }

  function ensureBatchPoller() {
    if (state.batchPollTimer) return;
    state.lastBatchDone = -1;
    state.batchPollTimer = setInterval(async () => {
      try {
        const res = await fetch("/api/batch/status");
        const st = await res.json();
        renderBatchStatus(st);

        const done = (st.completed || 0) + (st.failed || 0);
        const progressChanged = state.lastBatchDone !== -1 && done !== state.lastBatchDone;
        state.lastBatchDone = done;

        if (!st.running) {
          clearInterval(state.batchPollTimer);
          state.batchPollTimer = null;
          state.lastBatchDone = -1;
          await loadProject();
          toast(st.current_message || "Batch finished");
        } else if (progressChanged) {
          // Only refresh project data when a shot actually completes/fails (not every 1.8s!)
          await loadProject();
        }
      } catch (_) {}
    }, 2000);
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ==================== EVENT WIRING ====================
  function bindEvents() {
    // Refresh deferred grid updates cleanly once a playing video pauses or ends
    document.addEventListener(
      "pause",
      (e) => {
        if (e.target?.tagName === "VIDEO" && state.pendingGridRefresh && !isAnyCardVideoPlaying()) {
          state.pendingGridRefresh = false;
          renderActiveStep();
        }
      },
      true
    );
    document.addEventListener(
      "ended",
      (e) => {
        if (e.target?.tagName === "VIDEO" && state.pendingGridRefresh && !isAnyCardVideoPlaying()) {
          state.pendingGridRefresh = false;
          renderActiveStep();
        }
      },
      true
    );

    // Stepper & Jump buttons
    $("stepperNav").addEventListener("click", (e) => {
      const btn = e.target.closest(".step-pill");
      if (btn) setStep(Number(btn.dataset.step));
    });
    document.body.addEventListener("click", (e) => {
      const jump = e.target.closest("[data-jump]");
      if (jump) setStep(Number(jump.dataset.jump));

      const closeId = e.target.closest("[data-close-modal]")?.dataset.closeModal;
      if (closeId) closeModal(closeId);
    });

    // Backdrop click & Escape to close modals
    for (const modal of document.querySelectorAll(".modal")) {
      modal.addEventListener("click", (e) => {
        if (e.target === modal) modal.classList.add("hidden");
      });
    }
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        for (const m of document.querySelectorAll(".modal")) m.classList.add("hidden");
      }
    });

    // Project switcher & New Project
    $("projectSelect").addEventListener("change", (e) => loadProject(e.target.value, true));
    $("btnNewProject").addEventListener("click", () => {
      $("newProjectNameInput").value = "";
      openModal("newProjectModal");
      $("newProjectNameInput").focus();
    });
    $("btnConfirmNewProject").addEventListener("click", async () => {
      const name = $("newProjectNameInput").value.trim();
      if (!name) return;
      try {
        const res = await fetch("/api/projects", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name }),
        });
        if (!res.ok) {
          const e = await res.json();
          throw new Error(e.detail || "Failed to create project");
        }
        const data = await res.json();
        closeModal("newProjectModal");
        applyProjectPayload(data, true);
        setStep(0);
        toast(`Created project '${data.active_project}'`);
      } catch (err) {
        toast(err.message, "err");
      }
    });

    // Header / Quick Popup Triggers
    $("btnOpenBible").addEventListener("click", openBibleModal);
    $("chipOpenBible").addEventListener("click", openBibleModal);
    $("btnOpenRefs").addEventListener("click", openRefsModal);
    $("chipOpenRefs").addEventListener("click", openRefsModal);
    $("btnOpenSettings").addEventListener("click", openSettingsModal);
    $("btnOpenLyrics").addEventListener("click", () => {
      $("modalAudioLyrics").value = state.project?.audio_lyrics || "";
      openModal("lyricsModal");
    });

    // Step 0 — Mode switch, Replace toggle, Music Generation & Upload
    $("step0ModeSwitch").addEventListener("click", (e) => {
      const tab = e.target.closest(".mode-tab");
      if (!tab) return;
      state.step0Mode = tab.dataset.step0Mode;
      renderStep0();
    });

    $("btnToggleReplaceTrack").addEventListener("click", () => {
      state.showReplaceTrack = !state.showReplaceTrack;
      renderStep0();
    });

    $("btnGenerateMusic").addEventListener("click", async () => {
      const prompt = $("musicPromptInput").value.trim();
      if (!prompt) {
        toast("Enter a song prompt first.", "err");
        return;
      }
      try {
        const data = await api("/api/audio/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt,
            instrumental: $("musicInstrumentalCheck").checked,
          }),
        });
        applyProjectPayload(data);
        ensureAudioPoller();
        toast("Lyria 3.5 started generating your song...");
      } catch (err) {
        toast(err.message, "err");
      }
    });

    const dz = $("audioDropzone");
    dz.addEventListener("click", () => $("audioFileInput").click());
    $("audioFileInput").addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) uploadAudioFile(f);
      e.target.value = "";
    });
    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("dragover");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      const f = e.dataTransfer?.files?.[0];
      if (f) uploadAudioFile(f);
    });

    // Step 1 — Auto-Analyze Audio & Manual Shot List
    $("btnAnalyzeAudio").addEventListener("click", async () => {
      state.analyzingAudio = true;
      renderStep1();
      try {
        const data = await api("/api/audio/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            visual_concept: $("visualConceptInput").value.trim(),
            target_clip_sec: Number($("clipLengthSelect").value) || 6,
            replace_existing: true,
          }),
        });
        applyProjectPayload(data);
        toast(`Built ${data.state.shots.length} timestamped shots & Style Bible from song!`);
      } catch (err) {
        toast(err.message, "err");
      } finally {
        state.analyzingAudio = false;
        renderStep1();
      }
    });

    $("btnStep1Import").addEventListener("click", () => openModal("importShotsModal"));
    $("btnLoadSample").addEventListener("click", () => {
      $("shotImportText").value = [
        "Timestamp | Section | Scene Direction",
        "0:00-0:06 | Intro | Wide establishing dawn shot of a rustic wooden cabin in pine woods, mist drifting through golden morning light.",
        "0:06-0:12 | Verse 1 | Medium shot of the narrator leaning against a weathered fence post with a dry grin, acoustic guitar slung over his shoulder.",
        "0:12-0:18 | Chorus | Energetic wide shot of the full folk band playing outdoors in warm golden-hour sun flare.",
      ].join("\n");
    });

    $("btnConfirmImportShots").addEventListener("click", async () => {
      const raw = $("shotImportText").value.trim();
      if (!raw) return toast("Paste a shot list first.", "err");
      try {
        const data = await api("/api/shots/import", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            raw_text: raw,
            replace_existing: $("replaceShotsCheck").checked,
          }),
        });
        $("shotImportText").value = "";
        closeModal("importShotsModal");
        applyProjectPayload(data);
        toast(`Imported shots into ${state.activeProject}`);
      } catch (err) {
        toast(err.message, "err");
      }
    });

    $("btnStep1AddShot").addEventListener("click", async () => {
      try {
        const last = (state.project?.shots || []).slice(-1)[0];
        const start = last ? last.end_sec : 0;
        const end = start + 6;
        const fmt = (s) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
        const data = await api("/api/shots", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            timestamp: `${fmt(start)}-${fmt(end)}`,
            section: "Scene",
            scene_direction: "",
          }),
        });
        applyProjectPayload(data.project);
        openShotModal(data.shot.id);
      } catch (err) {
        toast(err.message, "err");
      }
    });

    // Modals Save Handlers
    $("btnSaveBibleModal").addEventListener("click", async () => {
      try {
        const data = await api("/api/project", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            style_bible: $("modalStyleBible").value,
            character_bible: $("modalCharacterBible").value,
          }),
        });
        closeModal("bibleModal");
        applyProjectPayload(data);
        toast("Saved Style & Character Bible");
      } catch (err) {
        toast(err.message, "err");
      }
    });

    $("btnSaveLyricsModal").addEventListener("click", async () => {
      try {
        const data = await api("/api/project", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ audio_lyrics: $("modalAudioLyrics").value }),
        });
        closeModal("lyricsModal");
        applyProjectPayload(data);
        toast("Saved track lyrics & notes");
      } catch (err) {
        toast(err.message, "err");
      }
    });

    $("btnSaveSettings").addEventListener("click", async () => {
      try {
        const data = await api("/api/project", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            settings: {
              music_model: $("setMusicModel").value,
              text_model: $("setTextModel").value,
              image_model: $("setImageModel").value,
              image_size: $("setImageSize").value,
              video_model: $("setVideoModel").value,
              video_resolution: $("setVideoRes").value,
              batch_service_tier: $("setBatchTier").value,
            },
          }),
        });
        closeModal("settingsModal");
        applyProjectPayload(data);
        toast("Saved Studio settings");
      } catch (err) {
        toast(err.message, "err");
      }
    });

    // References Modal Upload / Rescan / Import Loose
    $("btnUploadRefs").addEventListener("click", () => $("refFileInput").click());
    $("refFileInput").addEventListener("change", async (e) => {
      const files = Array.from(e.target.files || []);
      if (!files.length) return;
      const fd = new FormData();
      for (const f of files) fd.append("files", f);
      try {
        const data = await api("/api/references/upload", { method: "POST", body: fd });
        applyProjectPayload(data);
        renderRefsModal();
        toast(`Uploaded ${files.length} reference image(s)`);
      } catch (err) {
        toast(err.message, "err");
      } finally {
        e.target.value = "";
      }
    });
    $("btnRescanRefs").addEventListener("click", async () => {
      await loadProject();
      renderRefsModal();
      toast("Rescanned 01_References/");
    });
    $("btnImportLooseRefs").addEventListener("click", async () => {
      try {
        const data = await api("/api/references/import-loose", { method: "POST" });
        applyProjectPayload(data);
        renderRefsModal();
        toast(`Copied ${(data.copied || []).length} image(s) into 01_References/`);
      } catch (err) {
        toast(err.message, "err");
      }
    });

    // Shot Inspector Modal Actions
    $("btnModalSaveShot").addEventListener("click", async () => {
      if (!state.editingShotId) return;
      try {
        const res = await api(`/api/shots/${state.editingShotId}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            timestamp: $("smTimestamp").value,
            section: $("smSection").value,
            recommended_veo_mode: $("smMode").value,
            scene_direction: $("smDirection").value,
            keyframe_prompt: $("smKeyframePrompt").value,
            veo_motion_prompt: $("smMotionPrompt").value,
            selected_references: Array.from(state.editingShotRefs),
          }),
        });
        updateLocalShot(res.shot);
        closeModal("shotModal");
        toast(`Saved Shot #${String(res.shot.shot_num).padStart(2, "0")}`);
      } catch (err) {
        toast(err.message, "err");
      }
    });

    $("btnModalGenPrompt").addEventListener("click", async () => {
      if (!state.editingShotId) return;
      const btn = $("btnModalGenPrompt");
      btn.disabled = true;
      btn.innerHTML = `<span class="spinner"></span> Generating...`;
      try {
        // Save direction first so Gemini sees latest edit
        await api(`/api/shots/${state.editingShotId}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            timestamp: $("smTimestamp").value,
            section: $("smSection").value,
            scene_direction: $("smDirection").value,
          }),
        });
        const res = await api(`/api/shots/${state.editingShotId}/generate-prompt`, { method: "POST" });
        updateLocalShot(res.shot);
        openShotModal(res.shot.id);
        toast("Regenerated prompt");
      } catch (err) {
        toast(err.message, "err");
      } finally {
        btn.disabled = false;
        btn.textContent = "✨ Regenerate Prompt";
      }
    });

    $("btnModalDeleteShot").addEventListener("click", async () => {
      if (!state.editingShotId) return;
      if (!confirm("Delete this shot from the storyboard?")) return;
      try {
        const data = await api(`/api/shots/${state.editingShotId}`, { method: "DELETE" });
        closeModal("shotModal");
        applyProjectPayload(data);
        toast("Shot deleted");
      } catch (err) {
        toast(err.message, "err");
      }
    });

    // Batch & Export Buttons
    $("btnApproveAllKf").addEventListener("click", async () => {
      try {
        const data = await api("/api/shots/approve-all?approved=true", { method: "POST" });
        applyProjectPayload(data);
        const n = data.updated_count || 0;
        toast(n > 0 ? `Approved ${n} keyframe(s) — ready for Step 4!` : "All generated keyframes are already approved.");
      } catch (err) {
        toast(err.message, "err");
      }
    });
    $("btnBatchPrompts").addEventListener("click", () => startBatch("/api/batch/prompts"));
    $("btnBatchKeyframes").addEventListener("click", () => startBatch("/api/batch/keyframes"));
    $("btnBatchClips10").addEventListener("click", () => startBatch("/api/batch/clips?limit=10"));
    $("btnBatchClips").addEventListener("click", () => startBatch("/api/batch/clips"));
    $("btnBatchLipsync").addEventListener("click", () => startBatch("/api/batch/lipsync"));
    $("btnBatchSharpenLocal").addEventListener("click", () => startBatch("/api/batch/sharpen-local"));
    $("btnBatchPolish").addEventListener("click", () => startBatch("/api/batch/polish"));
    $("btnStopBatch").addEventListener("click", async () => {
      try {
        const res = await fetch("/api/batch/stop", { method: "POST" });
        renderBatchStatus(await res.json());
        toast("Stopping batch...");
      } catch (err) {
        toast(err.message, "err");
      }
    });
    $("btnExportCsv").addEventListener("click", () => {
      window.location.href = `/api/export/prompts.csv?project=${encodeURIComponent(state.activeProject)}`;
    });

    // Step 5 — Timeline Editor, Live Playhead & Export Events
    $("btnTlPlayPause").addEventListener("click", () => {
      if (state.tlPlaying) stopTimelinePlayback();
      else startTimelinePlayback();
    });

    $("btnTlRewind").addEventListener("click", () => {
      syncLiveMediaToTime(0, true);
    });

    $("tlRulerTrack").addEventListener("click", (e) => {
      const rect = $("tlRulerTrack").getBoundingClientRect();
      const x = e.clientX - rect.left + $("tlRulerTrack").scrollLeft - 8;
      const sec = Math.max(0, x / PX_PER_SEC);
      syncLiveMediaToTime(sec, true);
    });

    $("tlVideoTrack").addEventListener("scroll", () => {
      const sl = $("tlVideoTrack").scrollLeft;
      $("tlRulerTrack").scrollLeft = sl;
      $("tlMusicTrack").scrollLeft = sl;
      $("tlSfxTrack").scrollLeft = sl;
      updatePlayheadUI();
    });

    $("btnSyncTimeline").addEventListener("click", async () => {
      try {
        const data = await api("/api/timeline/sync", { method: "POST" });
        applyProjectPayload(data);
        toast(`Synced ${data.state.timeline.clips.length} clip(s) & updated timeline.otio`);
      } catch (err) {
        toast(err.message, "err");
      }
    });

    $("btnAutoTrimTimeline").addEventListener("click", async () => {
      try {
        const data = await api("/api/timeline/sync?auto_trim=true", { method: "POST" });
        applyProjectPayload(data);
        toast("Auto-trimmed all clips to match their shot segment lengths!");
      } catch (err) {
        toast(err.message, "err");
      }
    });

    $("btnExportOtio").addEventListener("click", () => {
      window.location.href = `/api/timeline/otio?project=${encodeURIComponent(state.activeProject)}`;
    });

    $("btnRenderFinal").addEventListener("click", async () => {
      try {
        const data = await api("/api/timeline/render", { method: "POST" });
        applyProjectPayload(data);
        ensureRenderPoller();
        toast("Rendering final music video MP4...");
      } catch (err) {
        toast(err.message, "err");
      }
    });

    $("musicVolRange").addEventListener("input", (e) => {
      $("musicVolVal").textContent = `${e.target.value}%`;
    });
    $("musicVolRange").addEventListener("change", (e) => {
      saveTimelinePatch({ music_volume: Number(e.target.value) / 100 });
    });

    $("sfxVolRange").addEventListener("input", (e) => {
      $("sfxVolVal").textContent = `${e.target.value}%`;
    });
    $("sfxVolRange").addEventListener("change", (e) => {
      saveTimelinePatch({ sfx_volume: Number(e.target.value) / 100 });
    });

    if ($("tlTransitionSelect")) {
      $("tlTransitionSelect").addEventListener("change", (e) => {
        saveTimelinePatch({ transition_type: e.target.value });
      });
    }
    if ($("tlTransitionDurSelect")) {
      $("tlTransitionDurSelect").addEventListener("change", (e) => {
        saveTimelinePatch({ transition_duration: Number(e.target.value) });
      });
    }

    $("btnClipMoveLeft").addEventListener("click", () => {
      const clips = [...(state.project?.timeline?.clips || [])];
      const idx = clips.findIndex((c) => c.id === state.selectedTimelineClipId);
      if (idx > 0) {
        [clips[idx - 1], clips[idx]] = [clips[idx], clips[idx - 1]];
        saveTimelinePatch({ clips });
      }
    });

    $("btnClipMoveRight").addEventListener("click", () => {
      const clips = [...(state.project?.timeline?.clips || [])];
      const idx = clips.findIndex((c) => c.id === state.selectedTimelineClipId);
      if (idx >= 0 && idx < clips.length - 1) {
        [clips[idx], clips[idx + 1]] = [clips[idx + 1], clips[idx]];
        saveTimelinePatch({ clips });
      }
    });

    $("btnClipRemove").addEventListener("click", () => {
      const clips = (state.project?.timeline?.clips || []).filter((c) => c.id !== state.selectedTimelineClipId);
      state.selectedTimelineClipId = null;
      saveTimelinePatch({ clips });
    });

    $("btnApplyClipTrim").addEventListener("click", () => {
      const clips = (state.project?.timeline?.clips || []).map((c) =>
        c.id === state.selectedTimelineClipId
          ? {
              ...c,
              trim_start_sec: Math.max(0, parseFloat($("trimStartInput").value) || 0),
              duration_sec: Math.max(0.5, parseFloat($("trimDurInput").value) || 6),
              mute_sfx: $("trimMuteCheck").checked,
            }
          : c
      );
      saveTimelinePatch({ clips });
      toast("Saved clip trim & updated timeline.otio");
    });

    // Step 3 & Step 4 Filter Tabs
    $("kfFilterTabs").addEventListener("click", (e) => {
      const btn = e.target.closest(".tab");
      if (!btn) return;
      state.kfFilter = btn.dataset.filter;
      for (const t of $("kfFilterTabs").querySelectorAll(".tab")) t.classList.toggle("active", t === btn);
      renderStep3();
    });
    $("animFilterTabs").addEventListener("click", (e) => {
      const btn = e.target.closest(".tab");
      if (!btn) return;
      state.animFilter = btn.dataset.animFilter;
      for (const t of $("animFilterTabs").querySelectorAll(".tab")) t.classList.toggle("active", t === btn);
      renderStep4();
    });
    $("lsFilterTabs").addEventListener("click", (e) => {
      const btn = e.target.closest(".tab");
      if (!btn) return;
      state.lsFilter = btn.dataset.lsFilter;
      for (const t of $("lsFilterTabs").querySelectorAll(".tab")) t.classList.toggle("active", t === btn);
      renderStep5Lipsync();
    });
  }

  // Boot
  bindEvents();
  loadProject(null, true).then(async () => {
    try {
      const res = await fetch("/api/batch/status");
      const st = await res.json();
      if (st.running) {
        renderBatchStatus(st);
        ensureBatchPoller();
      }
    } catch (_) {}
  });
})();
