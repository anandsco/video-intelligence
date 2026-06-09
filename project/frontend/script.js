// Scoriant Video Surveillance Dashboard Orchestration Script
// Standalone Widescreen Mockup - Boots Empty, Activates fully via local Upload Input

// ==========================================
// Videos Database (Starts empty as requested)
// ==========================================
const VIDEOS_DATABASE = {};

// Default template configs used to populate uploaded files dynamically
const MOCK_TEMPLATE_CONFIGS = {
  "video_1": {
    filename: "Video_1.mp4",
    breadcrumb: "Blackout detection Demo / Video_1.mp4",
    startsAt: "21/08/24, 15:14:09",
    durationSec: 53,
    bannerStart: "21/08/24 15:14:09",
    timelineStart: "15:14:09",
    timelineEnd: "15:15:02",
    timelineStartSec: 54849, // 15:14:09 in absolute seconds
    timelineEndSec: 54902,   // 15:15:02 in absolute seconds
    isDemo: true,
    metrics: {
      length: "0:00:53",
      detected: "0:00:16",
      missing: "0:00:37",
      missingPct: "69.81%",
      suspicious: 7
    },
    chunks: [
      { start: "15:14:09", end: "15:14:15", duration: "0:00:06s", startSec: 0, endSec: 6 },
      { start: "15:14:17", end: "15:14:20", duration: "0:00:03s", startSec: 8, endSec: 11 },
      { start: "15:14:22", end: "15:14:24", duration: "0:00:02s", startSec: 13, endSec: 15 },
      { start: "15:14:27", end: "15:14:33", duration: "0:00:06s", startSec: 18, endSec: 24 },
      { start: "15:14:38", end: "15:14:41", duration: "0:00:03s", startSec: 29, endSec: 32 },
      { start: "15:14:43", end: "15:14:49", duration: "0:00:06s", startSec: 34, endSec: 40 },
      { start: "15:14:51", end: "15:15:02", duration: "0:00:11s", startSec: 42, endSec: 53 }
    ],
    anomalies: {
      timeJumps: [
        { startPct: 0, widthPct: 11.3, startSec: 0, endSec: 6 },   
        { startPct: 15, widthPct: 5.7, startSec: 8, endSec: 11 },  
        { startPct: 24.5, widthPct: 3.8, startSec: 13, endSec: 15 },   
        { startPct: 33.9, widthPct: 11.3, startSec: 18, endSec: 24 },   
        { startPct: 54.7, widthPct: 5.7, startSec: 29, endSec: 32 },
        { startPct: 64.1, widthPct: 11.3, startSec: 34, endSec: 40 },
        { startPct: 79.2, widthPct: 20.8, startSec: 42, endSec: 53 }
      ],
      brightnessSpikes: [
        { startPct: 13, widthPct: 2 },
        { startPct: 22, widthPct: 2 },
        { startPct: 30, widthPct: 4 },
        { startPct: 50, widthPct: 4 },
        { startPct: 62, widthPct: 2 },
        { startPct: 77, widthPct: 2 }
      ]
    },
    objects: [
      { name: "Person-1", time: "15:14:12", sec: 3, type: "person" },
      { name: "Person-1", time: "15:14:14", sec: 5, type: "person" },
      { name: "Person-2", time: "15:14:28", sec: 19, type: "person" },
      { name: "Person-3", time: "15:14:31", sec: 22, type: "person" },
      { name: "Satchel Bounding", time: "15:14:45", sec: 36, type: "satchel" }
    ],
    hudLabel: "SUSPECT_WEAPON DETECTED"
  }
};

// ==========================================
// UI Elements & State
// ==========================================
let activeVideoId = null;
let isPlaying = false;
let currentTime = 0; 
let playbackRate = 1.0;
let animationFrameId = null;
let activeTab = "integrity"; // "integrity" or "objects"
let selectedTagHUD = null; // Toggled via Media Tags card clicks
let selectedPersonId = null;
let currentAnalysisEvents = [];
let personAliases = {};
let activeModalEvent = null;

// DOM Cache
const dom = {
  activeBreadcrumb: document.getElementById("activeBreadcrumb"),
  filesList: document.getElementById("filesList"),
  bannerStartTimestamp: document.getElementById("bannerStartTimestamp"),
  
  // File inputs
  realVideoInput: document.getElementById("realVideoInput"),
  plusBtn: document.querySelector(".plus-btn"),
  realVideoElement: document.getElementById("realVideoElement"),
  
  // Metrics
  integritySummaryCard: document.getElementById("integritySummaryCard"),
  objectSummaryCard: document.getElementById("objectSummaryCard"),
  valVideoLength: document.getElementById("valVideoLength"),
  valDetectedLength: document.getElementById("valDetectedLength"),
  valMissingLength: document.getElementById("valMissingLength"),
  valContentMissing: document.getElementById("valContentMissing"),
  valSuspiciousCount: document.getElementById("valSuspiciousCount"),
  
  // Player Controls
  canvas: document.getElementById("mockVideoCanvas"),
  scrubber: document.getElementById("videoScrubber"),
  scrubProgressBar: document.getElementById("scrubProgressBar"),
  playPauseBtn: document.getElementById("playPauseBtn"),
  playIcon: document.getElementById("playIcon"),
  pauseIcon: document.getElementById("pauseIcon"),
  playbackStatusText: document.getElementById("playbackStatusText"),
  timeCounter: document.getElementById("timeCounter"),
  playbackRateSlider: document.getElementById("playbackRateSlider"),
  rateValueDisplay: document.getElementById("rateValueDisplay"),
  snapshotBtn: document.getElementById("snapshotBtn"),
  fullscreenBtn: document.getElementById("fullscreenBtn"),
  hudStatus: document.getElementById("hudStatus"),
  playerControls: document.querySelector(".player-controls"),
  
  // Right Column List Components
  rightPanelTitle: document.querySelector(".missing-chunks-panel h2"),
  suspiciousAlertBox: document.getElementById("suspiciousAlertBox"),
  alertBoxText: document.getElementById("alertBoxText"),
  selectAllChunksLabel: document.querySelector(".chunks-selection-row .label-text"),
  chunksList: document.getElementById("chunksList"),
  
  // Timelines
  trackStartTime: document.getElementById("trackStartTime"),
  trackEndTime: document.getElementById("trackEndTime"),
  timeJumpsTrack: document.getElementById("timeJumpsTrack"),
  brightnessTrack: document.getElementById("brightnessTrack"),
  timelinePlayhead: document.getElementById("timelinePlayhead"),
  
  // Checkbox triggers
  selectAllFiles: document.getElementById("selectAllFiles"),
  selectAllChunks: document.getElementById("selectAllChunks"),
  
  // Theme Toggle
  themeToggleBtn: document.getElementById("themeToggleBtn"),
  
  // Tabs
  tabIntegrityCheck: document.getElementById("tabIntegrityCheck"),
  tabAnalyseObjects: document.getElementById("tabAnalyseObjects"),
  analyzeEventsBtn: document.getElementById("analyzeEventsBtn"),
  analysisProgress: document.getElementById("analysisProgress"),
  analysisProgressFill: document.getElementById("analysisProgressFill"),
  analysisProgressText: document.getElementById("analysisProgressText"),
  eventPanel: document.getElementById("eventPanel"),
  eventSummary: document.getElementById("eventSummary"),
  peopleList: document.getElementById("peopleList"),
  eventList: document.getElementById("eventList"),
  analysisSummary: null,
  eventModal: document.getElementById("eventModal"),
  closeEventModal: document.getElementById("closeEventModal"),
  modalEventTitle: document.getElementById("modalEventTitle"),
  modalEventTime: document.getElementById("modalEventTime"),
  modalEventDuration: document.getElementById("modalEventDuration"),
  modalEventDescription: document.getElementById("modalEventDescription"),
  eventClipPlayer: document.getElementById("realVideoElement")
};

const ctx = dom.canvas.getContext("2d");

// ==========================================
// Initialization
// ==========================================
document.addEventListener("DOMContentLoaded", () => {
  renderFilesList();
  setupInitialStandbyState();
  setupEventListeners();
  startCanvasLoop();
});

function setupInitialStandbyState() {
  dom.activeBreadcrumb.textContent = "Waiting for surveillance feed...";
  dom.bannerStartTimestamp.textContent = "STANDBY MODE";
  
  // Metrics Reset based on active tab selection
  if (activeTab === "integrity") {
    dom.integritySummaryCard.classList.remove("hidden");
    dom.objectSummaryCard.classList.add("hidden");
    dom.valVideoLength.textContent = "-";
    dom.valDetectedLength.textContent = "-";
    dom.valMissingLength.textContent = "-";
    dom.valContentMissing.textContent = "-";
    dom.valSuspiciousCount.textContent = "-";
    
    dom.rightPanelTitle.textContent = "Missing Chunks";
    dom.suspiciousAlertBox.classList.remove("hidden");
    document.querySelector(".chunks-selection-row").classList.remove("hidden");
    dom.suspiciousAlertBox.className = "alert-box-red";
    dom.alertBoxText.textContent = "No active video streams loaded.";
    dom.chunksList.innerHTML = `<div class="empty-state-text" style="color: var(--text-muted); font-size: 12px; padding: 20px; text-align: center;">Click the [+] button in Project Files to load a video.</div>`;
  } else {
    dom.integritySummaryCard.classList.add("hidden");
    dom.objectSummaryCard.classList.remove("hidden");
    
    dom.rightPanelTitle.textContent = "Media Analytics";
    dom.suspiciousAlertBox.classList.add("hidden");
    document.querySelector(".chunks-selection-row").classList.add("hidden");
    
    // Blank Media Tags grid placeholder for Standby mode
    dom.chunksList.innerHTML = `
      <div class="media-tags-header-row">
        <span class="media-tags-title">Media Tags</span>
        <label class="media-tags-select-all">
          <input type="checkbox" id="mediaTagsSelectAll" disabled />
          <span class="checkbox-custom"></span>
          <span class="select-all-label">All (0)</span>
        </label>
      </div>
      <div class="media-tags-grid">
        <div class="media-tag-card dashed-card" style="grid-column: span 3; padding: 30px;">
          <span style="color: var(--text-muted); font-size: 11px;">Upload a video to analyze objects.</span>
        </div>
      </div>
    `;
  }
  
  dom.trackStartTime.textContent = "00:00:00";
  dom.trackEndTime.textContent = "00:00:00";
  
  dom.timeJumpsTrack.innerHTML = "";
  dom.brightnessTrack.innerHTML = "";
  dom.timeCounter.textContent = "0:00 / 0:00";
  dom.hudStatus.textContent = "STATUS: STANDBY";
  dom.hudStatus.style.color = "var(--text-muted)";
  dom.hudStatus.parentElement.style.borderColor = "var(--panel-border)";
  updateAnalysisProgressUI(0, "Waiting for analysis");
}

function setupEventListeners() {
  // Play/Pause Action
  dom.playPauseBtn.addEventListener("click", togglePlay);
  dom.realVideoElement.addEventListener("click", togglePlay);
  dom.realVideoElement.style.cursor = "pointer";
  
  // Scrubber Dragging
  dom.scrubber.addEventListener("input", (e) => {
    if (!activeVideoId) return;
    const pct = parseFloat(e.target.value);
    const video = VIDEOS_DATABASE[activeVideoId];
    if (!video) return;
    
    currentTime = (pct / 100) * video.durationSec;
    if (dom.realVideoElement.src) {
      dom.realVideoElement.currentTime = currentTime;
    }
    updateTimeUI(video);
  });

  // Playback Speed Slider
  dom.playbackRateSlider.addEventListener("input", (e) => {
    playbackRate = parseFloat(e.target.value);
    dom.rateValueDisplay.textContent = `${playbackRate}x`;
    if (activeVideoId && dom.realVideoElement.src) {
      dom.realVideoElement.playbackRate = playbackRate;
    }
    dom.playbackStatusText.textContent = isPlaying ? `Playing at ${playbackRate}x` : "Paused";
  });

  // Snapshot flash effect
  dom.snapshotBtn.addEventListener("click", () => {
    if (!activeVideoId) {
      alert("No active video feed to capture.");
      return;
    }
    dom.canvas.style.borderColor = "#ffffff";
    dom.canvas.style.boxShadow = "0 0 30px #ffffff";
    setTimeout(() => {
      dom.canvas.style.borderColor = "";
      dom.canvas.style.boxShadow = "";
      alert("Snapshot captured: threat event logged inside Scoriant storage.");
    }, 150);
  });

  // Fullscreen toggle
  dom.fullscreenBtn.addEventListener("click", () => {
    if (!activeVideoId) return;
    if (document.fullscreenElement) {
      document.exitFullscreen();
    } else {
      dom.canvas.parentElement.requestFullscreen().catch(err => {
        alert("Fullscreen error: " + err.message);
      });
    }
  });

  // Multiple checkboxes
  dom.selectAllFiles.addEventListener("change", (e) => {
    document.querySelectorAll(".file-item input[type='checkbox']").forEach(cb => {
      cb.checked = e.target.checked;
    });
  });

  dom.selectAllChunks.addEventListener("change", (e) => {
    document.querySelectorAll(".chunk-item input[type='checkbox']").forEach(cb => {
      cb.checked = e.target.checked;
    });
  });

  // Theme Toggles
  if (dom.themeToggleBtn) {
    dom.themeToggleBtn.addEventListener("click", () => {
      const isLight = document.body.classList.toggle("light-theme");
      if (isLight) {
        dom.themeToggleBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="moon-icon"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>`;
      } else {
        dom.themeToggleBtn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="sun-icon"><circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="M4.93 4.93l1.41 1.41"/><path d="M17.66 17.66l1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="M6.34 17.66l-1.41 1.41"/><path d="M19.07 4.93l-1.41 1.41"/></svg>`;
      }
    });
  }

  dom.analyzeEventsBtn.addEventListener("click", analyzeEventsForCurrentVideo);
  dom.closeEventModal.addEventListener("click", closeEventModal);
  
  // Maximize Event Modal listeners
  const maximizeModal = document.getElementById("maximizeModal");
  const maximizeEventBtn = document.getElementById("maximizeEventBtn");
  const closeMaximizeModal = document.getElementById("closeMaximizeModal");
  
  if (maximizeEventBtn) {
    maximizeEventBtn.addEventListener("click", () => {
      if (activeModalEvent) {
        // Pause main player first to prevent dual audio/playback overlap
        dom.realVideoElement.pause();
        isPlaying = false;
        updatePlayStateUI();

        document.getElementById("maxModalTitle").textContent = activeModalEvent.event || "Event";
        document.getElementById("maxModalTime").textContent = `Time: ${activeModalEvent.start_time || "--:--:--"} to ${activeModalEvent.end_time || "--:--:--"}`;
        document.getElementById("maxModalDuration").textContent = activeModalEvent.duration ? `Duration: ${activeModalEvent.duration} seconds` : activeModalEvent.people_count ? `Peak crowd: ${activeModalEvent.people_count} people` : "";
        document.getElementById("maxModalDescription").textContent = applyPersonAliasesToText(activeModalEvent.description || "A surveillance incident was detected.");
        
        const maxVideo = document.getElementById("maxModalVideo");
        maxVideo.src = activeModalEvent.clip_path || "";
        maxVideo.load();
        
        // Populate combined metrics and graphs in the popup
        populatePopupAnalysisSummary();
        
        maximizeModal.classList.remove("hidden");
      }
    });
  }
  
  if (closeMaximizeModal) {
    closeMaximizeModal.addEventListener("click", () => {
      const maxVideo = document.getElementById("maxModalVideo");
      maxVideo.pause();
      maxVideo.src = "";
      maximizeModal.classList.add("hidden");
    });
  }
  dom.modalEventTitle.addEventListener("input", (e) => {
    if (activeModalEvent) {
      activeModalEvent.event = e.target.value.trim() || "Event";
      updateRenderedEventDescriptions();
      updateSummaryCard();
    }
  });

  // Sidebar Plus Button trigger file upload
  dom.plusBtn.addEventListener("click", () => {
    dom.realVideoInput.click();
  });

  dom.realVideoInput.addEventListener("change", (e) => {
    if (e.target.files.length > 0) {
      handleVideoUpload(e.target.files[0]);
    }
  });

  // Active Tab Toggles - fully responsive even before files are uploaded!
  dom.tabIntegrityCheck.addEventListener("click", () => {
    activeTab = "integrity";
    dom.tabIntegrityCheck.classList.add("active");
    dom.tabAnalyseObjects.classList.remove("active");
    loadTabContent();
  });

  dom.tabAnalyseObjects.addEventListener("click", () => {
    activeTab = "objects";
    dom.tabIntegrityCheck.classList.remove("active");
    dom.tabAnalyseObjects.classList.add("active");
    loadTabContent();
  });

  // Sync back hidden video playback
  dom.realVideoElement.addEventListener("timeupdate", () => {
    const video = VIDEOS_DATABASE[activeVideoId];
    if (video && isPlaying) {
      currentTime = dom.realVideoElement.currentTime;
      updateTimeUI(video);
    }
  });

  dom.realVideoElement.addEventListener("ended", () => {
    isPlaying = false;
    updatePlayStateUI();
  });
}

// ==========================================
// Sidebar File Items Rendering & Management
// ==========================================
function renderFilesList() {
  dom.filesList.innerHTML = "";
  const videos = Object.values(VIDEOS_DATABASE);
  
  if (videos.length === 0) {
    dom.filesList.innerHTML = `<div class="empty-state-text" style="color: var(--text-muted); font-size: 11px; padding: 24px 10px; text-align: center; line-height: 1.5;">No active video streams loaded.<br><span style="color: var(--primary-accent); cursor: pointer; font-weight: 600;" onclick="dom.realVideoInput.click()">Click here</span> or press the [+] button to add files.</div>`;
    return;
  }
  
  videos.forEach(video => {
    const div = document.createElement("div");
    div.className = `file-item ${video.id === activeVideoId ? 'active' : ''}`;
    div.dataset.id = video.id;
    
    // File location details displayed on list item as requested by user
    const displayPath = `C:\\Scoriant\\Surveillance\\Uploads\\${video.filename}`;
    
    // Status / Duration text
    const isProcessing = video.processingStatus && video.processingStatus !== "Completed successfully!";
    const statusText = isProcessing ? video.processingStatus : `Duration: ${video.durationLabel || video.metrics?.length || "unknown"}`;
    const statusClass = isProcessing ? "processing-status" : "";
    
    div.innerHTML = `
      <div class="thumbnail-container">
        <span class="suspicious-badge">Suspicious</span>
        <svg width="70" height="50" class="mock-thumb" viewBox="0 0 70 50">
          <rect width="100%" height="100%" fill="#0a0c16"/>
          <line x1="0" y1="0" x2="70" y2="50" stroke="#1d2139" stroke-width="1"/>
          <line x1="70" y1="0" x2="0" y2="50" stroke="#1d2139" stroke-width="1"/>
          <circle cx="35" cy="25" r="8" fill="none" stroke="#ef4444" stroke-width="2"/>
          <line x1="35" y1="12" x2="35" y2="38" stroke="#ef4444" stroke-width="1" stroke-dasharray="2"/>
          <line x1="20" y1="25" x2="50" y2="25" stroke="#ef4444" stroke-width="1" stroke-dasharray="2"/>
        </svg>
      </div>
      <div class="file-meta-col">
        <span class="file-title">${video.filename}</span>
        <span class="file-detail-row" style="color: var(--primary-accent); font-family: monospace; font-size: 9px; word-break: break-all;" title="${displayPath}">${displayPath}</span>
        <span class="file-detail-row" style="font-size: 11px; color: var(--text-muted); margin-top: 2px;">Starts at ${video.startsAt}</span>
        <span class="file-detail-row ${statusClass}" style="font-size: 11px; font-weight: 600; margin-top: 2px;">${statusText}</span>
      </div>
      <div class="file-actions-col">
        <button class="delete-file-btn" aria-label="Delete" title="Remove Video">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>
        </button>
        <label class="checkbox-container" onclick="event.stopPropagation();">
          <input type="checkbox" />
          <span class="checkbox-custom"></span>
        </label>
      </div>
    `;
    
    // Switch video on click (only if not processing)
    div.addEventListener("click", () => {
      if (isProcessing) return;
      loadVideo(video.id);
    });
    
    // Hook up delete file functionality
    const deleteBtn = div.querySelector(".delete-file-btn");
    deleteBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      deleteVideo(video.id);
    });
    
    dom.filesList.appendChild(div);
  });
}

function deleteVideo(videoId) {
  delete VIDEOS_DATABASE[videoId];
  
  const videos = Object.keys(VIDEOS_DATABASE);
  if (videos.length === 0) {
    activeVideoId = null;
    dom.realVideoElement.pause();
    dom.realVideoElement.removeAttribute("src");
    setupInitialStandbyState();
  } else {
    // If we deleted the active video, load another one
    if (activeVideoId === videoId) {
      activeVideoId = videos[0];
      loadVideo(activeVideoId);
    }
  }
  
  renderFilesList();
}

// ==========================================
// Dynamic Video Loading & Tab Management
// ==========================================
function loadVideo(videoId) {
  activeVideoId = videoId;
  const video = VIDEOS_DATABASE[videoId];
  if (!video) return;

  // Stop current video
  dom.realVideoElement.pause();
  isPlaying = false;
  currentTime = 0;
  selectedTagHUD = null;
  updatePlayStateUI();

  // Load actual source file blob url
  if (video.fileBlobUrl) {
    dom.realVideoElement.src = video.fileBlobUrl;
    dom.realVideoElement.load();
    dom.realVideoElement.playbackRate = playbackRate;
    dom.realVideoElement.controls = false;
  } else {
    dom.realVideoElement.src = "";
  }

  // Header Details
  dom.activeBreadcrumb.textContent = video.breadcrumb;
  dom.bannerStartTimestamp.textContent = video.bannerStart;
  
  // Set Integrity metrics
  dom.valVideoLength.textContent = video.metrics.length;
  dom.valDetectedLength.textContent = video.metrics.detected;
  dom.valMissingLength.textContent = video.metrics.missing;
  dom.valContentMissing.textContent = video.metrics.missingPct;
  dom.valSuspiciousCount.textContent = video.metrics.suspicious;
  
  // Timeline tracks time
  dom.trackStartTime.textContent = video.timelineStart;
  dom.trackEndTime.textContent = video.timelineEnd;

  // Load Tab specific view content
  loadTabContent();

  // Sidebar list focus
  document.querySelectorAll(".file-item").forEach(item => {
    item.classList.toggle("active", item.dataset.id === videoId);
  });
}

function loadTabContent() {
  const video = VIDEOS_DATABASE[activeVideoId];
  if (!video) {
    setupInitialStandbyState();
    return;
  }

  // Clear right column panel
  dom.chunksList.innerHTML = "";

  if (activeTab === "integrity") {
    // Toggle active summary header card
    dom.integritySummaryCard.classList.remove("hidden");
    dom.objectSummaryCard.classList.add("hidden");

    // Show Alert box and selections
    dom.suspiciousAlertBox.classList.remove("hidden");
    document.querySelector(".chunks-selection-row").classList.remove("hidden");
    
    dom.rightPanelTitle.textContent = "Missing Chunks";
    dom.suspiciousAlertBox.className = "alert-box-red";
    dom.alertBoxText.textContent = `${video.metrics.suspicious} suspicious time spans found.`;
    dom.selectAllChunksLabel.textContent = "Select All";
    
    // Add red glowing warnings
    video.chunks.forEach((chunk) => {
      const item = document.createElement("div");
      item.className = "chunk-item";
      item.innerHTML = `
        <div class="chunk-left-col">
          <label class="checkbox-container">
            <input type="checkbox" />
            <span class="checkbox-custom"></span>
          </label>
          <div class="chunk-details">
            <span class="chunk-timespan">${chunk.start} - ${chunk.end}</span>
            <span class="chunk-duration">${chunk.duration}</span>
          </div>
        </div>
        <div class="chunk-actions-col">
          <button class="view-chunk-btn" aria-label="Jump to timestamp">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>
          </button>
        </div>
      `;
      item.querySelector(".view-chunk-btn").addEventListener("click", (e) => {
        e.stopPropagation();
        jumpToSec(chunk.startSec);
      });
      dom.chunksList.appendChild(item);
    });

    renderTimelineTracks(video);
  } else {
    // Toggle active summary header card
    dom.integritySummaryCard.classList.add("hidden");
    dom.objectSummaryCard.classList.remove("hidden");

    // Hide standard Alert box and selections
    dom.suspiciousAlertBox.classList.add("hidden");
    document.querySelector(".chunks-selection-row").classList.add("hidden");
    
    // Render the premium "Media Tags" Component exactly like Image 1
    dom.rightPanelTitle.textContent = "Media Analytics";
    
    const mediaTagsContainer = document.createElement("div");
    mediaTagsContainer.className = "media-tags-container";
    
    // Media Tags Header + 3-column Grid
    mediaTagsContainer.innerHTML = `
      <div class="media-tags-header-row">
        <span class="media-tags-title">Media Tags</span>
        <label class="media-tags-select-all">
          <input type="checkbox" id="mediaTagsSelectAll" />
          <span class="checkbox-custom"></span>
          <span class="select-all-label">All (10)</span>
        </label>
      </div>
      
      <div class="media-tags-grid">
        <!-- 1. Detected Faces -->
        <div class="media-tag-card active" data-tag="faces">
          <div class="media-tag-icon-container">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"/><circle cx="12" cy="10" r="3"/><path d="M7 21v-2a4 4 0 0 1 8 0v2"/></svg>
          </div>
          <div class="media-tag-footer">
            <label class="checkbox-container" onclick="event.stopPropagation();">
              <input type="checkbox" checked />
              <span class="checkbox-custom"></span>
            </label>
            <span class="media-tag-label">Detected Faces</span>
            <span class="media-tag-count">7</span>
          </div>
        </div>

        <!-- 2. Known People -->
        <div class="media-tag-card" data-tag="people">
          <div class="media-tag-icon-container">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>
          </div>
          <div class="media-tag-footer">
            <label class="checkbox-container" onclick="event.stopPropagation();">
              <input type="checkbox" />
              <span class="checkbox-custom"></span>
            </label>
            <span class="media-tag-label">Known People</span>
            <span class="media-tag-count">5</span>
          </div>
        </div>

        <!-- 3. Flags / Logos -->
        <div class="media-tag-card" data-tag="flags">
          <div class="media-tag-icon-container">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/><line x1="4" y1="22" x2="4" y2="15"/></svg>
          </div>
          <div class="media-tag-footer">
            <label class="checkbox-container" onclick="event.stopPropagation();">
              <input type="checkbox" checked />
              <span class="checkbox-custom"></span>
            </label>
            <span class="media-tag-label">Flags / Logos</span>
            <span class="media-tag-count">4</span>
          </div>
        </div>

        <!-- 4. Weapons -->
        <div class="media-tag-card" data-tag="weapons">
          <div class="media-tag-icon-container">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><line x1="14.5" y1="9.5" x2="22" y2="2"/><line x1="18.5" y1="5.5" x2="20" y2="7"/><path d="M16 11.5L6 21.5l-4-4L12 7.5z"/></svg>
          </div>
          <div class="media-tag-footer">
            <label class="checkbox-container" onclick="event.stopPropagation();">
              <input type="checkbox" checked />
              <span class="checkbox-custom"></span>
            </label>
            <span class="media-tag-label">Weapons</span>
            <span class="media-tag-count">3</span>
          </div>
        </div>

        <!-- 5. Jewelry -->
        <div class="media-tag-card" data-tag="jewelry">
          <div class="media-tag-icon-container">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M6 3h12l4 6-10 13L2 9z"/><path d="M11 3 8 9l3 13 3-13-3-6z"/><path d="M2 9h20"/></svg>
          </div>
          <div class="media-tag-footer">
            <label class="checkbox-container" onclick="event.stopPropagation();">
              <input type="checkbox" />
              <span class="checkbox-custom"></span>
            </label>
            <span class="media-tag-label">Jewelry</span>
            <span class="media-tag-count">19</span>
          </div>
        </div>

        <!-- 6. Vehicles -->
        <div class="media-tag-card" data-tag="vehicles">
          <div class="media-tag-icon-container">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><rect x="1" y="3" width="15" height="13" rx="2" ry="2"/><polygon points="16 8 20 8 23 11 23 16 16 16 16 8"/><circle cx="5.5" cy="18.5" r="2.5"/><circle cx="18.5" cy="18.5" r="2.5"/></svg>
          </div>
          <div class="media-tag-footer">
            <label class="checkbox-container" onclick="event.stopPropagation();">
              <input type="checkbox" />
              <span class="checkbox-custom"></span>
            </label>
            <span class="media-tag-label">Vehicles</span>
            <span class="media-tag-count">238</span>
          </div>
        </div>

        <!-- 7. License Plate -->
        <div class="media-tag-card" data-tag="license">
          <div class="media-tag-icon-container">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="M7 10h2v4H7zm4 0h2v4h-2zm4 0h2v4h-2z"/></svg>
          </div>
          <div class="media-tag-footer">
            <label class="checkbox-container" onclick="event.stopPropagation();">
              <input type="checkbox" />
              <span class="checkbox-custom"></span>
            </label>
            <span class="media-tag-label">License Plate</span>
            <span class="media-tag-count">19</span>
          </div>
        </div>

        <!-- 8. Bikes -->
        <div class="media-tag-card" data-tag="bikes">
          <div class="media-tag-icon-container">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="5.5" cy="17.5" r="3.5"/><circle cx="18.5" cy="17.5" r="3.5"/><path d="M15 6H9.5L6 12h12.5z"/><path d="M12 6v6"/><path d="M12 12h3"/></svg>
          </div>
          <div class="media-tag-footer">
            <label class="checkbox-container" onclick="event.stopPropagation();">
              <input type="checkbox" />
              <span class="checkbox-custom"></span>
            </label>
            <span class="media-tag-label">Bikes</span>
            <span class="media-tag-count">20</span>
          </div>
        </div>

        <!-- 9. Intoxicants -->
        <div class="media-tag-card" data-tag="intoxicants">
          <div class="media-tag-icon-container">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22 22H2M6 2v5c0 3.3 2.7 6 6 6s6-2.7 6-6V2m-6 16v4"/><line x1="8" y1="2" x2="16" y2="2"/></svg>
          </div>
          <div class="media-tag-footer">
            <label class="checkbox-container" onclick="event.stopPropagation();">
              <input type="checkbox" checked />
              <span class="checkbox-custom"></span>
            </label>
            <span class="media-tag-label">Intoxicants</span>
            <span class="media-tag-count">8</span>
          </div>
        </div>

        <!-- 10. Warning Card -->
        <div class="media-tag-card" data-tag="warnings">
          <div class="media-tag-icon-container">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
          </div>
          <div class="media-tag-footer" style="justify-content: center;">
            <span class="media-tag-label" style="text-align: center;">Alerts</span>
          </div>
        </div>

        <!-- 11. Add Card (dashed border) -->
        <div class="media-tag-card dashed-card" id="addMediaTagBtn">
          <div class="plus-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>
          </div>
        </div>
      </div>
    `;
    
    dom.chunksList.appendChild(mediaTagsContainer);
    
    // Add grid tag interactivity
    document.querySelectorAll(".media-tag-card").forEach(card => {
      card.addEventListener("click", () => {
        document.querySelectorAll(".media-tag-card").forEach(c => c.classList.remove("active"));
        card.classList.add("active");
        selectedTagHUD = card.dataset.tag;
      });
    });

    renderObjectTimelineTracks(video);
  }

  updateTimeUI(video);
}

function renderTimelineTracks(video) {
  dom.timeJumpsTrack.innerHTML = "";
  dom.brightnessTrack.innerHTML = "";
  
  video.anomalies.timeJumps.forEach(block => {
    const el = document.createElement("div");
    el.className = "anomaly-block type-red";
    el.style.left = `${block.startPct}%`;
    el.style.width = `${block.widthPct}%`;
    dom.timeJumpsTrack.appendChild(el);
  });
  
  video.anomalies.brightnessSpikes.forEach(block => {
    const el = document.createElement("div");
    el.className = "anomaly-block type-blue";
    el.style.left = `${block.startPct}%`;
    el.style.width = `${block.widthPct}%`;
    dom.brightnessTrack.appendChild(el);
  });
}

function renderObjectTimelineTracks(video) {
  dom.timeJumpsTrack.innerHTML = "";
  dom.brightnessTrack.innerHTML = "";

  video.objects.forEach(obj => {
    const pct = (obj.sec / video.durationSec) * 100;
    const el = document.createElement("div");
    el.className = "anomaly-block type-red";
    el.style.left = `${Math.max(0, pct - 2)}%`;
    el.style.width = `4%`;
    dom.timeJumpsTrack.appendChild(el);
  });

  const faceSpans = [{left: 15, w: 10}, {left: 45, w: 5}, {left: 70, w: 15}];
  faceSpans.forEach(span => {
    const el = document.createElement("div");
    el.className = "anomaly-block type-blue";
    el.style.left = `${span.left}%`;
    el.style.width = `${span.w}%`;
    dom.brightnessTrack.appendChild(el);
  });
}

// ==========================================
// Standalone Local Pipeline Simulation
// ==========================================
function handleVideoUpload(file) {
  const fileId = "video_" + Date.now();
  const filename = file.name;

  VIDEOS_DATABASE[fileId] = {
    id: fileId,
    filename: filename,
    breadcrumb: `Uploading / ${filename}`,
    startsAt: formatDate(new Date()),
    durationSec: 0,
    bannerStart: formatDate(new Date()),
    timelineStart: "00:00:00",
    timelineEnd: "00:00:00",
    timelineStartSec: 0,
    timelineEndSec: 0,
    fileBlobUrl: URL.createObjectURL(file),
    sourceFile: file,
    processingStatus: "Initializing...",
    durationLabel: "Loading...",
    metrics: { length: "Loading...", detected: "-", missing: "-", missingPct: "-", suspicious: 0 },
    chunks: [],
    anomalies: { timeJumps: [], brightnessSpikes: [] },
    objects: [],
    hudLabel: ""
  };

  renderFilesList();
  loadVideo(fileId);
  updateFileStatusUI(fileId, "Initializing...");

  // Run simulated locally
  setTimeout(() => {
    runClientSimulationPipeline(fileId, file);
  }, 300);
}

function updateFileStatusUI(fileId, status) {
  const video = VIDEOS_DATABASE[fileId];
  if (!video) return;
  
  video.processingStatus = status;
  renderFilesList();
  
  document.querySelectorAll(".file-item").forEach(item => {
    item.classList.toggle("active", item.dataset.id === activeVideoId);
  });
}

function runClientSimulationPipeline(fileId, file) {
  const logs = [
    "Analyzing video streams...",
    "Sampling CCTV camera keys...",
    "Running YOLOv8 model layers...",
    "Scanning Haar Face Cascades...",
    "Calculating Laplacians (Integrity)...",
    "Completed successfully!"
  ];

  let step = 0;
  const interval = setInterval(() => {
    if (step < logs.length) {
      updateFileStatusUI(fileId, logs[step]);
      step++;
    } else {
      clearInterval(interval);
      
      // Load and finalize
      let duration = VIDEOS_DATABASE[fileId].durationSec;
      const tempVideo = document.createElement("video");
      tempVideo.src = VIDEOS_DATABASE[fileId].fileBlobUrl;
      tempVideo.addEventListener("loadedmetadata", () => {
        duration = Math.round(tempVideo.duration) || duration;
        finalizeSimulation(fileId, duration);
      });
      tempVideo.load();
    }
  }, 900);
}

function finalizeSimulation(fileId, durationSec) {
  const video = VIDEOS_DATABASE[fileId];
  if (!video) return;

  video.processingStatus = "Completed successfully!";
  video.breadcrumb = `Active Stream / ${video.filename}`;
  video.durationSec = durationSec;
  video.durationLabel = formatSec(durationSec);
  video.timelineEnd = formatSec(durationSec);
  video.metrics.length = formatSec(durationSec);
  video.metrics.detected = "Event analysis ready";
  video.metrics.missing = "-";
  video.metrics.missingPct = "-";
  video.metrics.suspicious = 0;
  video.anomalies = { timeJumps: [], brightnessSpikes: [] };
  
  renderFilesList();
  loadVideo(fileId);
}

// ==========================================
// Canvas HUD drawing loop
// ==========================================
function startCanvasLoop() {
  const fps = 30;
  const interval = 1000 / fps;
  let lastTime = performance.now();

  function loop(now) {
    animationFrameId = requestAnimationFrame(loop);
    
    const delta = now - lastTime;
    if (delta >= interval) {
      lastTime = now - (delta % interval);
      
      const video = VIDEOS_DATABASE[activeVideoId];
      
      if (isPlaying && video) {
        currentTime += (playbackRate * (delta / 1000));
        if (currentTime >= video.durationSec) {
          currentTime = 0;
          if (dom.realVideoElement.src) {
            dom.realVideoElement.currentTime = 0;
          }
        }
        updateTimeUI(video);
      }
      
      drawFrame(video);
    }
  }
  
  animationFrameId = requestAnimationFrame(loop);
}

function drawFrame(video) {
  const width = dom.canvas.width;
  const height = dom.canvas.height;
  
  // Clear
  ctx.fillStyle = "#030408";
  ctx.fillRect(0, 0, width, height);
  
  // Draw Background grid
  drawSurveillanceBackground(width, height);
  
  if (!video) {
    drawStandbyScreen(width, height);
    return;
  }
  
  const pct = (currentTime / video.durationSec) * 100;
  const isBlackout = checkIfTimeInBlackout(video, pct);
  
  if (isBlackout) {
    drawSignalLossScreen(width, height);
    return;
  }
  
  if (dom.realVideoElement.src) {
    // Draw the actual HTML5 video frame onto canvas in real-time!
    try {
      ctx.drawImage(dom.realVideoElement, 0, 0, width, height);
    } catch (e) {
      // Vignette fallback
      drawRoyalOperaHouseScene(width, height);
    }
  } else {
    // Draw procedurally the highly advanced Royal Opera House columns and crowd scene from Image 3
    drawRoyalOperaHouseScene(width, height);
  }
  
  // Custom HUD Overlays
  drawTrackingHUDOverlays(width, height, video);
}

function drawStandbyScreen(width, height) {
  ctx.strokeStyle = "rgba(99, 102, 241, 0.15)";
  ctx.lineWidth = 1;
  ctx.strokeRect(40, 40, width - 80, height - 80);
  
  ctx.fillStyle = "var(--text-muted)";
  ctx.font = "bold 16px monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("SYSTEM STANDBY", width / 2, height / 2 - 20);
  
  ctx.fillStyle = "var(--primary-accent)";
  ctx.font = "11px monospace";
  ctx.fillText("NO SURVEILLANCE FEED ACTIVE", width / 2, height / 2 + 10);
  ctx.fillText("CLICK [+] BUTTON TO INITIALIZE VIDEO STREAM", width / 2, height / 2 + 30);
  
  const radarRadius = 60;
  const radarX = width / 2;
  const radarY = height / 2 - 120;
  
  ctx.strokeStyle = "rgba(99, 102, 241, 0.25)";
  ctx.beginPath();
  ctx.arc(radarX, radarY, radarRadius, 0, Math.PI * 2);
  ctx.stroke();
  
  const sweepAngle = (performance.now() / 600) % (Math.PI * 2);
  ctx.strokeStyle = "var(--primary-accent)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(radarX, radarY);
  ctx.lineTo(radarX + Math.cos(sweepAngle) * radarRadius, radarY + Math.sin(sweepAngle) * radarRadius);
  ctx.stroke();
  ctx.lineWidth = 1;
}

function drawSignalLossScreen(width, height) {
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, width, height);
  
  ctx.fillStyle = "rgba(255, 255, 255, 0.15)";
  for (let i = 0; i < 400; i++) {
    const x = Math.random() * width;
    const y = Math.random() * height;
    const size = Math.random() * 2 + 1;
    ctx.fillRect(x, y, size, size);
  }
  
  ctx.strokeStyle = "rgba(255, 51, 75, 0.2)";
  ctx.lineWidth = 1;
  for (let i = 0; i < 4; i++) {
    const y = Math.random() * height;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }
  
  ctx.fillStyle = "var(--danger-accent)";
  ctx.font = "bold 20px monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.shadowColor = "var(--danger-glow)";
  ctx.shadowBlur = 12;
  ctx.fillText("! SIGNAL LOST !", width / 2, height / 2 - 20);
  
  ctx.font = "11px monospace";
  ctx.fillText("INTEGRITY BLACKOUT DETECTED", width / 2, height / 2 + 10);
  ctx.shadowBlur = 0;
}

function drawSurveillanceBackground(width, height) {
  ctx.strokeStyle = "rgba(255, 255, 255, 0.03)";
  ctx.lineWidth = 1;
  for (let x = 40; x < width; x += 40) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
  for (let y = 40; y < height; y += 40) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }
  
  const grad = ctx.createRadialGradient(width/2, height/2, width/4, width/2, height/2, width*0.7);
  grad.addColorStop(0, "rgba(9, 10, 20, 0)");
  grad.addColorStop(1, "rgba(3, 4, 8, 0.8)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);
}

// Procedural rendering of the Royal Opera House crowd tracking scene (Image 3)
function drawRoyalOperaHouseScene(width, height) {
  // 1. Draw Architectural Wall background (Slate Light Grey Facade)
  ctx.fillStyle = "#2d2d3a"; 
  ctx.fillRect(0, 0, width, height);

  // 2. Draw Floor
  ctx.fillStyle = "#1b1b22";
  ctx.fillRect(0, height - 120, width, 120);

  // 3. Draw Columns & Arches
  ctx.fillStyle = "#3e3e4f";
  ctx.strokeStyle = "#4e4e62";
  ctx.lineWidth = 2;

  // Left pillars
  const pillarWidth = 24;
  for (let i = 0; i < 4; i++) {
    const x = 10 + i * 40;
    ctx.fillRect(x, 0, pillarWidth, height - 120);
    ctx.strokeRect(x, 0, pillarWidth, height - 120);
    
    // Draw red decorative bows on pillars from Image 3
    ctx.fillStyle = "#dc2626";
    ctx.fillRect(x + 2, height / 2 - 20, pillarWidth - 4, 10);
    ctx.fillRect(x + 10, height / 2 - 35, 4, 40);
    ctx.fillStyle = "#3e3e4f"; 
  }

  // Right boundary pillars
  for (let i = 0; i < 3; i++) {
    const x = width - 40 - i * 40;
    ctx.fillRect(x, 0, pillarWidth, height - 120);
    ctx.strokeRect(x, 0, pillarWidth, height - 120);
  }

  // Center arch structures on the ceiling
  ctx.strokeStyle = "#4e4e62";
  ctx.beginPath();
  for (let i = 0; i < 6; i++) {
    const cx = width / 2 - 100 + i * 40;
    ctx.arc(cx, 40, 30, Math.PI, 0);
  }
  ctx.stroke();

  // 4. Draw Royal Opera House Wall text
  // Red Shield Crest Emblem
  ctx.fillStyle = "#a81c2e";
  ctx.beginPath();
  ctx.arc(width / 2, 95, 18, 0, Math.PI * 2);
  ctx.fill();
  
  // Royal Crest details (Gold/Yellow star center)
  ctx.fillStyle = "#facc15";
  ctx.beginPath();
  ctx.arc(width / 2, 95, 5, 0, Math.PI * 2);
  ctx.fill();

  // Typography details
  ctx.fillStyle = "#f3f4f6";
  ctx.font = "bold 13px Georgia, serif";
  ctx.textAlign = "center";
  ctx.fillText("ROYAL", width / 2, 130);
  ctx.fillText("OPERA", width / 2, 148);
  ctx.fillText("HOUSE", width / 2, 166);

  // Welcome Sign
  ctx.fillStyle = "#9ca3af";
  ctx.font = "500 8px monospace";
  ctx.fillText("WELCOME", width / 2, 185);

  // 5. Draw Pedestrians silhouettes (walking crowd)
  drawPedestrianSilhouette(125, height - 150, 22, 60, "#ea580c"); // Woman on left (orange coat)
  drawPedestrianSilhouette(195, height - 165, 24, 75, "#1e293b"); // Ginger man (black coat)
  drawPedestrianSilhouette(290, height - 155, 22, 65, "#3b82f6"); // Center boy (blue hoodie)
  drawPedestrianSilhouette(340, height - 145, 18, 55, "#475569"); // Man behind center
  drawPedestrianSilhouette(365, height - 140, 16, 50, "#334155"); // Man behind right
  drawPedestrianSilhouette(425, height - 140, 18, 52, "#1e293b"); // Woman on right

  // 6. Draw AI Bounding Boxes exactly matching Image 3!
  // Unless user clicked another active media tag, draw standard tracking boxes
  if (!selectedTagHUD) {
    // Person-1: Woman on left - Blue
    drawHUDBox(110, height - 160, 32, 75, "Person-1", "var(--primary-accent)", "var(--primary-glow)");

    // Person-1: Ginger man - Blue
    drawHUDBox(180, height - 175, 34, 90, "Person-1", "var(--primary-accent)", "var(--primary-glow)");

    // Person-1: Boy center - Blue
    drawHUDBox(276, height - 165, 30, 80, "Person-1", "var(--primary-accent)", "var(--primary-glow)");

    // Person-2: Behind boy - Blue
    drawHUDBox(330, height - 150, 22, 65, "Person-2", "var(--primary-accent)", "var(--primary-glow)");

    // Person-3: Farther behind boy - Blue
    drawHUDBox(355, height - 145, 22, 60, "Person-3", "var(--primary-accent)", "var(--primary-glow)");

    // Satchel: Woman on right shoulder bag - Yellow
    drawHUDBox(412, height - 130, 25, 45, "Satchel", "#eab308", "rgba(234, 179, 8, 0.4)");
  } else {
    // Dynamically draw target bounding boxes only for the clicked media tag!
    drawHUDForActiveTag(width, height);
  }
}

function drawPedestrianSilhouette(x, y, w, h, color) {
  ctx.fillStyle = color;
  // Head
  ctx.beginPath();
  ctx.arc(x, y - h + 10, 8, 0, Math.PI * 2);
  ctx.fill();
  
  // Body (Coat)
  ctx.beginPath();
  ctx.moveTo(x - w/2, y);
  ctx.lineTo(x - w/4, y - h + 18);
  ctx.lineTo(x + w/4, y - h + 18);
  ctx.lineTo(x + w/2, y);
  ctx.closePath();
  ctx.fill();
}

function drawHUDBox(x, y, w, h, label, strokeColor, shadowColor) {
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 1.5;
  ctx.shadowColor = shadowColor;
  ctx.shadowBlur = 6;
  ctx.strokeRect(x, y, w, h);
  
  // Label background
  ctx.shadowBlur = 0;
  ctx.fillStyle = strokeColor;
  ctx.fillRect(x, y - 12, w + 12, 12);
  
  // Label Text
  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 8px monospace";
  ctx.textAlign = "left";
  ctx.fillText(label, x + 3, y - 3);
}

function drawHUDForActiveTag(width, height) {
  // Highlights corresponding custom frames depending on selected media tag!
  if (selectedTagHUD === "faces") {
    drawHUDBox(118, height - 158, 16, 20, "Face Match", "var(--primary-accent)", "var(--primary-glow)");
    drawHUDBox(188, height - 173, 18, 22, "Face Match", "var(--primary-accent)", "var(--primary-glow)");
    drawHUDBox(282, height - 163, 16, 20, "Face Match", "var(--primary-accent)", "var(--primary-glow)");
  } else if (selectedTagHUD === "people") {
    drawHUDBox(110, height - 160, 32, 75, "Known Person", "var(--primary-accent)", "var(--primary-glow)");
    drawHUDBox(180, height - 175, 34, 90, "Known Person", "var(--primary-accent)", "var(--primary-glow)");
  } else if (selectedTagHUD === "weapons") {
    drawHUDBox(276, height - 165, 30, 80, "Weapon Flag", "var(--danger-accent)", "var(--danger-glow)");
  } else if (selectedTagHUD === "vehicles") {
    drawHUDBox(width / 2 - 40, height / 2 - 40, 80, 80, "Search: No Vehicle", "var(--primary-accent)", "var(--primary-glow)");
  } else if (selectedTagHUD === "flags") {
    drawHUDBox(width / 2 - 40, 70, 80, 105, "Brand Logo", "var(--primary-accent)", "var(--primary-glow)");
  } else if (selectedTagHUD === "jewelry") {
    drawHUDBox(120, height - 120, 10, 10, "Target target", "var(--primary-accent)", "var(--primary-glow)");
  } else if (selectedTagHUD === "license") {
    drawHUDBox(width / 2 - 20, 130, 40, 40, "Plate Match", "var(--primary-accent)", "var(--primary-glow)");
  } else if (selectedTagHUD === "bikes") {
    drawHUDBox(width / 2 - 40, height / 2 - 40, 80, 80, "Search: No Bicycle", "var(--primary-accent)", "var(--primary-glow)");
  } else if (selectedTagHUD === "intoxicants") {
    drawHUDBox(412, height - 130, 25, 45, "Intoxicant", "var(--danger-accent)", "var(--danger-glow)");
  } else if (selectedTagHUD === "warnings") {
    drawHUDBox(276, height - 165, 30, 80, "CRITICAL WARNING", "var(--danger-accent)", "var(--danger-glow)");
  }
}

function drawTrackingHUDOverlays(width, height, video) {
  drawCrosshairs(width, height);
  drawHUDText(width, height, video);
  
  // Live Scanline overlay
  ctx.fillStyle = "rgba(255, 255, 255, 0.02)";
  ctx.fillRect(0, 0, width, height);
}

function drawCrosshairs(width, height) {
  ctx.strokeStyle = "rgba(255, 255, 255, 0.15)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(width / 2 - 15, height / 2);
  ctx.lineTo(width / 2 + 15, height / 2);
  ctx.moveTo(width / 2, height / 2 - 15);
  ctx.lineTo(width / 2, height / 2 + 15);
  ctx.stroke();
}

function drawHUDText(width, height, video) {
  ctx.fillStyle = "rgba(255, 255, 255, 0.65)";
  ctx.font = "9px monospace";
  ctx.textAlign = "left";
  
  ctx.fillText("CAM_01 // STRIKE_ROOM", 20, height - 50);
  ctx.fillText(`FPS: 30.00 // CODEC: H.264`, 20, height - 35);
  
  const startSec = video.timelineStartSec || 0;
  const currentAbsoluteSec = startSec + currentTime;
  const timeStr = formatAbsoluteTime(currentAbsoluteSec);
  
  ctx.textAlign = "right";
  ctx.fillText(`TIME: ${timeStr}`, width - 20, height - 50);
  ctx.fillText("DEC: 94.8% // THREAT: CRITICAL", width - 20, height - 35);
}

// ==========================================
// Utility functions
// ==========================================
function togglePlay() {
  const video = VIDEOS_DATABASE[activeVideoId];
  if (!video) return;

  isPlaying = !isPlaying;
  if (dom.realVideoElement.src) {
    if (isPlaying) {
      dom.realVideoElement.play();
    } else {
      dom.realVideoElement.pause();
    }
  }
  updatePlayStateUI();
}

function updatePlayStateUI() {
  if (isPlaying) {
    dom.playIcon.classList.add("hidden");
    dom.pauseIcon.classList.remove("hidden");
    dom.playbackStatusText.textContent = `Playing at ${playbackRate}x`;
    if (dom.playerControls) dom.playerControls.classList.remove("visible");
  } else {
    dom.playIcon.classList.remove("hidden");
    dom.pauseIcon.classList.add("hidden");
    dom.playbackStatusText.textContent = "Paused";
    if (dom.playerControls) dom.playerControls.classList.add("visible");
  }
}

function updateTimeUI(video) {
  const currentFmt = formatSec(currentTime);
  const totalFmt = formatSec(video.durationSec);
  dom.timeCounter.textContent = `${currentFmt} / ${totalFmt}`;
  
  const pct = (currentTime / video.durationSec) * 100;
  dom.scrubber.value = pct;
  dom.scrubProgressBar.style.width = `${pct}%`;
  if (dom.timelinePlayhead) {
    dom.timelinePlayhead.style.left = `${pct}%`;
  }
  
  const isBlackout = checkIfTimeInBlackout(video, pct);
  if (isBlackout) {
    dom.hudStatus.textContent = "STATUS: SIGNAL LOSS";
    dom.hudStatus.style.color = "var(--danger-accent)";
    dom.hudStatus.parentElement.style.borderColor = "rgba(255, 51, 75, 0.4)";
  } else {
    const threatPresent = activeTab === "objects" && (selectedTagHUD === "weapons" || selectedTagHUD === "intoxicants" || video.objects.some(obj => Math.abs(currentTime - obj.sec) < 1.5));
    if (threatPresent) {
      dom.hudStatus.textContent = "STATUS: THREAT FLAG";
      dom.hudStatus.style.color = "var(--danger-accent)";
      dom.hudStatus.parentElement.style.borderColor = "rgba(255, 51, 75, 0.4)";
    } else {
  dom.hudStatus.textContent = "STATUS: SECURE";
  dom.hudStatus.style.color = "#22c55e";
  dom.hudStatus.parentElement.style.borderColor = "rgba(34, 197, 94, 0.3)";
    }
  }
}

function checkIfTimeInBlackout(video, pct) {
  return (video.anomalies?.timeJumps || []).some(block => {
    return pct >= block.startPct && pct <= (block.startPct + block.widthPct);
  });
}

function jumpToSec(seconds) {
  const video = VIDEOS_DATABASE[activeVideoId];
  if (!video) return;
  
  currentTime = Math.min(seconds, video.durationSec);
  if (dom.realVideoElement.src) {
    dom.realVideoElement.currentTime = currentTime;
    dom.realVideoElement.play();
  }
  isPlaying = true;
  updatePlayStateUI();
  updateTimeUI(video);
}

function formatSec(seconds) {
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${mins}:${secs < 10 ? '0' : ''}${secs}`;
}

function formatAbsoluteTime(totalSeconds) {
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = Math.floor(totalSeconds % 60);
  const pad = (num) => String(num).padStart(2, "0");
  return `${pad(hours)}:${pad(minutes)}:${pad(seconds)}`;
}

function formatDate(date) {
  const pad = (num) => String(num).padStart(2, "0");
  return `${pad(date.getDate())}/${pad(date.getMonth()+1)}/${String(date.getFullYear()).substring(2)}, ${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

async function analyzeEventsForCurrentVideo() {
  const video = VIDEOS_DATABASE[activeVideoId];
  if (!video || !video.sourceFile) {
    alert("Please upload a video first.");
    return;
  }

  dom.analyzeEventsBtn.disabled = true;
  dom.analysisProgress.hidden = false;
  dom.analysisProgress.textContent = "Analyzing video...";
  updateAnalysisProgressUI(0, "Starting analysis");
  dom.eventSummary.textContent = "Working through the video in the background...";
  dom.eventList.innerHTML = `<div class="event-empty event-loading">Scanning the full video. This may take a moment on long footage.</div>`;

  const formData = new FormData();
  formData.append("video", video.sourceFile, video.filename);

  try {
    const response = await fetch("/analyze-events", {
      method: "POST",
      body: formData,
      credentials: "same-origin"
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Analysis failed");

    await pollAnalysis(payload.video_id, video);
  } catch (error) {
    dom.eventSummary.textContent = error.message;
    dom.analysisProgress.hidden = true;
    dom.analyzeEventsBtn.disabled = false;
    alert(error.message);
  }
}

async function pollAnalysis(videoId, video) {
  const start = Date.now();
  while (Date.now() - start < 1000 * 60 * 60 * 3) {
    const response = await fetch(`/analysis/${videoId}`, { credentials: "same-origin" });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Unable to fetch analysis");

    dom.analysisProgress.textContent = payload.last_message || "Analyzing video...";
    const progressInfo = computeAnalysisProgress(payload.progress || [], payload.last_message || "");
    updateAnalysisProgressUI(progressInfo.percent, progressInfo.label);
    if (payload.status === "completed") {
      const events = payload.result?.events || payload.events || [];
      video.analysisResult = payload.result || payload;
      currentAnalysisEvents = events;
      renderAnalysisEvents(events, video);
      dom.analysisProgress.hidden = true;
      updateAnalysisProgressUI(100, "Analysis complete");
      dom.analyzeEventsBtn.disabled = false;
      return;
    }
    if (payload.status === "error") {
      throw new Error(payload.error || payload.last_message || "Analysis failed");
    }
    await new Promise((resolve) => setTimeout(resolve, 2500));
  }
  throw new Error("Analysis timed out.");
}

function computeAnalysisProgress(progressMessages, lastMessage) {
  const stages = [
    { match: "Loading event analysis model", percent: 5, label: "Loading detection model" },
    { match: "Beginning frame processing", percent: 10, label: "Processing video frames" },
    { match: "Processed frame", percent: 40, label: "Running person detection and tracking" },
    { match: "clip", percent: 70, label: "Building event clips" },
    { match: "description", percent: 85, label: "Generating event descriptions" },
    { match: "Analysis complete", percent: 100, label: "Analysis complete" }
  ];
  const source = [...progressMessages.slice(-5), lastMessage].join(" ");
  for (const stage of stages) {
    if (source.includes(stage.match)) {
      return { percent: stage.percent, label: stage.label };
    }
  }
  return { percent: progressMessages.length ? 20 : 0, label: lastMessage || "Waiting for analysis" };
}

function updateAnalysisProgressUI(percent, label) {
  if (dom.analysisProgressFill) {
    dom.analysisProgressFill.style.width = `${Math.max(0, Math.min(100, percent))}%`;
  }
  if (dom.analysisProgressText) {
    dom.analysisProgressText.textContent = label;
  }
}

function renderAnalysisEvents(events, video) {
  // Extract individual people from all event person_ids and video persons
  const rawPeople = video?.analysisResult?.persons || [];
  const extractedPeopleMap = new Map();

  const addIndividualPeople = (personIdVal, startTime, endTime) => {
    if (!personIdVal) return;
    const strVal = String(personIdVal);
    const matches = strVal.match(/\d+/g);
    if (matches && matches.length > 0) {
      matches.forEach((numStr) => {
        const id = parseInt(numStr, 10);
        if (!extractedPeopleMap.has(id)) {
          extractedPeopleMap.set(id, {
            person_id: id,
            label: `Person ${id}`,
            start_time: startTime || "--:--:--",
            end_time: endTime || "--:--:--",
          });
        } else {
          const existing = extractedPeopleMap.get(id);
          if (endTime && endTime !== "--:--:--") {
            existing.end_time = endTime;
          }
        }
      });
    }
  };

  rawPeople.forEach((p) => {
    addIndividualPeople(p.person_id, p.start_time, p.end_time);
  });

  events.forEach((event) => {
    addIndividualPeople(event.person_id, event.start_time, event.end_time);
  });

  const people = Array.from(extractedPeopleMap.values());
  people.sort((a, b) => a.person_id - b.person_id);

  renderPeopleList(people);

  if (!events.length) {
    dom.eventList.innerHTML = `<div class="event-empty">No notable events were detected in this video.</div>`;
    dom.eventSummary.textContent = "Analysis complete. No incidents found.";
    renderAnalysisSummary([], people);
    return;
  }

  // Filter events: match focused person alias/label with any involved subject alias/label
  const selectedAlias = selectedPersonId ? (personAliases[selectedPersonId] || `Person ${selectedPersonId}`) : null;
  const filteredEvents = selectedAlias
    ? events.filter((event) => {
        if (!event.person_id) return false;
        const strVal = String(event.person_id);
        const matches = strVal.match(/\d+/g) || [];
        return matches.some((numStr) => {
          const id = parseInt(numStr, 10);
          const alias = personAliases[id] || `Person ${id}`;
          return alias.toLowerCase() === selectedAlias.toLowerCase();
        });
      })
    : events;

  dom.eventSummary.textContent = selectedPersonId
    ? `Focused on ${personAliases[selectedPersonId] || `Person ${selectedPersonId}`}.`
    : `Analysis complete. ${events.length} notable event${events.length === 1 ? "" : "s"} detected.`;
  dom.eventList.innerHTML = "";

  filteredEvents.forEach((event) => {
    const item = document.createElement("div");
    const severityClass = event.event === "Physical Altercation" ? "event-physical-altercation" : event.event === "Running Activity" ? "event-running-activity" : event.event === "Crowd Formation" ? "event-crowd-formation" : "";
    item.className = `event-item ${severityClass}`;
    item.dataset.eventIndex = String(currentAnalysisEvents.indexOf(event));
    const title = event.event || "Event";
    const time = event.start_time || "--:--:--";
    const description = applyPersonAliasesToText(event.description || "A surveillance incident was detected.");
    const duration = event.duration ? `${event.duration} seconds` : `${event.start_time || ""} - ${event.end_time || ""}`;
    const pillClass = `event-pill ${event.event === "Crowd Formation" ? "pill-warm" : (event.event === "Running Activity" || event.event === "Physical Altercation") ? "pill-danger" : "pill-cool"}`;
    
    const isPerson = !!event.person_id;
    let subjectsHtml = '';
    
    if (isPerson) {
      const strVal = String(event.person_id);
      const matches = strVal.match(/\d+/g) || [];
      if (matches.length > 0) {
        subjectsHtml = `
          <div class="event-subjects-detail" style="display: flex; flex-direction: column; gap: 6px;">
            <span class="subjects-label" style="font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted);">Involved Subjects:</span>
            <div style="display: flex; flex-wrap: wrap; gap: 6px;">
              ${matches.map(numStr => {
                const id = parseInt(numStr, 10);
                const alias = personAliases[id] || `Person ${id}`;
                return `
                  <span class="subject-badge-chip" data-person-id="${id}" style="cursor: pointer; display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; background: var(--primary-bg-tint); border: 1px solid var(--panel-border); border-radius: 999px; font-size: 11px; font-weight: 600; color: var(--text-main); transition: all 0.2s;">
                    <span class="avatar-dot" style="width: 6px; height: 6px; background: var(--primary-accent); border-radius: 50%; display: inline-block;"></span>
                    ${alias}
                  </span>
                `;
              }).join("")}
            </div>
          </div>
        `;
      }
    } else {
      subjectsHtml = `
        <div class="event-subjects-detail" style="display: flex; flex-direction: column; gap: 6px;">
          <span class="subjects-label" style="font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted);">Involved Subjects:</span>
          <div style="display: flex; flex-wrap: wrap; gap: 6px;">
            <span class="subject-badge-chip" style="display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; background: rgba(6, 182, 212, 0.1); border: 1px solid rgba(6, 182, 212, 0.2); border-radius: 999px; font-size: 11px; font-weight: 600; color: var(--info-accent);">
              Crowd / Area Event
            </span>
          </div>
        </div>
      `;
    }

    item.innerHTML = `
      <div class="event-header-row" style="cursor: pointer; display: flex; justify-content: space-between; align-items: center; width: 100%;">
        <div class="event-topline" style="margin: 0; display: flex; align-items: center; gap: 8px;">
          <div class="${pillClass}">${title}</div>
          <div class="event-time">${time}</div>
        </div>
        <div class="event-chevron" style="transition: transform 0.25s ease; color: var(--text-muted); display: flex; align-items: center; justify-content: center;">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="m6 9 6 6 6-6"/></svg>
        </div>
      </div>
      <div class="event-details-collapsible collapsed" style="max-height: 0; overflow: hidden; transition: max-height 0.25s ease-out;">
        <div class="event-expanded-card" style="margin-top: 12px; padding: 12px; border-radius: 10px; background: rgba(0, 0, 0, 0.2); border: 1px solid var(--panel-border); display: flex; flex-direction: column; gap: 10px;">
          ${subjectsHtml}
          <div class="event-description" style="font-size: 11.5px; opacity: 0.9; line-height: 1.5; color: var(--text-main); padding: 10px 12px; background: rgba(0,0,0,0.15); border-left: 3px solid var(--primary-accent); border-radius: 4px 8px 8px 4px; margin: 2px 0;">
            ${description}
          </div>
          <div class="event-meta-row" style="margin: 0; border: none; padding: 0; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;">
            <div style="display: flex; gap: 10px; font-size: 11px; color: var(--text-muted);">
              <span>Duration: <strong>${duration}</strong></span>
              ${event.confidence ? `<span>Confidence: <strong>${(event.confidence * 100).toFixed(0)}%</strong></span>` : ""}
            </div>
            <div style="display: flex; gap: 6px;">
              <button class="event-play-btn" style="background: var(--primary-accent); color: #fff; border: none; border-radius: 6px; padding: 5px 10px; font-size: 10px; font-weight: 700; cursor: pointer; display: flex; align-items: center; gap: 4px; transition: all 0.2s;">
                <svg width="10" height="10" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>
                Play
              </button>
              <button class="event-zoom-btn" style="background: transparent; color: var(--text-main); border: 1px solid var(--panel-border); border-radius: 6px; padding: 5px 10px; font-size: 10px; font-weight: 700; cursor: pointer; display: flex; align-items: center; gap: 4px; transition: all 0.2s;">
                <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg>
                Maximize
              </button>
            </div>
          </div>
        </div>
      </div>
    `;

    const collapsible = item.querySelector(".event-details-collapsible");
    const chevron = item.querySelector(".event-chevron");
    
    item.addEventListener("click", (e) => {
      // Ignore click inside if they are clicking action buttons/chips
      if (e.target.closest("button") || e.target.closest(".subject-badge-chip") || e.target.closest("input")) return;
      
      const isCollapsed = collapsible.classList.contains("collapsed");
      
      // Close all other event items first to prevent visual clutter
      document.querySelectorAll(".event-item").forEach(otherItem => {
        if (otherItem !== item) {
          const otherCollapsible = otherItem.querySelector(".event-details-collapsible");
          const otherChevron = otherItem.querySelector(".event-chevron");
          if (otherCollapsible && !otherCollapsible.classList.contains("collapsed")) {
            otherCollapsible.classList.add("collapsed");
            otherCollapsible.style.maxHeight = "0";
            if (otherChevron) otherChevron.style.transform = "rotate(0deg)";
          }
        }
      });

      if (isCollapsed) {
        collapsible.classList.remove("collapsed");
        collapsible.style.maxHeight = collapsible.scrollHeight + 100 + "px";
        if (chevron) chevron.style.transform = "rotate(180deg)";
        openEventModal(event);
      } else {
        collapsible.classList.add("collapsed");
        collapsible.style.maxHeight = "0";
        if (chevron) chevron.style.transform = "rotate(0deg)";
        closeEventModal();
      }
    });

    const playBtn = item.querySelector(".event-play-btn");
    const zoomBtn = item.querySelector(".event-zoom-btn");
    
    if (playBtn) {
      playBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        openEventModal(event);
      });
    }
    
    if (zoomBtn) {
      zoomBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        dom.realVideoElement.pause();
        isPlaying = false;
        updatePlayStateUI();

        document.getElementById("maxModalTitle").textContent = event.event || "Event";
        document.getElementById("maxModalTime").textContent = `Time: ${event.start_time || "--:--:--"} to ${event.end_time || "--:--:--"}`;
        document.getElementById("maxModalDuration").textContent = event.duration ? `Duration: ${event.duration} seconds` : event.people_count ? `Peak crowd: ${event.people_count} people` : "";
        document.getElementById("maxModalDescription").textContent = applyPersonAliasesToText(event.description || "A surveillance incident was detected.");
        
        const maxVideo = document.getElementById("maxModalVideo");
        maxVideo.src = event.clip_path || "";
        maxVideo.load();
        
        populatePopupAnalysisSummary();
        document.getElementById("maximizeModal").classList.remove("hidden");
      });
    }

    const chips = item.querySelectorAll(".subject-badge-chip[data-person-id]");
    chips.forEach(chip => {
      chip.addEventListener("click", (e) => {
        e.stopPropagation();
        const pId = parseInt(chip.dataset.personId, 10);
        if (selectedPersonId === pId) {
          selectedPersonId = null;
        } else {
          selectedPersonId = pId;
        }
        const sidebarChips = document.querySelectorAll(".person-chip");
        sidebarChips.forEach(sc => {
          const scId = parseInt(sc.dataset.personId, 10);
          if (scId === selectedPersonId) {
            sc.classList.add("active");
          } else {
            sc.classList.remove("active");
          }
        });
        renderAnalysisEvents(currentAnalysisEvents, VIDEOS_DATABASE[activeVideoId]);
      });
    });

    dom.eventList.appendChild(item);
  });

  renderAnalysisSummary(events, people);
}

function applyPersonAliasesToText(text) {
  let output = text;
  Object.entries(personAliases).forEach(([personId, alias]) => {
    const aliasLabel = alias || `Person ${personId}`;
    const regex = new RegExp(`\\bPerson\\s+${personId}\\b`, "gi");
    output = output.replace(regex, aliasLabel);
  });
  return output;
}

function renderAnalysisSummary(events, people) {
  const existing = document.getElementById("analysisSummaryCard");
  if (existing) {
    existing.remove();
  }

  const totalEvents = currentAnalysisEvents.length;
  const totalPeople = people.length;
  const eventTypes = [...new Set(currentAnalysisEvents.map((event) => event.event))];
  const firstEvent = currentAnalysisEvents[0];
  const lastEvent = currentAnalysisEvents[currentAnalysisEvents.length - 1];
  const video = VIDEOS_DATABASE[activeVideoId];
  const durationSec = video ? video.durationSec : 60;

  // Compute threat category
  let threatScore = "LOW";
  let threatColor = "#22c55e"; // green
  if (currentAnalysisEvents.some(e => e.event === "Physical Altercation")) {
    threatScore = "CRITICAL";
    threatColor = "var(--danger-accent)";
  } else if (currentAnalysisEvents.some(e => e.event === "Running Activity")) {
    threatScore = "HIGH";
    threatColor = "var(--danger-hover)";
  } else if (currentAnalysisEvents.some(e => e.event === "Crowd Formation")) {
    threatScore = "MEDIUM";
    threatColor = "#eab308"; // yellow
  }

  const { subjectBarsHtml, svgTimeline } = renderSvgCharts(currentAnalysisEvents, people, durationSec);
  const fullNarrative = buildNarrativeParagraph(currentAnalysisEvents, people);

  const card = document.createElement("div");
  card.className = "analysis-summary-card collapsible-summary collapsed";
  card.id = "analysisSummaryCard";
  card.innerHTML = `
    <div class="summary-header-row" style="cursor: pointer; display: flex; justify-content: space-between; align-items: center; padding-bottom: 12px; border-bottom: 1px solid var(--panel-border);">
      <div style="display: flex; align-items: center; gap: 8px;">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="color: var(--primary-accent);"><path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><polyline points="10 9 9 9 8 9"/></svg>
        <span class="summary-eyebrow" style="font-size: 11px; font-weight: 700; color: var(--primary-accent); text-transform: uppercase; letter-spacing: 0.05em;">All Events Summary</span>
      </div>
      <div style="display: flex; align-items: center; gap: 8px;">
        <button class="summary-max-btn" title="Open Full Screen Report" style="background: transparent; border: none; padding: 4px; border-radius: 6px; color: var(--text-muted); cursor: pointer; display: flex; align-items: center; justify-content: center; transition: all 0.2s;">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg>
        </button>
        <div class="summary-chevron" style="transition: transform 0.25s ease; color: var(--text-muted); display: flex; align-items: center;">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="m6 9 6 6 6-6"/></svg>
        </div>
      </div>
    </div>
    
    <!-- Concise numbers row: Always visible! -->
    <div class="summary-metrics-row" style="cursor: pointer; display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-top: 12px;">
      <div class="summary-gauge-widget threat-${threatScore.toLowerCase()}">
        <span class="widget-label">Threat</span>
        <span class="widget-value" style="color: ${threatColor};">${threatScore}</span>
      </div>
      <div class="summary-gauge-widget">
        <span class="widget-label">Density</span>
        <span class="widget-value">${((totalEvents / Math.max(1, durationSec)) * 60).toFixed(1)}/m</span>
      </div>
      <div class="summary-gauge-widget">
        <span class="widget-label">Subjects</span>
        <span class="widget-value">${totalPeople}</span>
      </div>
      <div class="summary-gauge-widget">
        <span class="widget-label">Duration</span>
        <span class="widget-value">${durationSec}s</span>
      </div>
    </div>

    <!-- Collapsible details container: Hidden/collapsed by default -->
    <div class="summary-details-collapsible collapsed" style="max-height: 0; overflow: hidden; transition: max-height 0.25s ease-out; display: flex; flex-direction: column; gap: 14px;">
      <div style="padding-top: 14px; display: flex; flex-direction: column; gap: 14px;">
        <h3 class="summary-lead-text" style="font-size: 13px; font-weight: 600; color: var(--text-main); margin: 0; line-height: 1.4;">${buildSummaryLead(currentAnalysisEvents, people)}</h3>
        
        <div class="summary-subjects-box" style="font-size: 12px; color: var(--text-main); line-height: 1.5;">
          <strong>Tracked subjects for review:</strong> ${people.map(p => personAliases[p.person_id] || p.label).join(", ") || "None"}
        </div>
        
        <div class="summary-narrative-box" style="padding: 12px; background: var(--bg-subtle); border-left: 3px solid var(--primary-accent); border-radius: 4px 8px 8px 4px; line-height: 1.5; margin: 0;">
          <p class="narrative-text" style="font-size: 12px; color: var(--text-main); margin: 0; opacity: 0.9;">${fullNarrative}</p>
        </div>

        <!-- Visual Graphs Row -->
        <div class="summary-charts-row" style="display: flex; flex-direction: column; gap: 14px; margin-top: 4px; padding-top: 12px; border-top: 1px solid var(--panel-border);">
          <div class="chart-col">
            <span class="chart-title" style="font-size: 10px; font-weight: 700; text-transform: uppercase; color: var(--text-muted); display: block; margin-bottom: 6px;">Activity Timeline Trend</span>
            <div class="chart-container" style="background: var(--chart-bg); padding: 8px; border-radius: 6px; border: 1px solid var(--panel-border);">
              ${svgTimeline}
            </div>
          </div>
          <div class="chart-col">
            <span class="chart-title" style="font-size: 10px; font-weight: 700; text-transform: uppercase; color: var(--text-muted); display: block; margin-bottom: 6px;">Subject Activity Share</span>
            <div class="chart-container flex-col" style="background: var(--chart-bg); padding: 8px; border-radius: 6px; border: 1px solid var(--panel-border); display: flex; flex-direction: column; gap: 6px;">
              ${subjectBarsHtml}
            </div>
          </div>
        </div>

        <div class="summary-grid" style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; border-top: 1px solid var(--panel-border); padding-top: 12px;">
          <div class="summary-item" style="display: flex; flex-direction: column; gap: 2px;">
            <span class="summary-label" style="font-size: 9px; color: var(--text-muted); text-transform: uppercase;">First event</span>
            <span class="summary-value" style="font-size: 12px; font-weight: 600; color: var(--text-main);">${firstEvent ? firstEvent.start_time : "--:--:--"}</span>
          </div>
          <div class="summary-item" style="display: flex; flex-direction: column; gap: 2px;">
            <span class="summary-label" style="font-size: 9px; color: var(--text-muted); text-transform: uppercase;">Last event</span>
            <span class="summary-value" style="font-size: 12px; font-weight: 600; color: var(--text-main);">${lastEvent ? lastEvent.end_time : "--:--:--"}</span>
          </div>
          <div class="summary-item" style="grid-column: span 2; display: flex; flex-direction: column; gap: 2px; margin-top: 4px;">
            <span class="summary-label" style="font-size: 9px; color: var(--text-muted); text-transform: uppercase;">Key finding</span>
            <span class="summary-key-finding" style="font-size: 12px; font-weight: 600; color: var(--text-main);">${buildKeyFinding(currentAnalysisEvents, people)}</span>
          </div>
        </div>
      </div>
    </div>
  `;

  dom.eventPanel.appendChild(card);

  // Hook up concise/expand accordion toggle
  const summaryHeader = card.querySelector(".summary-header-row");
  const summaryMetrics = card.querySelector(".summary-metrics-row");
  const summaryCollapsible = card.querySelector(".summary-details-collapsible");
  const summaryChevron = card.querySelector(".summary-chevron");
  
  const toggleAccordion = (e) => {
    if (e.target.closest("button") || e.target.closest("a")) return;
    const isCollapsed = summaryCollapsible.classList.contains("collapsed");
    if (isCollapsed) {
      summaryCollapsible.classList.remove("collapsed");
      card.classList.remove("collapsed");
      summaryCollapsible.style.maxHeight = summaryCollapsible.scrollHeight + 100 + "px";
      if (summaryChevron) summaryChevron.style.transform = "rotate(180deg)";
    } else {
      summaryCollapsible.classList.add("collapsed");
      card.classList.add("collapsed");
      summaryCollapsible.style.maxHeight = "0";
      if (summaryChevron) summaryChevron.style.transform = "rotate(0deg)";
    }
  };

  if (summaryHeader && summaryCollapsible) {
    summaryHeader.addEventListener("click", toggleAccordion);
  }
  if (summaryMetrics && summaryCollapsible) {
    summaryMetrics.addEventListener("click", toggleAccordion);
  }

  // Maximize button click listener: triggers modal and populates it
  const maxBtn = card.querySelector(".summary-max-btn");
  if (maxBtn) {
    maxBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const maximizeModal = document.getElementById("maximizeModal");
      if (maximizeModal) {
        dom.realVideoElement.pause();
        isPlaying = false;
        updatePlayStateUI();

        document.getElementById("maxModalTitle").textContent = "Combined Video Analysis Report";
        document.getElementById("maxModalTime").textContent = `Total Duration: ${durationSec} seconds`;
        document.getElementById("maxModalDuration").textContent = `${totalEvents} events logged`;
        document.getElementById("maxModalDescription").textContent = fullNarrative;
        
        const maxVideo = document.getElementById("maxModalVideo");
        const activeVideo = VIDEOS_DATABASE[activeVideoId];
        maxVideo.src = activeVideo ? activeVideo.url : "";
        maxVideo.load();
        
        populatePopupAnalysisSummary();
        maximizeModal.classList.remove("hidden");
      }
    });
  }
}

function populatePopupAnalysisSummary() {
  const popupMetricsRow = document.getElementById("popupMetricsRow");
  const popupTimelineChart = document.getElementById("popupTimelineChart");
  const popupActivityChart = document.getElementById("popupActivityChart");
  if (!popupMetricsRow || !popupTimelineChart || !popupActivityChart) return;

  const video = VIDEOS_DATABASE[activeVideoId];
  if (!video) return;

  const durationSec = video.durationSec || 60;
  
  // Extract tracked people list
  const rawPeople = video.analysisResult?.persons || [];
  const extractedPeopleMap = new Map();
  const addIndividualPeople = (idVal, startTime, endTime) => {
    if (!idVal) return;
    const strVal = String(idVal);
    const matches = strVal.match(/\d+/g) || [];
    matches.forEach(numStr => {
      const id = parseInt(numStr, 10);
      if (!extractedPeopleMap.has(id)) {
        extractedPeopleMap.set(id, {
          person_id: id,
          label: `Person ${id}`,
          start_time: startTime || "--:--:--",
          end_time: endTime || "--:--:--",
        });
      } else {
        const existing = extractedPeopleMap.get(id);
        if (endTime && endTime !== "--:--:--") {
          existing.end_time = endTime;
        }
      }
    });
  };
  rawPeople.forEach((p) => addIndividualPeople(p.person_id, p.start_time, p.end_time));
  currentAnalysisEvents.forEach((event) => addIndividualPeople(event.person_id, event.start_time, event.end_time));
  const people = Array.from(extractedPeopleMap.values());
  people.sort((a, b) => a.person_id - b.person_id);

  // Compute threat level
  let threatScore = "LOW";
  let threatColor = "#22c55e"; // green
  if (currentAnalysisEvents.some(e => e.event === "Physical Altercation")) {
    threatScore = "CRITICAL";
    threatColor = "var(--danger-accent)";
  } else if (currentAnalysisEvents.some(e => e.event === "Running Activity")) {
    threatScore = "HIGH";
    threatColor = "var(--danger-hover)";
  } else if (currentAnalysisEvents.some(e => e.event === "Crowd Formation")) {
    threatScore = "MEDIUM";
    threatColor = "#eab308"; // yellow
  }

  // Render metrics row
  const totalEvents = currentAnalysisEvents.length;
  popupMetricsRow.innerHTML = `
    <div class="summary-gauge-widget threat-${threatScore.toLowerCase()}">
      <span class="widget-label">Threat Level</span>
      <span class="widget-value" style="color: ${threatColor}; font-weight: 800;">${threatScore}</span>
    </div>
    <div class="summary-gauge-widget">
      <span class="widget-label">Incident Density</span>
      <span class="widget-value">${((totalEvents / Math.max(1, durationSec)) * 60).toFixed(1)}/min</span>
    </div>
    <div class="summary-gauge-widget">
      <span class="widget-label">Total Subjects</span>
      <span class="widget-value">${people.length} Tracked</span>
    </div>
    <div class="summary-gauge-widget">
      <span class="widget-label">Video Duration</span>
      <span class="widget-value">${durationSec}s</span>
    </div>
  `;

  // Render charts
  const { subjectBarsHtml, svgTimeline } = renderSvgCharts(currentAnalysisEvents, people, durationSec);
  popupTimelineChart.innerHTML = svgTimeline;
  popupActivityChart.innerHTML = subjectBarsHtml;
}

function buildNarrativeParagraph(events, people) {
  if (!events.length) {
    return "No incidents or anomalies were recorded during this surveillance run. The monitoring area remained secure with pedestrian motion within standard parameters.";
  }
  
  const crowdCount = Math.max(...events.filter(e => e.event === "Crowd Formation").map(e => e.people_count || 0), 0);
  const runningEvents = events.filter(e => e.event === "Running Activity");
  const altercationEvents = events.filter(e => e.event === "Physical Altercation");
  const activeNames = people.map(p => personAliases[p.person_id] || p.label);
  
  let text = `During the surveillance period, a total of ${events.length} event(s) were logged involving ${people.length} tracked subject(s) (${activeNames.join(', ')}). `;
  
  if (altercationEvents.length > 0) {
    const altercationDescriptions = altercationEvents
      .map(e => e.description)
      .filter(Boolean)
      .filter((value, index, self) => self.indexOf(value) === index);
      
    if (altercationDescriptions.length > 0) {
      text += altercationDescriptions.join(" ");
    } else {
      text += `A physical struggle or altercation was detected, indicating a critical security incident. `;
    }
  }
  if (runningEvents.length > 0) {
    const runningDescriptions = runningEvents
      .map(e => e.description)
      .filter(Boolean)
      .filter((value, index, self) => self.indexOf(value) === index);
    if (runningDescriptions.length > 0) {
      text += " " + runningDescriptions.join(" ");
    } else {
      text += `Running movement was identified, with subjects showing elevated velocity peaks. `;
    }
  }
  if (crowdCount > 0) {
    text += ` Pedestrian accumulation formed a crowd peaking at ${crowdCount} individuals, which may obstruct egress routes. `;
  }
  
  text += " Immediate supervisor review is recommended. Forensic video clips have been generated for all logged incidents.";
  return applyPersonAliasesToText(text);
}

function renderSvgCharts(events, people, videoDuration) {
  if (!videoDuration) videoDuration = 60;
  
  // 1. Calculate subject activity duration (parsing combined IDs)
  const subjectActivity = {};
  events.forEach(event => {
    if (event.person_id) {
      const duration = event.duration || 5;
      const strVal = String(event.person_id);
      const matches = strVal.match(/\d+/g);
      if (matches) {
        matches.forEach(numStr => {
          const id = parseInt(numStr, 10);
          subjectActivity[id] = (subjectActivity[id] || 0) + duration;
        });
      } else {
        subjectActivity[event.person_id] = (subjectActivity[event.person_id] || 0) + duration;
      }
    }
  });
  
  // Create SVG for Subject Involvement
  let subjectBarsHtml = "";
  const maxActivity = Math.max(...Object.values(subjectActivity), 1);
  people.forEach((person, index) => {
    const act = subjectActivity[person.person_id] || 0;
    const pct = (act / maxActivity) * 100;
    const name = personAliases[person.person_id] || person.label;
    const color = `hsl(${(index * 75) % 360}, 65%, 55%)`;
    
    subjectBarsHtml += `
      <div class="chart-bar-row">
        <span class="chart-bar-label" title="${name}">${name}</span>
        <div class="chart-bar-track">
          <div class="chart-bar-fill" style="width: ${pct}%; background-color: ${color};"></div>
        </div>
        <span class="chart-bar-value">${act}s</span>
      </div>
    `;
  });
  
  if (!people.length) {
    subjectBarsHtml = `<div class="empty-chart-text">No subject-specific activity recorded.</div>`;
  }

  // 2. SVG Timeline Activity Line
  const totalSteps = 20;
  const stepSec = videoDuration / totalSteps;
  const activityArray = Array(totalSteps).fill(0);
  
  events.forEach(event => {
    const startSec = parseTimeToSeconds(event.start_time);
    const endSec = parseTimeToSeconds(event.end_time);
    const startIndex = Math.floor(startSec / stepSec);
    const endIndex = Math.floor(endSec / stepSec);
    for (let i = Math.max(0, startIndex); i <= Math.min(totalSteps - 1, endIndex); i++) {
      activityArray[i] += (event.event === "Physical Altercation" || event.event === "Running Activity") ? 5 : 2;
    }
  });
  
  const maxVal = Math.max(...activityArray, 1);
  const width = 450;
  const height = 80;
  const padding = 10;
  
  const points = activityArray.map((val, idx) => {
    const x = padding + (idx / (totalSteps - 1)) * (width - 2 * padding);
    const y = height - padding - (val / maxVal) * (height - 2 * padding);
    return `${x},${y}`;
  });
  
  const polylinePoints = points.join(" ");
  const fillPoints = `${padding},${height - padding} ${polylinePoints} ${width - padding},${height - padding}`;

  const svgTimeline = `
    <svg viewBox="0 0 ${width} ${height}" class="summary-svg-chart" style="width: 100%; height: auto; display: block;">
      <defs>
        <linearGradient id="chartGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="var(--primary-accent)" stop-opacity="0.3"/>
          <stop offset="100%" stop-color="var(--primary-accent)" stop-opacity="0.0"/>
        </linearGradient>
      </defs>
      <line x1="${padding}" y1="${height/2}" x2="${width - padding}" y2="${height/2}" stroke="var(--panel-border)" stroke-dasharray="2"/>
      <line x1="${padding}" y1="${height - padding}" x2="${width - padding}" y2="${height - padding}" stroke="var(--panel-border)"/>
      <polygon points="${fillPoints}" fill="url(#chartGrad)"/>
      <polyline points="${polylinePoints}" fill="none" stroke="var(--primary-accent)" stroke-width="2" stroke-linecap="round"/>
      ${points.map((pt) => `<circle cx="${pt.split(',')[0]}" cy="${pt.split(',')[1]}" r="2" fill="var(--info-accent)"/>`).join("")}
    </svg>
  `;

  return { subjectBarsHtml, svgTimeline };
}

function parseTimeToSeconds(timeStr) {
  if (!timeStr) return 0;
  const parts = timeStr.split(":");
  if (parts.length < 3) return 0;
  const hrs = parseFloat(parts[0]);
  const mins = parseFloat(parts[1]);
  const secs = parseFloat(parts[2]);
  return hrs * 3600 + mins * 60 + secs;
}

function buildSummaryLead(events, people) {
  if (!events.length) return "No major incident was detected in this clip.";
  
  const crowdEvents = events.filter(e => e.event === "Crowd Formation");
  const runningEvents = events.filter(e => e.event === "Running Activity");
  let segments = [];
  
  if (crowdEvents.length > 0) {
    const maxCrowd = Math.max(...crowdEvents.map(e => e.people_count || 0));
    segments.push(`A crowd formed peaking at ${maxCrowd} individuals.`);
  }
  if (runningEvents.length > 0) {
    const runnerNames = runningEvents.map(e => e.person_id ? (personAliases[e.person_id] || `Person ${e.person_id}`) : "unidentified subjects").filter((v, i, a) => a.indexOf(v) === i);
    segments.push(`Running activity was detected involving: ${runnerNames.join(', ')}.`);
  }
  
  if (segments.length > 0) {
    return segments.join(" ") + " Overall security status requires verification.";
  }
  if (people.length) {
    const names = people.map(p => personAliases[p.person_id] || p.label);
    return `Tracked subjects for review: ${names.join(', ')}.`;
  }
  return "A notable surveillance event was detected.";
}

function buildKeyFinding(events, people) {
  const crowdEvent = events.find((event) => event.event === "Crowd Formation");
  const runningEvent = events.find((event) => event.event === "Running Activity");
  if (runningEvent && crowdEvent) return "Crowd activity and running were the main incidents";
  if (crowdEvent) return "Crowd activity was the main incident";
  if (runningEvent) return "Running activity was the main incident";
  if (people.length) return "Tracked people were retained for review";
  return "No major incident detected";
}

function renderPeopleList(people) {
  if (!dom.peopleList) return;
  if (!people.length) {
    dom.peopleList.innerHTML = `<div class="event-empty">No tracked people were retained for this clip.</div>`;
    return;
  }

  dom.peopleList.innerHTML = "";
  people.forEach((person) => {
    const personCard = document.createElement("div");
    const isFocused = (selectedPersonId == person.person_id);
    personCard.className = `person-chip ${isFocused ? "active" : ""}`;
    
    const aliasValue = applyPersonAliasesToText(personAliases[person.person_id] || person.label);
    const initialLetter = aliasValue.trim().slice(0, 2).toUpperCase();
    
    personCard.innerHTML = `
      <div class="person-avatar">${initialLetter}</div>
      <div class="person-meta">
        <input class="person-name-input" data-person-id="${person.person_id}" value="${aliasValue}" />
        <div class="person-times">${person.start_time || "--:--:--"} to ${person.end_time || "--:--:--"}</div>
      </div>
      <button class="person-focus-btn ${isFocused ? 'focused-active' : ''}" data-focus-id="${person.person_id}">
        ${isFocused ? 'Focused' : 'Focus'}
      </button>
    `;
    personCard.querySelector(".person-name-input").addEventListener("input", (event) => {
      const alias = event.target.value.trim() || `Person ${person.person_id}`;
      personAliases[person.person_id] = alias;
      updatePersonAliasesInPlace(person.person_id, alias);
      updateRenderedEventDescriptions();
      updateSummaryCard();
      if (activeModalEvent) {
        dom.modalEventDescription.textContent = applyPersonAliasesToText(activeModalEvent.description || "A surveillance incident was detected.");
      }
    });
    personCard.querySelector(".person-focus-btn").addEventListener("click", (event) => {
      event.stopPropagation();
      selectedPersonId = selectedPersonId == person.person_id ? null : person.person_id;
      renderAnalysisEvents(currentAnalysisEvents, VIDEOS_DATABASE[activeVideoId]);
    });
    personCard.addEventListener("click", (event) => {
      if (event.target.closest(".person-name-input") || event.target.closest(".person-focus-btn")) return;
      selectedPersonId = selectedPersonId == person.person_id ? null : person.person_id;
      renderAnalysisEvents(currentAnalysisEvents, VIDEOS_DATABASE[activeVideoId]);
      
      if (selectedPersonId == person.person_id) {
        const firstEvent = currentAnalysisEvents.find((evt) => {
          if (!evt.person_id) return false;
          const strVal = String(evt.person_id);
          const matches = strVal.match(/\d+/g) || [];
          return matches.some((numStr) => parseInt(numStr, 10) === person.person_id);
        });
        if (firstEvent) {
          openEventModal(firstEvent);
        }
      }
    });
    dom.peopleList.appendChild(personCard);
  });
}

function updatePersonAliasesInPlace(personId, alias) {
  if (!dom.peopleList) return;
  const card = Array.from(dom.peopleList.querySelectorAll(".person-chip")).find((node) =>
    node.querySelector(`.person-name-input[data-person-id="${personId}"]`)
  );
  if (!card) return;
  const input = card.querySelector(".person-name-input");
  const avatar = card.querySelector(".person-avatar");
  if (input && document.activeElement !== input) {
    input.value = alias;
  }
  if (avatar) {
    avatar.textContent = alias.length > 2 ? alias.slice(0, 2).toUpperCase() : alias.toUpperCase();
  }
}

function updateRenderedEventDescriptions() {
  if (!dom.eventList) return;
  dom.eventList.querySelectorAll(".event-item").forEach((item) => {
    const eventIndex = Number(item.dataset.eventIndex);
    const event = currentAnalysisEvents[eventIndex];
    if (!event) return;
    const titleNode = item.querySelector(".event-title");
    const pillNode = item.querySelector(".event-pill");
    const descriptionNode = item.querySelector(".event-description");
    const metaNode = item.querySelector(".event-meta-row span:first-child");
    
    if (pillNode) {
      pillNode.textContent = event.event || "Event";
      pillNode.className = `event-pill ${event.event === "Crowd Formation" ? "pill-warm" : (event.event === "Running Activity" || event.event === "Physical Altercation") ? "pill-danger" : "pill-cool"}`;
    }
    
    if (event.person_id) {
      const alias = applyPersonAliasesToText(personAliases[event.person_id] || `Person ${event.person_id}`);
      if (titleNode) titleNode.textContent = alias;
      if (metaNode) metaNode.textContent = alias;
    }
    if (descriptionNode) descriptionNode.textContent = applyPersonAliasesToText(event.description || "A surveillance incident was detected.");
  });
}

function updateSummaryCard() {
  const summaryCard = document.getElementById("analysisSummaryCard");
  if (!summaryCard) return;
  const leadEl = summaryCard.querySelector(".summary-lead-text");
  const keyFindingEl = summaryCard.querySelector(".summary-key-finding");
  const people = (VIDEOS_DATABASE[activeVideoId]?.analysisResult?.persons || []);
  if (leadEl) leadEl.textContent = buildSummaryLead(currentAnalysisEvents, people);
  if (keyFindingEl) keyFindingEl.textContent = buildKeyFinding(currentAnalysisEvents, people);
}

function openEventModal(event) {
  activeModalEvent = event;
  const resolvedName = event.person_id ? applyPersonAliasesToText(personAliases[event.person_id] || `Person ${event.person_id}`) : "Area event";
  dom.modalEventTitle.value = event.event || "Event";
  dom.modalEventTime.textContent = `Time: ${event.start_time || "--:--:--"} to ${event.end_time || "--:--:--"}`;
  dom.modalEventDuration.textContent = event.duration ? `Duration: ${event.duration} seconds` : event.people_count ? `Peak crowd: ${event.people_count} people` : "";
  dom.modalEventDescription.textContent = applyPersonAliasesToText(event.description || "A surveillance incident was detected.");
  
  // Set main player source to event clip and start playing
  dom.realVideoElement.src = event.clip_path || "";
  dom.realVideoElement.load();
  dom.realVideoElement.play().catch(err => console.log("Video autoplay blocked/interrupted:", err));
  
  dom.eventModal.classList.remove("hidden");
}

function closeEventModal() {
  activeModalEvent = null;
  dom.eventModal.classList.add("hidden");
  dom.realVideoElement.pause();
  
  // Restore the original full video file if available
  const video = VIDEOS_DATABASE[activeVideoId];
  if (video && video.fileBlobUrl) {
    dom.realVideoElement.src = video.fileBlobUrl;
    dom.realVideoElement.load();
    dom.realVideoElement.controls = false;
    dom.playbackStatusText.textContent = "Paused";
    const playIcon = document.getElementById("playIcon");
    const pauseIcon = document.getElementById("pauseIcon");
    if (playIcon) playIcon.classList.remove("hidden");
    if (pauseIcon) pauseIcon.classList.add("hidden");
  } else {
    dom.realVideoElement.removeAttribute("src");
    dom.realVideoElement.load();
  }
}
