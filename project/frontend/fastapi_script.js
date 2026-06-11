/**
 * Pi-Sense Event Studio: Asynchronous Pipeline GUI Orchestration
 */

document.addEventListener("DOMContentLoaded", () => {
    // API endpoint root (matches FastAPI local host port)
    const API_URL = "";

    // DOM Elements
    const dropZone = document.getElementById("dropZone");
    const fileInput = document.getElementById("fileInput");
    const selectedFileInfo = document.getElementById("selectedFileInfo");
    const fileNameSpan = selectedFileInfo.querySelector(".file-name");
    const removeFileBtn = document.getElementById("removeFileBtn");
    const analyzeBtn = document.getElementById("analyzeBtn");
    
    const jobTracker = document.getElementById("jobTracker");
    const activeJobId = document.getElementById("activeJobId");
    const jobStatusBadge = document.getElementById("jobStatusBadge");
    const progressBarFill = document.getElementById("progressBarFill");
    
    const consoleLogs = document.getElementById("consoleLogs");
    const consoleStatusText = document.getElementById("consoleStatusText");
    const systemStatusText = document.getElementById("systemStatusText");
    const systemPulse = document.querySelector(".pulse-indicator");
    
    const timelineEmptyState = document.getElementById("timelineEmptyState");
    const timelineList = document.getElementById("timelineList");

    // Modal elements
    const videoModal = document.getElementById("videoModal");
    const closeModalBtn = document.getElementById("closeModalBtn");
    const modalVideoPlayer = document.getElementById("modalVideoPlayer");
    const modalEventId = document.getElementById("modalEventId");
    const modalEventTitle = document.getElementById("modalEventTitle");
    const modalStartTime = document.getElementById("modalStartTime");
    const modalDuration = document.getElementById("modalDuration");
    const modalImportance = document.getElementById("modalImportance");
    const modalCaption = document.getElementById("modalCaption");

    let selectedFile = null;
    let pollInterval = null;

    // --- File Drag & Drop Handlers ---
    
    // Highlight drop area
    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.add('dragover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
        }, false);
    });

    // Handle dropped files
    dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length) {
            handleFileSelect(files[0]);
        }
    });

    // Handle click to browse
    dropZone.addEventListener('click', (e) => {
        // Prevent click trigger if removing file
        if (e.target !== removeFileBtn && !removeFileBtn.contains(e.target)) {
            fileInput.click();
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (fileInput.files.length) {
            handleFileSelect(fileInput.files[0]);
        }
    });

    removeFileBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        clearFileSelect();
    });

    function handleFileSelect(file) {
        if (!file.type.startsWith('video/')) {
            addConsoleLog("Error: Selected file is not a valid video format.", "error");
            return;
        }
        selectedFile = file;
        fileNameSpan.textContent = file.name;
        selectedFileInfo.style.display = "flex";
        dropZone.querySelector(".upload-icon").textContent = "✓";
        dropZone.querySelector(".upload-icon").style.color = "var(--accent-emerald)";
        dropZone.querySelector(".upload-text").style.display = "none";
        
        analyzeBtn.removeAttribute("disabled");
        addConsoleLog(`[system] Selected video: "${file.name}" (${(file.size / (1024 * 1024)).toFixed(2)} MB). Ready to run pipeline.`);
    }

    function clearFileSelect() {
        selectedFile = null;
        fileInput.value = "";
        selectedFileInfo.style.display = "none";
        dropZone.querySelector(".upload-icon").textContent = "⤓";
        dropZone.querySelector(".upload-icon").style.color = "var(--text-muted)";
        dropZone.querySelector(".upload-text").style.display = "block";
        
        analyzeBtn.setAttribute("disabled", "true");
        addConsoleLog("[system] Cleared selected file.");
    }

    // --- Console Logger ---
    function addConsoleLog(message, type = "") {
        const logLine = document.createElement("div");
        logLine.className = `log-line ${type}`;
        logLine.textContent = `[${new Date().toLocaleTimeString()}] ${message}`;
        consoleLogs.appendChild(logLine);
        consoleLogs.scrollTop = consoleLogs.scrollHeight;
    }

    function clearConsoleLogs() {
        consoleLogs.innerHTML = "";
    }

    // --- Pipeline Invocation ---

    analyzeBtn.addEventListener("click", () => {
        if (!selectedFile) return;

        // Reset UI states
        clearConsoleLogs();
        addConsoleLog("[upload] Initializing multipart file transfer...");
        analyzeBtn.setAttribute("disabled", "true");
        
        const formData = new FormData();
        formData.append("video", selectedFile);

        updateSystemStatus("processing", "Uploading Video...");

        fetch(`${API_URL}/analyze`, {
            method: "POST",
            body: formData
        })
        .then(response => {
            if (!response.ok) {
                throw new Error(`Upload failed with code ${response.status}`);
            }
            return response.json();
        })
        .then(data => {
            const jobId = data.job_id;
            addConsoleLog(`[upload] Video uploaded successfully. Job ID registered: ${jobId}`, "success");
            
            // Show tracker UI
            jobTracker.classList.remove("hidden");
            activeJobId.textContent = jobId;
            updateJobStatusBadge("queued");
            
            // Start polling
            startPolling(jobId);
        })
        .catch(err => {
            loggerError(err);
        });
    });

    function loggerError(err) {
        addConsoleLog(`[error] Pipeline execution failed: ${err.message}`, "error");
        updateSystemStatus("failed", "Pipeline Failed");
        analyzeBtn.removeAttribute("disabled");
    }

    // --- System Status Indicators ---
    function updateSystemStatus(status, text) {
        systemStatusText.textContent = text;
        systemPulse.className = "pulse-indicator";
        systemPulse.classList.add(`status-${status}`);
    }

    function updateJobStatusBadge(status) {
        jobStatusBadge.className = "badge";
        jobStatusBadge.classList.add(`badge-${status}`);
        jobStatusBadge.textContent = status;
        consoleStatusText.textContent = status.toUpperCase();
    }

    // --- Polling Progress Logs ---
    function startPolling(jobId) {
        if (pollInterval) clearInterval(pollInterval);
        
        let lastLogCount = 0;
        
        pollInterval = setInterval(() => {
            fetch(`${API_URL}/status/${jobId}`)
            .then(res => res.json())
            .then(data => {
                const status = data.status;
                const progressLogs = data.progress || [];
                
                updateJobStatusBadge(status);
                
                // Print new progress lines
                if (progressLogs.length > lastLogCount) {
                    for (let i = lastLogCount; i < progressLogs.length; i++) {
                        let type = "";
                        if (progressLogs[i].toLowerCase().includes("fail") || progressLogs[i].toLowerCase().includes("crash")) {
                            type = "error";
                        } else if (progressLogs[i].toLowerCase().includes("complete") || progressLogs[i].toLowerCase().includes("retained")) {
                            type = "success";
                        }
                        addConsoleLog(progressLogs[i], type);
                    }
                    lastLogCount = progressLogs.length;
                }

                // Compute progress percentage
                let percentage = 5;
                if (status === "processing") {
                    // Estimate percentage based on log milestones
                    percentage = Math.min(90, 5 + (progressLogs.length * 8));
                    updateSystemStatus("processing", "Analyzing Events...");
                } else if (status === "completed") {
                    percentage = 100;
                    updateSystemStatus("completed", "Analysis Complete");
                    clearInterval(pollInterval);
                    fetchTimeline(jobId);
                    analyzeBtn.removeAttribute("disabled");
                } else if (status === "failed") {
                    percentage = 100;
                    progressBarFill.style.backgroundColor = "var(--accent-red)";
                    addConsoleLog(`[error] Pipeline crashed: ${data.error}`, "error");
                    updateSystemStatus("failed", "Pipeline Failed");
                    clearInterval(pollInterval);
                    analyzeBtn.removeAttribute("disabled");
                }
                
                progressBarFill.style.width = `${percentage}%`;
            })
            .catch(err => {
                addConsoleLog(`[error] Polling connection lost: ${err.message}`, "error");
                clearInterval(pollInterval);
                analyzeBtn.removeAttribute("disabled");
            });
        }, 2000); // Poll every 2 seconds
    }

    // --- Fetch Timeline Results ---
    function fetchTimeline(jobId) {
        addConsoleLog("[system] Querying event metadata timeline...");
        fetch(`${API_URL}/events/${jobId}`)
        .then(res => {
            if (!res.ok) throw new Error("Could not retrieve timeline events");
            return res.json();
        })
        .then(timeline => {
            renderTimeline(timeline);
        })
        .catch(err => {
            addConsoleLog(`[error] Failed to fetch events: ${err.message}`, "error");
        });
    }

    // --- Render Timeline HTML cards ---
    function renderTimeline(timeline) {
        timelineEmptyState.classList.add("hidden");
        timelineList.classList.remove("hidden");
        timelineList.innerHTML = "";

        const events = timeline.events || [];
        
        if (events.length === 0) {
            timelineList.innerHTML = `
                <div class="timeline-empty">
                    <div class="empty-icon">✓</div>
                    <p>Analysis complete, but no major events were detected.</p>
                </div>
            `;
            return;
        }

        addConsoleLog(`[system] Rendering ${events.length} event clips.`, "success");

        events.forEach(evt => {
            const card = document.createElement("div");
            card.className = "event-card";
            card.innerHTML = `
                <div class="event-card-header">
                    <div class="event-card-title">
                        <span class="event-id-tag">${evt.event_id}</span>
                        <span class="event-time-span">${evt.start_time_hms} &ndash; ${evt.end_time_hms}</span>
                    </div>
                    <span class="score-badge">Score: ${evt.importance_score}</span>
                </div>
                <div class="event-description">${evt.caption}</div>
                <div class="event-card-footer">
                    <div class="event-meta-info">
                        <span class="meta-icon-text">⏱ ${evt.duration_sec}s duration</span>
                    </div>
                    <button class="btn-play-clip" data-event-id="${evt.event_id}">
                        <span class="play-arrow">▶</span> Play Event Clip
                    </button>
                </div>
            `;

            // Wire clip button
            const playBtn = card.querySelector(".btn-play-clip");
            playBtn.addEventListener("click", () => {
                openVideoModal(evt);
            });

            timelineList.appendChild(card);
        });
    }

    // --- Video Player Modal Overlay ---
    function openVideoModal(evt) {
        // Construct the full clip endpoint URL
        const clipUrl = `${API_URL}/clip/${evt.event_id}`;
        
        // Populate modal data
        modalVideoPlayer.src = clipUrl;
        modalEventId.textContent = evt.event_id;
        modalEventTitle.textContent = `Event Timeline Clip: ${evt.start_time_hms}`;
        modalStartTime.textContent = evt.start_time_hms;
        modalDuration.textContent = `${evt.duration_sec}s`;
        modalImportance.textContent = evt.importance_score;
        modalCaption.textContent = evt.caption;
        
        // Show overlay
        videoModal.classList.remove("hidden");
        modalVideoPlayer.play().catch(e => console.log("Auto-play blocked or failed", e));
    }

    function closeVideoModal() {
        modalVideoPlayer.pause();
        modalVideoPlayer.src = "";
        videoModal.classList.add("hidden");
    }

    closeModalBtn.addEventListener("click", closeVideoModal);
    
    // Close modal on click background
    videoModal.addEventListener("click", (e) => {
        if (e.target === videoModal) {
            closeVideoModal();
        }
    });

    // Close on escape key
    document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && !videoModal.classList.contains("hidden")) {
            closeVideoModal();
        }
    });
});
