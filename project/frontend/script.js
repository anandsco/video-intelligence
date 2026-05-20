// Frontend orchestration for upload, polling, rendering, and NL query.

const API_BASE = "http://127.0.0.1:5001";
let selectedFile = null;
let activeRunId = null;

const dropzone = document.getElementById("dropzone");
const videoInput = document.getElementById("videoInput");
const browseBtn = document.getElementById("browseBtn");
const processBtn = document.getElementById("processBtn");
const preview = document.getElementById("preview");
const progressBox = document.getElementById("progressBox");
const statusPill = document.getElementById("statusPill");
const loader = document.getElementById("loader");

const objectsValue = document.getElementById("objectsValue");
const facesValue = document.getElementById("facesValue");
const platesValue = document.getElementById("platesValue");
const tamperValue = document.getElementById("tamperValue");
const summaryText = document.getElementById("summaryText");
const jsonOutput = document.getElementById("jsonOutput");

const queryInput = document.getElementById("queryInput");
const queryBtn = document.getElementById("queryBtn");
const queryResponses = document.getElementById("queryResponses");

// Sidebar view switching.
document.querySelectorAll(".menu-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".menu-btn").forEach((x) => x.classList.remove("active"));
    btn.classList.add("active");
    const view = btn.dataset.view;
    document.getElementById("uploadView").classList.toggle("hidden", view !== "upload");
    document.getElementById("queryView").classList.toggle("hidden", view !== "query");
  });
});

browseBtn.addEventListener("click", () => videoInput.click());
dropzone.addEventListener("click", () => videoInput.click());

videoInput.addEventListener("change", (e) => {
  if (e.target.files.length > 0) {
    selectVideo(e.target.files[0]);
  }
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  const file = e.dataTransfer.files[0];
  if (file) selectVideo(file);
});

function selectVideo(file) {
  selectedFile = file;
  processBtn.disabled = false;
  document.getElementById("dropzoneText").textContent = `Selected: ${file.name}`;
  preview.src = URL.createObjectURL(file);
  preview.classList.remove("hidden");
  appendProgress("Video ready for processing.");
}

processBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  const formData = new FormData();
  formData.append("video", selectedFile);

  setLoading(true);
  setStatus("Uploading...");

  try {
    const resp = await fetch(`${API_BASE}/upload`, {
      method: "POST",
      body: formData,
    });
    const data = await resp.json();

    if (!resp.ok) {
      throw new Error(data.error || "Upload failed");
    }

    activeRunId = data.run_id;
    appendProgress(`Run created: ${activeRunId}`);
    pollRun(activeRunId);
  } catch (err) {
    appendProgress(`Error: ${err.message}`);
    setStatus("Error");
    setLoading(false);
  }
});

async function pollRun(runId) {
  setStatus("Processing");
  const timer = setInterval(async () => {
    try {
      const resp = await fetch(`${API_BASE}/run/${runId}`);
      const data = await resp.json();

      progressBox.innerHTML = "";
      (data.progress || []).forEach((line) => appendProgress(line));

      if (data.status === "completed") {
        clearInterval(timer);
        setStatus("Completed");
        setLoading(false);
        renderResults(data.result);
      }

      if (data.status === "error") {
        clearInterval(timer);
        setStatus("Error");
        setLoading(false);
        appendProgress(`Pipeline failed: ${data.error || "unknown error"}`);
      }
    } catch (err) {
      clearInterval(timer);
      setStatus("Error");
      setLoading(false);
      appendProgress(`Polling error: ${err.message}`);
    }
  }, 2000);
}

function renderResults(result) {
  if (!result) return;
  objectsValue.textContent = (result.objects_summary || []).join(", ") || "None";
  facesValue.textContent = String(result.faces_total ?? 0);
  platesValue.textContent = (result.license_plates || []).join(", ") || "None";
  tamperValue.textContent = result.tampering_detected ? "Yes" : "No";
  summaryText.textContent = result.summary || "No summary generated";
  jsonOutput.textContent = JSON.stringify(result, null, 2);
}

function appendProgress(text) {
  const line = document.createElement("div");
  line.textContent = `- ${text}`;
  progressBox.appendChild(line);
  progressBox.scrollTop = progressBox.scrollHeight;
}

function setStatus(text) {
  statusPill.textContent = text;
}

function setLoading(isLoading) {
  loader.classList.toggle("hidden", !isLoading);
  processBtn.disabled = isLoading || !selectedFile;
}

queryBtn.addEventListener("click", async () => {
  const query = queryInput.value.trim();
  if (!query) return;

  addChatBubble("user", query);
  queryInput.value = "";

  try {
    const resp = await fetch(`${API_BASE}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Query failed");

    addChatBubble("assistant", data.answer || "No answer");
  } catch (err) {
    addChatBubble("assistant", `Error: ${err.message}`);
  }
});

function addChatBubble(role, text) {
  const div = document.createElement("div");
  div.className = `chat-bubble ${role}`;
  div.textContent = text;
  queryResponses.appendChild(div);
}
