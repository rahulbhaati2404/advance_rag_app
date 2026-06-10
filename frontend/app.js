const apiBaseInput = document.getElementById("apiBaseUrl");
const fileInput = document.getElementById("fileInput");
const fileName = document.getElementById("fileName");
const uploadBtn = document.getElementById("uploadBtn");
const clearFileBtn = document.getElementById("clearFileBtn");
const ingestChip = document.getElementById("ingestChip");
const ingestSpinner = document.getElementById("ingestSpinner");
const ingestProgress = document.getElementById("ingestProgress");
const ingestHint = document.getElementById("ingestHint");
const ingestPercent = document.getElementById("ingestPercent");
const ingestResult = document.getElementById("ingestResult");
const ingestState = document.getElementById("ingestState");

const chatForm = document.getElementById("chatForm");
const chatInput = document.getElementById("chatInput");
const sendBtn = document.getElementById("sendBtn");
const chatChip = document.getElementById("chatChip");
const chatSpinner = document.getElementById("chatSpinner");
const chatWindow = document.getElementById("chatWindow");
const chatMeta = document.getElementById("chatMeta");
const chatState = document.getElementById("chatState");
const messageTemplate = document.getElementById("messageTemplate");
const dropzone = document.getElementById("dropzone");

const appConfig = window.__APP_CONFIG__ || {};
const defaultApiBaseUrl =
  appConfig.apiBaseUrl ||
  (apiBaseInput && apiBaseInput.value && apiBaseInput.value !== "__API_BASE_URL__"
    ? apiBaseInput.value
    : "") ||
  "http://127.0.0.1:9001/api/v1";

if (apiBaseInput) {
  apiBaseInput.value = defaultApiBaseUrl;
}

let selectedFile = null;
let ingesting = false;
let streaming = false;

function getApiBase() {
  if (apiBaseInput) {
    return apiBaseInput.value.replace(/\/$/, "");
  }
  return defaultApiBaseUrl.replace(/\/$/, "");
}

function setText(node, value) {
  if (node) {
    node.textContent = value;
  }
}

function setIngestLocked(locked) {
  ingesting = locked;
  fileInput.disabled = locked;
  uploadBtn.disabled = locked || !selectedFile;
  clearFileBtn.disabled = locked;
  ingestSpinner.hidden = !locked;
  setText(ingestChip, locked ? "Processing" : "Waiting");
  setText(ingestState, locked ? "Uploading" : "Idle");
}

function setStreamLocked(locked) {
  streaming = locked;
  chatInput.disabled = locked;
  sendBtn.disabled = locked || !chatInput.value.trim();
  chatSpinner.hidden = !locked;
  setText(chatChip, locked ? "Streaming" : "Idle");
  setText(chatState, locked ? "Thinking" : "Ready");
  setText(chatMeta, locked ? "Waiting for streamed response..." : "Ready to send");
}

function setProgress(percent, hint) {
  const value = Math.max(0, Math.min(100, percent));
  ingestProgress.style.width = `${value}%`;
  ingestPercent.textContent = `${Math.round(value)}%`;
  if (hint) {
    ingestHint.textContent = hint;
  }
}

function resetIngest() {
  selectedFile = null;
  fileInput.value = "";
  fileName.textContent = "No file selected";
  uploadBtn.disabled = true;
  setProgress(0, "Choose a file to begin.");
  ingestResult.textContent = "Upload a document to index it into the retrieval pipeline.";
}

function escapeText(text) {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function addMessage(role, content, typing = false) {
  const node = messageTemplate.content.firstElementChild.cloneNode(true);
  node.classList.add(role);
  node.querySelector(".message-role").textContent = role === "user" ? "You" : "Assistant";
  const contentNode = node.querySelector(".message-content");
  contentNode.innerHTML = escapeText(content || "");
  if (typing) {
    node.classList.add("typing");
  }
  chatWindow.appendChild(node);
  chatWindow.scrollTop = chatWindow.scrollHeight;
  return node;
}

function updateMessage(node, content, typing = true) {
  const contentNode = node.querySelector(".message-content");
  contentNode.innerHTML = escapeText(content || "");
  node.classList.toggle("typing", typing);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

function extractAnswer(data) {
  if (typeof data === "string") {
    return data;
  }
  if (!data || typeof data !== "object") {
    return "";
  }
  return (
    data.answer ??
    data.message ??
    data.response ??
    data.content ??
    JSON.stringify(data, null, 2)
  );
}

async function uploadFile() {
  if (!selectedFile || ingesting) {
    return;
  }

  setIngestLocked(true);
  setProgress(8, `Uploading ${selectedFile.name}...`);
  ingestResult.textContent = `Uploading ${selectedFile.name}. Please wait until indexing completes.`;

  try {
    const formData = new FormData();
    formData.append("file", selectedFile);

    const response = await fetch(`${getApiBase()}/ingest`, {
      method: "POST",
      body: formData,
    });

    const contentType = response.headers.get("content-type") || "";
    const data = contentType.includes("application/json")
      ? await response.json()
      : { message: await response.text() };

    if (!response.ok) {
      throw new Error(data?.message || "Ingestion failed.");
    }

    const pretty = extractAnswer(data);
    ingestResult.innerHTML = `
      <strong>Ingestion complete.</strong><br />
      ${escapeText(pretty || "The document was indexed successfully.")}
    `;
    setProgress(100, "Indexing completed.");
  } catch (error) {
    ingestResult.innerHTML = `<strong>Ingestion error.</strong><br />${escapeText(error.message)}`;
    setProgress(0, "Upload failed.");
  } finally {
    setTimeout(() => {
      setIngestLocked(false);
      if (selectedFile) {
        uploadBtn.disabled = false;
      }
      if (ingestProgress.style.width === "100%") {
        setTimeout(() => setProgress(0, "Choose another file or re-upload the same one."), 900);
      }
    }, 300);
  }
}

async function streamChat(query) {
  if (!query.trim() || streaming) {
    return;
  }

  addMessage("user", query, false);
  const assistantBubble = addMessage("assistant", "", true);
  setStreamLocked(true);
  chatInput.value = "";
  sendBtn.disabled = true;

  try {
    const url = new URL(`${getApiBase()}/stream`);
    url.searchParams.set("query", query);

    const response = await fetch(url.toString(), {
      method: "POST",
      headers: { Accept: "text/plain, application/json" },
    });

    const contentType = response.headers.get("content-type") || "";

    if (!response.ok) {
      const errorText = contentType.includes("application/json")
        ? JSON.stringify(await response.json(), null, 2)
        : await response.text();
      throw new Error(errorText || "Chat request failed.");
    }

    if (contentType.includes("application/json")) {
      const data = await response.json();
      updateMessage(assistantBubble, extractAnswer(data), false);
      return;
    }

    const reader = response.body?.getReader();
    if (!reader) {
      updateMessage(assistantBubble, await response.text(), false);
      return;
    }

    const decoder = new TextDecoder();
    let fullText = "";
    let reading = true;

    while (reading) {
      const { value, done } = await reader.read();
      reading = !done;
      if (value) {
        fullText += decoder.decode(value, { stream: !done });
        updateMessage(assistantBubble, fullText, true);
      }
    }

    fullText += decoder.decode();
    updateMessage(assistantBubble, fullText || "No response returned.", false);
  } catch (error) {
    updateMessage(assistantBubble, `Error: ${error.message}`, false);
  } finally {
    setStreamLocked(false);
    chatInput.focus();
    chatWindow.scrollTop = chatWindow.scrollHeight;
  }
}

fileInput.addEventListener("change", (event) => {
  selectedFile = event.target.files?.[0] ?? null;
  if (selectedFile) {
    fileName.textContent = selectedFile.name;
    ingestResult.textContent = `${selectedFile.name} is ready for ingestion.`;
    uploadBtn.disabled = ingesting;
    setProgress(18, "File ready. Start ingest when you are ready.");
  } else {
    resetIngest();
  }
});

clearFileBtn.addEventListener("click", () => {
  if (ingesting) {
    return;
  }
  resetIngest();
});

uploadBtn.addEventListener("click", uploadFile);

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  streamChat(chatInput.value);
});

chatInput.addEventListener("input", () => {
  sendBtn.disabled = streaming || !chatInput.value.trim();
});

chatInput.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey) {
    return;
  }

  event.preventDefault();
  if (!streaming && chatInput.value.trim()) {
    if (typeof chatForm.requestSubmit === "function") {
      chatForm.requestSubmit();
    } else {
      chatForm.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    }
  }
});

if (apiBaseInput) {
  apiBaseInput.addEventListener("change", () => {
    setText(chatMeta, `API base set to ${getApiBase()}`);
  });
}

dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!ingesting) {
    dropzone.classList.add("dragover");
  }
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("dragover");
  if (ingesting) {
    return;
  }

  const dropped = event.dataTransfer.files?.[0];
  if (!dropped) {
    return;
  }

  selectedFile = dropped;
  fileName.textContent = dropped.name;
  ingestResult.textContent = `${dropped.name} is ready for ingestion.`;
  uploadBtn.disabled = false;
  setProgress(18, "File ready. Start ingest when you are ready.");
});

setIngestLocked(false);
setStreamLocked(false);
resetIngest();
addMessage("assistant", "How can I help you?", false);
