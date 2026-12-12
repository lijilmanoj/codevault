"use strict";

const chooseFileButton = document.querySelector("#choose-file");
const chooseFolderButton = document.querySelector("#choose-folder");
const convertButton = document.querySelector("#convert-button");
const fileDescription = document.querySelector("#file-description");
const folderDescription = document.querySelector("#folder-description");
const supportWarning = document.querySelector("#support-warning");
const conversionPanel = document.querySelector("#conversion-panel");
const statusPanel = document.querySelector("#status-panel");
const progressState = document.querySelector("#progress-state");
const errorState = document.querySelector("#error-state");
const successState = document.querySelector("#success-state");
const finishedState = document.querySelector("#finished-state");
const errorMessage = document.querySelector("#error-message");
const successMessage = document.querySelector("#success-message");
const anotherButton = document.querySelector("#another-button");
const finishButton = document.querySelector("#finish-button");

const supported = window.isSecureContext
  && typeof window.showOpenFilePicker === "function"
  && typeof window.showDirectoryPicker === "function";
let selectedFile = null;
let destinationHandle = null;
let busy = false;

if (!supported) {
  supportWarning.hidden = false;
  conversionPanel.hidden = true;
  chooseFileButton.disabled = true;
  chooseFolderButton.disabled = true;
}

function updateConvertButton() {
  convertButton.disabled = busy || !selectedFile || !destinationHandle;
  chooseFileButton.disabled = busy || !supported;
  chooseFolderButton.disabled = busy || !supported;
}

function showStatus(state) {
  statusPanel.hidden = state === "none";
  progressState.hidden = state !== "progress";
  errorState.hidden = state !== "error";
  successState.hidden = state !== "success";
  finishedState.hidden = state !== "finished";
}

function showError(message) {
  errorMessage.textContent = message;
  showStatus("error");
}

function friendlyError(error) {
  if (error.name === "NotAllowedError") {
    return "Folder access was not granted. Choose the destination folder again and allow access.";
  }
  if (error.name === "AbortError") {
    return "The file operation was cancelled.";
  }
  return error.message || "An unexpected error occurred. Please try again.";
}

chooseFileButton.addEventListener("click", async () => {
  try {
    const [handle] = await window.showOpenFilePicker({
      multiple: false,
      types: [{
        description: "PDF documents",
        accept: { "application/pdf": [".pdf"] },
      }],
    });
    const file = await handle.getFile();
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      throw new Error("Choose a file with a .pdf extension.");
    }
    if (file.size > 100 * 1024 * 1024) {
      throw new Error("The PDF exceeds the 100 MB size limit.");
    }
    selectedFile = file;
    fileDescription.textContent = `${file.name} (${formatBytes(file.size)})`;
    showStatus("none");
    updateConvertButton();
  } catch (error) {
    if (error.name !== "AbortError") {
      showError(friendlyError(error));
    }
  }
});

chooseFolderButton.addEventListener("click", async () => {
  try {
    destinationHandle = await window.showDirectoryPicker({ mode: "readwrite" });
    folderDescription.textContent = destinationHandle.name;
    showStatus("none");
    updateConvertButton();
  } catch (error) {
    if (error.name !== "AbortError") {
      showError(friendlyError(error));
    }
  }
});

convertButton.addEventListener("click", async () => {
  if (busy || !selectedFile || !destinationHandle) {
    return;
  }

  busy = true;
  updateConvertButton();
  showStatus("progress");

  try {
    const permission = await destinationHandle.requestPermission({ mode: "readwrite" });
    if (permission !== "granted") {
      throw new Error("Write permission for the destination folder was not granted.");
    }

    const baseName = selectedFile.name.replace(/\.pdf$/i, "") || selectedFile.name;
    const outputName = `${baseName}.docx`;
    const exists = await outputExists(destinationHandle, outputName);
    if (exists && !window.confirm(`"${outputName}" already exists. Replace it?`)) {
      showStatus("none");
      return;
    }

    const formData = new FormData();
    formData.append("file", selectedFile, selectedFile.name);
    const response = await fetch("/api/convert", { method: "POST", body: formData });
    if (!response.ok) {
      let detail = "The PDF could not be converted. Try another PDF file.";
      try {
        const body = await response.json();
        if (typeof body.detail === "string") {
          detail = body.detail;
        }
      } catch {
        detail = "The local converter returned an unexpected response.";
      }
      throw new Error(detail);
    }

    const docx = await response.blob();
    await writeOutput(destinationHandle, outputName, docx);
    successMessage.textContent = `Saved "${outputName}" in the "${destinationHandle.name}" folder.`;
    showStatus("success");
  } catch (error) {
    if (error.name === "AbortError") {
      showStatus("none");
    } else {
      showError(friendlyError(error));
    }
  } finally {
    busy = false;
    updateConvertButton();
  }
});

anotherButton.addEventListener("click", () => {
  selectedFile = null;
  destinationHandle = null;
  fileDescription.textContent = "Choose the PDF you want to convert.";
  folderDescription.textContent = "Choose where the Word document will be saved.";
  showStatus("none");
  updateConvertButton();
  chooseFileButton.focus();
});

finishButton.addEventListener("click", () => {
  showStatus("finished");
});

async function outputExists(directory, filename) {
  try {
    await directory.getFileHandle(filename);
    return true;
  } catch (error) {
    if (error.name === "NotFoundError") {
      return false;
    }
    throw error;
  }
}

async function writeOutput(directory, filename, blob) {
  const fileHandle = await directory.getFileHandle(filename, { create: true });
  const writable = await fileHandle.createWritable();
  try {
    await writable.write(blob);
    await writable.close();
  } catch (error) {
    try {
      await writable.abort();
    } catch (abortError) {
      console.warn("Could not discard an incomplete destination write.", abortError);
    }
    throw new Error("The Word document could not be saved to that folder.");
  }
}

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) {
    return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

updateConvertButton();
