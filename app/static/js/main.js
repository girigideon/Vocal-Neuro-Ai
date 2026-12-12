/**
 * VocalNeuro AI - Client-side Upload & Interface Interactions
 */

document.addEventListener("DOMContentLoaded", () => {
  initFileUpload();
  initFlashDismiss();
});

// Flash message dismiss
function initFlashDismiss() {
  const alerts = document.querySelectorAll(".flash-alert");
  alerts.forEach(alert => {
    setTimeout(() => {
      alert.style.transition = "opacity 0.4s ease, transform 0.4s ease";
      alert.style.opacity = "0";
      alert.style.transform = "translateY(-4px)";
      setTimeout(() => alert.remove(), 400);
    }, 4500);
  });
}

// File Upload & Dropzone
function initFileUpload() {
  const dropzone = document.getElementById("audio-dropzone");
  const fileInput = document.getElementById("audio-file-input");
  const uploadForm = document.getElementById("screening-upload-form");
  const previewContainer = document.getElementById("audio-preview-container");
  const audioPreview = document.getElementById("audio-preview");
  const selectedFileName = document.getElementById("selected-filename");
  const submitBtn = document.getElementById("submit-screen-btn");
  const loadingIndicator = document.getElementById("screening-loading");

  if (!dropzone || !fileInput) return;

  dropzone.addEventListener("click", () => fileInput.click());

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragover");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleSelectedFile(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleSelectedFile(e.target.files[0]);
    }
  });

  function handleSelectedFile(file) {
    if (!file) return;

    // Check size (max 25MB)
    if (file.size > 25 * 1024 * 1024) {
      alert("Selected audio file exceeds the 25MB maximum limit.");
      return;
    }

    if (selectedFileName) selectedFileName.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    if (previewContainer) previewContainer.style.display = "block";

    if (audioPreview) {
      const url = URL.createObjectURL(file);
      audioPreview.src = url;
    }

    if (submitBtn) {
      submitBtn.removeAttribute("disabled");
      submitBtn.classList.remove("btn-secondary");
      submitBtn.classList.add("btn-primary");
    }
  }

  if (uploadForm) {
    uploadForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const files = fileInput.files;
      if (!files || files.length === 0) {
        alert("Please select an audio file before initiating screening.");
        return;
      }

      const formData = new FormData();
      formData.append("audio_file", files[0]);

      if (submitBtn) submitBtn.style.display = "none";
      if (loadingIndicator) loadingIndicator.style.display = "block";

      try {
        const response = await fetch("/api/screen", {
          method: "POST",
          body: formData
        });

        const data = await response.json();
        if (data.success && data.redirect_url) {
          window.location.href = data.redirect_url;
        } else {
          alert(data.error || "Screening could not be completed. Please ensure a valid audio recording is provided.");
          if (submitBtn) submitBtn.style.display = "inline-flex";
          if (loadingIndicator) loadingIndicator.style.display = "none";
        }
      } catch (err) {
        console.error("Screening error:", err);
        alert("Network or server connection failed. Please retry.");
        if (submitBtn) submitBtn.style.display = "inline-flex";
        if (loadingIndicator) loadingIndicator.style.display = "none";
      }
    });
  }
}

// Accordion toggle for All 78 Acoustic Biomarkers
function initBiomarkerToggle() {
  const toggleBtn = document.getElementById("toggle-all-biomarkers");
  const tableContainer = document.getElementById("all-biomarkers-container");

  if (!toggleBtn || !tableContainer) return;

  toggleBtn.addEventListener("click", () => {
    const isHidden = tableContainer.style.display === "none";
    tableContainer.style.display = isHidden ? "block" : "none";
    toggleBtn.innerHTML = isHidden 
      ? "▲ Hide Extended Biomarker Table (78 Features)" 
      : "▼ View Complete 78-Dimensional Biomarker Breakdown";
  });
}

document.addEventListener("DOMContentLoaded", () => {
  initBiomarkerToggle();
});
