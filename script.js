/**
 * NeuroScan AI — Brain Tumor Detection System
 * Frontend JavaScript Controller
 */

const API_BASE = window.location.origin;

// ── State ──────────────────────────────────────────────────────────────
let selectedFile = null;
let isAnalyzing = false;

// ── DOM Elements ───────────────────────────────────────────────────────
const elements = {
    fileInput: document.getElementById('file-input'),
    uploadZone: document.getElementById('upload-zone'),
    browseBtn: document.getElementById('browse-btn'),
    previewContainer: document.getElementById('preview-container'),
    previewImage: document.getElementById('preview-image'),
    clearBtn: document.getElementById('clear-btn'),
    analyzeBtn: document.getElementById('analyze-btn'),
    resultsPanel: document.getElementById('results-panel'),
    predictionCard: document.getElementById('prediction-card'),
    resultIcon: document.getElementById('result-icon'),
    resultTitle: document.getElementById('result-title'),
    resultSubtitle: document.getElementById('result-subtitle'),
    confidenceValue: document.getElementById('confidence-value'),
    confidenceFill: document.getElementById('confidence-fill'),
    resultDescription: document.getElementById('result-description'),
    probabilities: document.getElementById('probabilities'),
    gradcamCard: document.getElementById('gradcam-card'),
    gradcamImage: document.getElementById('gradcam-image'),
    graphsGrid: document.getElementById('graphs-grid'),
    modelStatus: document.getElementById('model-status'),
    lightbox: document.getElementById('lightbox'),
    lightboxImage: document.getElementById('lightbox-image'),
    lightboxCaption: document.getElementById('lightbox-caption'),
    lightboxClose: document.getElementById('lightbox-close'),
    lightboxCloseBtn: document.getElementById('lightbox-close-btn'),
};

// ── Initialization ────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    initUpload();
    initNavigation();
    checkHealth();
    loadGraphs();
});

// ── Navigation ────────────────────────────────────────────────────────
function initNavigation() {
    const links = document.querySelectorAll('.nav-link');
    links.forEach(link => {
        link.addEventListener('click', (e) => {
            links.forEach(l => l.classList.remove('active'));
            link.classList.add('active');
        });
    });

    // Scroll-based nav highlighting
    const sections = ['upload-section', 'graphs-section', 'about-section'];
    window.addEventListener('scroll', () => {
        const scrollY = window.scrollY + 150;
        sections.forEach(id => {
            const section = document.getElementById(id);
            if (section) {
                const top = section.offsetTop;
                const height = section.offsetHeight;
                if (scrollY >= top && scrollY < top + height) {
                    links.forEach(l => l.classList.remove('active'));
                    const activeLink = document.querySelector(`.nav-link[href="#${id}"]`);
                    if (activeLink) activeLink.classList.add('active');
                }
            }
        });
    });
}

// ── Health Check ──────────────────────────────────────────────────────
async function checkHealth() {
    const statusDot = elements.modelStatus.querySelector('.status-dot');
    const statusText = elements.modelStatus.querySelector('.status-text');

    try {
        const response = await fetch(`${API_BASE}/api/health`);
        const data = await response.json();

        if (data.model_loaded) {
            statusDot.className = 'status-dot online';
            statusText.textContent = 'Model Ready';
        } else {
            statusDot.className = 'status-dot offline';
            statusText.textContent = 'No Model';
        }
    } catch (error) {
        statusDot.className = 'status-dot offline';
        statusText.textContent = 'Offline';
    }
}

// ── File Upload ───────────────────────────────────────────────────────
function initUpload() {
    // Click to browse
    elements.uploadZone.addEventListener('click', () => elements.fileInput.click());
    elements.browseBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        elements.fileInput.click();
    });

    // File selected
    elements.fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    // Drag and drop
    elements.uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        elements.uploadZone.classList.add('drag-over');
    });

    elements.uploadZone.addEventListener('dragleave', () => {
        elements.uploadZone.classList.remove('drag-over');
    });

    elements.uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        elements.uploadZone.classList.remove('drag-over');
        if (e.dataTransfer.files.length > 0) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    // Clear button
    elements.clearBtn.addEventListener('click', clearUpload);

    // Analyze button
    elements.analyzeBtn.addEventListener('click', analyzeScan);

    // Lightbox
    elements.lightboxClose.addEventListener('click', closeLightbox);
    elements.lightboxCloseBtn.addEventListener('click', closeLightbox);
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') closeLightbox();
    });
}

function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        showNotification('Please upload an image file (JPEG, PNG)', 'error');
        return;
    }

    selectedFile = file;

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        elements.previewImage.src = e.target.result;
        elements.uploadZone.style.display = 'none';
        elements.previewContainer.style.display = 'block';
    };
    reader.readAsDataURL(file);

    // Hide previous results
    elements.resultsPanel.style.display = 'none';
}

function clearUpload() {
    selectedFile = null;
    elements.fileInput.value = '';
    elements.uploadZone.style.display = 'block';
    elements.previewContainer.style.display = 'none';
    elements.resultsPanel.style.display = 'none';
}

// ── Analysis ──────────────────────────────────────────────────────────
async function analyzeScan() {
    if (!selectedFile || isAnalyzing) return;

    isAnalyzing = true;
    const btnContent = elements.analyzeBtn.querySelector('.btn-content');
    const btnLoading = elements.analyzeBtn.querySelector('.btn-loading');
    btnContent.style.display = 'none';
    btnLoading.style.display = 'flex';
    elements.analyzeBtn.disabled = true;

    try {
        const formData = new FormData();
        formData.append('file', selectedFile);

        const response = await fetch(`${API_BASE}/api/predict`, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Prediction failed');
        }

        const data = await response.json();
        displayResults(data);

    } catch (error) {
        console.error('Analysis error:', error);
        showNotification(error.message || 'Failed to analyze image', 'error');
    } finally {
        isAnalyzing = false;
        btnContent.style.display = 'flex';
        btnLoading.style.display = 'none';
        elements.analyzeBtn.disabled = false;
    }
}

// ── Display Results ───────────────────────────────────────────────────
function displayResults(data) {
    elements.resultsPanel.style.display = 'flex';

    // Prediction card
    const icons = {
        'Glioma Tumor': '🔴',
        'Meningioma Tumor': '🟡',
        'No Tumor': '✅',
        'Pituitary Tumor': '🟣'
    };

    elements.resultIcon.textContent = icons[data.prediction] || '🔬';
    elements.resultTitle.textContent = data.prediction;
    elements.resultSubtitle.textContent = data.tumor_detected
        ? '⚠️ Tumor Detected — Please consult a medical professional'
        : '✓ No tumor detected in this scan';

    // Confidence
    const confidence = data.confidence;
    elements.confidenceValue.textContent = `${confidence.toFixed(1)}%`;

    // Animate confidence bar
    setTimeout(() => {
        elements.confidenceFill.style.width = `${confidence}%`;
        elements.confidenceFill.className = 'confidence-fill';
        if (confidence >= 80) elements.confidenceFill.classList.add('high');
        else if (confidence >= 50) elements.confidenceFill.classList.add('medium');
        else elements.confidenceFill.classList.add('low');
    }, 100);

    // Prediction card style
    elements.predictionCard.className = 'result-card prediction-card';
    if (data.tumor_detected) {
        elements.predictionCard.classList.add('tumor-detected');
    } else {
        elements.predictionCard.classList.add('no-tumor');
    }

    // Description
    elements.resultDescription.textContent = data.description;

    // Probabilities
    displayProbabilities(data.class_probabilities);

    // Grad-CAM
    if (data.gradcam) {
        elements.gradcamCard.style.display = 'block';
        elements.gradcamImage.src = `data:image/png;base64,${data.gradcam}`;
    } else {
        elements.gradcamCard.style.display = 'none';
    }

    // Scroll to results
    elements.resultsPanel.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function displayProbabilities(probs) {
    const colors = {
        'Glioma Tumor': 'class-0',
        'Meningioma Tumor': 'class-1',
        'No Tumor': 'class-2',
        'Pituitary Tumor': 'class-3'
    };

    // Sort by probability
    const sorted = Object.entries(probs).sort((a, b) => b[1] - a[1]);

    elements.probabilities.innerHTML = sorted.map(([name, value]) => `
        <div class="prob-item">
            <div class="prob-header">
                <span class="prob-name">${name}</span>
                <span class="prob-value">${value.toFixed(1)}%</span>
            </div>
            <div class="prob-bar">
                <div class="prob-fill ${colors[name] || 'class-0'}" 
                     style="width: 0%"
                     data-width="${value}"></div>
            </div>
        </div>
    `).join('');

    // Animate bars
    setTimeout(() => {
        document.querySelectorAll('.prob-fill').forEach(fill => {
            fill.style.width = `${fill.dataset.width}%`;
        });
    }, 200);
}

// ── Graphs ─────────────────────────────────────────────────────────────
async function loadGraphs() {
    try {
        const response = await fetch(`${API_BASE}/api/graphs`);
        const data = await response.json();

        if (data.graphs && data.graphs.length > 0) {
            elements.graphsGrid.innerHTML = data.graphs.map(graph => `
                <div class="graph-card" onclick="openLightbox('${graph.url}', '${graph.name}')">
                    <img src="${graph.url}" alt="${graph.name}" loading="lazy">
                    <p class="graph-card-title">${graph.name}</p>
                </div>
            `).join('');
        }
    } catch (error) {
        console.log('Graphs not available:', error.message);
    }
}

// ── Lightbox ──────────────────────────────────────────────────────────
function openLightbox(src, caption) {
    elements.lightboxImage.src = src;
    elements.lightboxCaption.textContent = caption;
    elements.lightbox.style.display = 'flex';
    document.body.style.overflow = 'hidden';
}

function closeLightbox() {
    elements.lightbox.style.display = 'none';
    document.body.style.overflow = '';
}

// ── Notifications ─────────────────────────────────────────────────────
function showNotification(message, type = 'info') {
    const notification = document.createElement('div');
    notification.style.cssText = `
        position: fixed;
        top: 90px;
        right: 20px;
        z-index: 3000;
        padding: 14px 24px;
        border-radius: 12px;
        font-family: 'Inter', sans-serif;
        font-size: 0.9rem;
        font-weight: 500;
        color: white;
        max-width: 400px;
        backdrop-filter: blur(20px);
        border: 1px solid;
        animation: slideInNotification 0.3s ease;
        cursor: pointer;
    `;

    if (type === 'error') {
        notification.style.background = 'rgba(239, 68, 68, 0.15)';
        notification.style.borderColor = 'rgba(239, 68, 68, 0.4)';
        notification.style.color = '#fca5a5';
    } else if (type === 'success') {
        notification.style.background = 'rgba(16, 185, 129, 0.15)';
        notification.style.borderColor = 'rgba(16, 185, 129, 0.4)';
        notification.style.color = '#6ee7b7';
    } else {
        notification.style.background = 'rgba(0, 212, 255, 0.15)';
        notification.style.borderColor = 'rgba(0, 212, 255, 0.4)';
        notification.style.color = '#67e8f9';
    }

    notification.textContent = message;
    notification.addEventListener('click', () => notification.remove());
    document.body.appendChild(notification);

    // Add animation keyframes if not already present
    if (!document.getElementById('notification-styles')) {
        const style = document.createElement('style');
        style.id = 'notification-styles';
        style.textContent = `
            @keyframes slideInNotification {
                from { opacity: 0; transform: translateX(30px); }
                to { opacity: 1; transform: translateX(0); }
            }
        `;
        document.head.appendChild(style);
    }

    setTimeout(() => {
        notification.style.opacity = '0';
        notification.style.transform = 'translateX(30px)';
        notification.style.transition = 'all 0.3s ease';
        setTimeout(() => notification.remove(), 300);
    }, 4000);
}
