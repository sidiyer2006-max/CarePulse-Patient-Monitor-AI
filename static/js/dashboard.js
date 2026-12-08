/* If the session expires (or the server restarts with a new login), go back to the login page. */
(() => {
    const realFetch = window.fetch.bind(window);
    window.fetch = async (...args) => {
        const res = await realFetch(...args);
        if (res.status === 401) window.location.href = "/login";
        return res;
    };
})();

/**
 * CarePulse AI Patient Activity & Inactivity Monitor - Front-End Logic (v2.4)
 */

let isAudioMuted = false;
let audioContext = null;
let alarmBeepInterval = null;
let telemetryChart = null;

let lastCameraError = "";
let currentSourceIsDemo = true;
let currentCameraIndex = -1;

/** fetch() that gives up after `ms` so a slow server can never freeze the dashboard. */
async function apiFetch(url, options = {}, ms = 4000) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), ms);
    try {
        return await fetch(url, { ...options, signal: ctrl.signal, cache: "no-store" });
    } finally {
        clearTimeout(timer);
    }
}

let statusFailures = 0;
let lastFrameId = -1;
let lastFrameChange = Date.now();
let lastVideoReconnect = 0;

function reconnectVideo(reason) {
    const img = document.getElementById("videoFeed");
    if (!img || Date.now() - lastVideoReconnect < 3000) return;
    lastVideoReconnect = Date.now();
    console.info("Reconnecting video stream:", reason);
    img.src = "";                                   // drop the old connection first
    setTimeout(() => { img.src = `/video_feed?t=${Date.now()}`; }, 150);
    lastFrameChange = Date.now();
}

function setConnectionState(ok) {
    const pill = document.getElementById("systemStatusPill");
    const text = document.getElementById("systemStatusText");
    if (!pill || !text) return;
    if (ok) {
        pill.classList.add("active");
        text.textContent = "CONTINUOUS GUARD";
    } else {
        pill.classList.remove("active");
        text.textContent = "RECONNECTING...";
    }
}

function safeInit(fn) {
    try { fn(); } catch (e) { console.error(`${fn.name} failed:`, e); }
}

/** Run an async poller on an interval, never overlapping with itself. */
function poll(fn, ms) {
    let busy = false;
    const run = async () => {
        if (busy) return;
        busy = true;
        try { await fn(); } finally { busy = false; }
    };
    setInterval(run, ms);
    run();
}

function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, ch => (
        { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]
    ));
}

document.addEventListener("DOMContentLoaded", () => {
    safeInit(initClock);
    safeInit(initChart);
    safeInit(initAudio);
    safeInit(initEventListeners);
    safeInit(initVideoRecovery);
    fetchSettings();

    poll(fetchStatus, 500);
    poll(fetchSummary, 2000);
    poll(fetchActivities, 2000);
    poll(fetchHistory, 1200);
});

/* Re-connect the MJPEG stream if the connection drops (server restart, sleep, etc.) */
function initVideoRecovery() {
    const img = document.getElementById("videoFeed");
    img.addEventListener("error", () => setTimeout(() => reconnectVideo("error"), 1500));
    // Browsers pause streams in background tabs: restore it the moment the tab is visible again
    document.addEventListener("visibilitychange", () => {
        if (!document.hidden) { reconnectVideo("tab visible"); fetchStatus(); }
    });
    window.addEventListener("online", () => reconnectVideo("network back"));
    // Watchdog: if the frame counter stops advancing while the server is alive, reconnect
    setInterval(() => {
        if (!document.hidden && statusFailures === 0 && Date.now() - lastFrameChange > 6000) {
            reconnectVideo("stalled");
        }
    }, 2000);
}

/* ==========================================================================
   Live Clock
   ========================================================================== */
function initClock() {
    const clockEl = document.getElementById("liveClock");
    function updateClock() {
        const now = new Date();
        clockEl.textContent = now.toTimeString().split(" ")[0];
    }
    updateClock();
    setInterval(updateClock, 1000);
}

/* ==========================================================================
   Toast Notification System
   ========================================================================== */
function showToast(message, isError = false) {
    const toast = document.getElementById("appToast");
    const msg = document.getElementById("toastMsg");
    const icon = document.getElementById("toastIcon");

    msg.textContent = message;
    if (isError) {
        toast.style.borderColor = "var(--red)";
        icon.className = "fa-solid fa-circle-exclamation text-red";
    } else {
        toast.style.borderColor = "var(--cyan)";
        icon.className = "fa-solid fa-circle-check text-cyan";
    }

    toast.classList.remove("hidden");
    setTimeout(() => {
        toast.classList.add("hidden");
    }, 3500);
}

/* ==========================================================================
   Web Audio Synthesizer for Hospital Alarms
   ========================================================================== */
function unlockAudio() {
    try {
        if (!audioContext) {
            audioContext = new (window.AudioContext || window.webkitAudioContext)();
        }
        if (audioContext.state === "suspended") audioContext.resume();
    } catch (e) { /* audio not supported */ }
}

function initAudio() {
    ["click", "keydown", "touchstart"].forEach(evt =>
        document.addEventListener(evt, unlockAudio, { once: true, passive: true }));
    const audioBtn = document.getElementById("audioToggleBtn");
    const audioIcon = document.getElementById("audioIcon");

    audioBtn.addEventListener("click", () => {
        isAudioMuted = !isAudioMuted;
        if (isAudioMuted) {
            audioBtn.classList.add("muted");
            audioBtn.querySelector("span").textContent = "Sound: OFF";
            audioIcon.className = "fa-solid fa-volume-xmark";
            stopAlarmBeep();
        } else {
            audioBtn.classList.remove("muted");
            audioBtn.querySelector("span").textContent = "Sound: ON";
            audioIcon.className = "fa-solid fa-volume-high";
            if (!audioContext) {
                audioContext = new (window.AudioContext || window.webkitAudioContext)();
            }
        }
    });
}

function playMedicalBeep() {
    if (isAudioMuted) return;
    try {
        if (!audioContext) {
            audioContext = new (window.AudioContext || window.webkitAudioContext)();
        }
        if (audioContext.state === "suspended") {
            audioContext.resume();
        }

        const now = audioContext.currentTime;
        const osc1 = audioContext.createOscillator();
        const osc2 = audioContext.createOscillator();
        const gain = audioContext.createGain();

        osc1.type = "sine";
        osc1.frequency.setValueAtTime(880, now);
        osc1.frequency.setValueAtTime(659.25, now + 0.12);

        osc2.type = "triangle";
        osc2.frequency.setValueAtTime(440, now);

        gain.gain.setValueAtTime(0.35, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.35);

        osc1.connect(gain);
        osc2.connect(gain);
        gain.connect(audioContext.destination);

        osc1.start(now);
        osc2.start(now);
        osc1.stop(now + 0.38);
        osc2.stop(now + 0.38);
    } catch (e) {
        console.warn("Audio alert error:", e);
    }
}

function playChime() {
    if (isAudioMuted) return;
    try {
        if (!audioContext) {
            audioContext = new (window.AudioContext || window.webkitAudioContext)();
        }
        const now = audioContext.currentTime;
        const osc = audioContext.createOscillator();
        const gain = audioContext.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(523.25, now); // C5
        osc.frequency.exponentialRampToValueAtTime(783.99, now + 0.2); // G5
        gain.gain.setValueAtTime(0.3, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.5);
        osc.connect(gain);
        gain.connect(audioContext.destination);
        osc.start(now);
        osc.stop(now + 0.55);
    } catch (e) {}
}

function startAlarmBeep() {
    if (alarmBeepInterval) return;
    playMedicalBeep();
    alarmBeepInterval = setInterval(playMedicalBeep, 900);
}

function stopAlarmBeep() {
    if (alarmBeepInterval) {
        clearInterval(alarmBeepInterval);
        alarmBeepInterval = null;
    }
}

/* ==========================================================================
   Chart.js Telemetry Waveform
   ========================================================================== */
function initChart() {
    if (typeof Chart === "undefined") {
        console.warn("Chart.js not loaded - waveform disabled.");
        return;
    }
    const ctx = document.getElementById("motionChart").getContext("2d");

    const gradMotion = ctx.createLinearGradient(0, 0, 0, 220);
    gradMotion.addColorStop(0, "rgba(6, 182, 212, 0.4)");
    gradMotion.addColorStop(1, "rgba(6, 182, 212, 0.0)");

    telemetryChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [
                {
                    label: 'Motion Delta',
                    data: [],
                    borderColor: '#06b6d4',
                    backgroundColor: gradMotion,
                    borderWidth: 2,
                    tension: 0.35,
                    fill: true,
                    pointRadius: 0,
                    yAxisID: 'y'
                },
                {
                    label: 'Inactivity (s)',
                    data: [],
                    borderColor: '#f59e0b',
                    borderWidth: 2,
                    borderDash: [4, 4],
                    tension: 0.2,
                    fill: false,
                    pointRadius: 0,
                    yAxisID: 'y1'
                },
                {
                    label: 'Heart Rate (BPM)',
                    data: [],
                    borderColor: '#ef4444',
                    borderWidth: 1.5,
                    tension: 0.3,
                    fill: false,
                    pointRadius: 0,
                    yAxisID: 'y2'
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: false,
            interaction: {
                mode: 'index',
                intersect: false,
            },
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: 'rgba(13, 20, 36, 0.92)',
                    titleColor: '#e2e8f0',
                    bodyColor: '#94a3b8',
                    borderColor: '#1e293b',
                    borderWidth: 1
                }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.04)' },
                    ticks: { color: '#64748b', font: { size: 10 }, maxTicksLimit: 8 }
                },
                y: {
                    type: 'linear',
                    display: true,
                    position: 'left',
                    min: 0,
                    max: 15,
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#06b6d4', font: { size: 10 } }
                },
                y1: {
                    type: 'linear',
                    display: true,
                    position: 'right',
                    min: 0,
                    max: 30,
                    grid: { drawOnChartArea: false },
                    ticks: { color: '#f59e0b', font: { size: 10 } }
                },
                y2: {
                    type: 'linear',
                    display: false,
                    min: 50,
                    max: 130
                }
            }
        }
    });
}

/* ==========================================================================
   Telemetry Status Polling
   ========================================================================== */
async function fetchStatus() {
    try {
        const res = await apiFetch("/api/status");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const s = await res.json();
        if (statusFailures >= 3) reconnectVideo("server back");
        statusFailures = 0;
        setConnectionState(true);
        if (s.frame_id !== lastFrameId) { lastFrameId = s.frame_id; lastFrameChange = Date.now(); }
        updateUIWithStatus(s);
    } catch (err) {
        statusFailures++;
        if (statusFailures >= 3) setConnectionState(false);
        console.warn("Status error:", err);
    }
}

function updateUIWithStatus(s) {
    currentSourceIsDemo = !!s.is_demo_mode;
    currentCameraIndex = s.used_camera_index;
    if (s.camera_error && s.camera_error !== lastCameraError) {
        showToast(s.camera_error, true);
    }
    lastCameraError = s.camera_error || "";

    // Header & Tags
    document.getElementById("sourceText").textContent = s.is_demo_mode ? "Synthetic Clinical Simulation" : `Webcam #${s.used_camera_index} (AI Live)`;
    document.getElementById("fpsVal").textContent = s.fps.toFixed(1);
    const aiText = document.getElementById("aiText");
    if (aiText) {
        aiText.textContent = `AI ${s.is_gpu ? "GPU" : "CPU"} ${Number(s.analysis_fps || 0).toFixed(0)} fps`;
        document.getElementById("aiBadge").classList.toggle("gpu", !!s.is_gpu);
        document.getElementById("aiBadge").title = `AI device: ${s.device}`;
    }
    if (!s.is_demo_mode && s.capture_fps > 0 && s.capture_fps < 12 && !window.__lowFpsWarned) {
        window.__lowFpsWarned = true;
        showToast(`Camera delivers only ${s.capture_fps.toFixed(0)} fps - improve room lighting or close other apps using the camera.`, true);
    }
    document.getElementById("hudPatientTag").innerHTML = `<i class="fa-solid fa-user"></i> ${escapeHtml(s.patient_id)}`;
    document.getElementById("hudWardTag").innerHTML = `<i class="fa-solid fa-hospital"></i> ${escapeHtml(s.ward_id)}`;
    document.getElementById("hudPostureTag").innerHTML = `<i class="fa-solid fa-person-shelter"></i> ${escapeHtml(s.posture)}`;
    document.getElementById("hudAngleTag").innerHTML = `<i class="fa-solid fa-compass"></i> Tilt: ${s.torso_angle_deg}°`;

    // Patient Profile
    document.getElementById("patientIdText").textContent = s.patient_id;
    document.getElementById("patientNameText").textContent = s.patient_name;
    document.getElementById("patientAgeText").textContent = s.patient_age || 68;
    document.getElementById("conditionText").textContent = s.condition || "Observation";
    document.getElementById("wardIdText").textContent = s.ward_id;
    document.getElementById("roomBadge").textContent = s.room_id;

    // Quick Status Footer
    document.getElementById("qsInactivity").textContent = `${s.no_motion_duration_sec.toFixed(1)}s`;
    document.getElementById("qsMotion").textContent = s.motion_score.toFixed(2);
    document.getElementById("qsUptime").textContent = `${Math.floor(s.uptime_sec)}s`;

    // Motion bar
    const motionPercent = Math.min(100, (s.motion_score / 8.0) * 100);
    document.getElementById("hudMotionMeter").style.width = `${motionPercent}%`;
    document.getElementById("motionBarFill").style.width = `${motionPercent}%`;
    document.getElementById("motionScoreVal").textContent = s.motion_score.toFixed(2);

    // Inactivity box
    document.getElementById("inactivityVal").textContent = `${s.no_motion_duration_sec.toFixed(1)}s`;
    document.getElementById("threshHint").textContent = `${s.no_motion_alert_seconds}s`;

    // Posture Card (Accurate Sitting vs Lying vs Standing)
    const postureValEl = document.getElementById("postureValue");
    const postureIconEl = document.getElementById("postureIcon");
    const postureIconWrap = document.getElementById("postureIconWrap");
    const postureConfBadge = document.getElementById("postureConfBadge");
    const torsoAngleText = document.getElementById("torsoAngleText");

    postureValEl.textContent = s.posture;
    torsoAngleText.textContent = `${s.torso_angle_deg}°`;
    postureConfBadge.textContent = `${s.posture_confidence}% Conf`;

    if (s.posture === "Sitting" || s.posture.includes("Sit")) {
        postureIconEl.className = "fa-solid fa-chair text-cyan";
        postureIconWrap.style.background = "rgba(6, 182, 212, 0.15)";
    } else if (s.posture === "Lying Down" || s.posture.includes("Lying")) {
        postureIconEl.className = "fa-solid fa-bed text-emerald";
        postureIconWrap.style.background = "rgba(16, 185, 129, 0.15)";
    } else if (s.posture === "Standing") {
        postureIconEl.className = "fa-solid fa-person text-indigo";
        postureIconWrap.style.background = "rgba(99, 102, 241, 0.15)";
    } else {
        postureIconEl.className = "fa-solid fa-person-walking-arrow-right text-amber";
        postureIconWrap.style.background = "rgba(245, 158, 11, 0.15)";
    }

    // Vitals
    document.getElementById("heartRateVal").textContent = s.heart_rate_bpm;
    document.getElementById("spo2Val").textContent = `${s.spo2_percent}%`;
    document.getElementById("respVal").textContent = s.respiration_rate;

    // Clinical Flags
    setFlagState("staffFlag", s.staff_present);
    setFlagState("mealFlag", s.meal_activity);
    setFlagState("restFlag", s.rest_phase);
    setFlagState("sleepFlag", s.sleep_phase_true);

    // Emergency Alarms (Inactivity or Fall)
    const banner = document.getElementById("emergencyBanner");
    const safetyPill = document.getElementById("safetyPill");
    const qsAlarmStatus = document.getElementById("qsAlarmStatus");
    const inactivityBox = document.getElementById("inactivityBox");
    const alarmHeading = document.getElementById("alarmHeading");

    if (s.alarm_triggered || s.fall_detected) {
        banner.classList.remove("hidden");
        if (s.fall_detected) {
            alarmHeading.textContent = "EMERGENCY: SUDDEN FALL / COLLAPSE DETECTED!";
        } else {
            alarmHeading.textContent = "CRITICAL INACTIVITY ALARM TRIGGERED";
        }
        document.getElementById("alarmDurationText").textContent = `${s.no_motion_duration_sec.toFixed(1)}s`;
        document.getElementById("alarmThresholdText").textContent = `${s.no_motion_alert_seconds}s`;

        safetyPill.textContent = "CRITICAL ALERT";
        safetyPill.className = "safety-pill alarm";

        qsAlarmStatus.innerHTML = `<span class="badge badge-danger">EMERGENCY</span>`;
        inactivityBox.classList.add("alarm-border");

        startAlarmBeep();
    } else {
        banner.classList.add("hidden");
        stopAlarmBeep();

        inactivityBox.classList.remove("alarm-border");
        if (s.alarm_acknowledged) {
            safetyPill.textContent = "SILENCED";
            safetyPill.className = "safety-pill";
            qsAlarmStatus.innerHTML = `<span class="badge badge-warning">SILENCED</span>`;
        } else {
            safetyPill.textContent = "NORMAL";
            safetyPill.className = "safety-pill";
            qsAlarmStatus.innerHTML = `<span class="badge badge-success">STABLE</span>`;
        }
    }
}

function setFlagState(elementId, isActive) {
    const el = document.getElementById(elementId);
    if (!el) return;
    if (isActive) {
        el.classList.add("active");
    } else {
        el.classList.remove("active");
    }
}

/* ==========================================================================
   Summary Statistics
   ========================================================================== */
async function fetchSummary() {
    try {
        const res = await apiFetch("/api/summary");
        if (!res.ok) return;
        const d = await res.json();

        document.getElementById("statStaffVisits").textContent = d.staff_checkup_count || 0;
        document.getElementById("statMealIntakes").textContent = d.food_intake_count || 0;
        document.getElementById("statSleepPhases").textContent = d.sleep_phase_count || 0;
        document.getElementById("statAlarmEvents").textContent = d.no_motion_alarm_events || 0;
        document.getElementById("statFallEvents").textContent = d.fall_events || 0;
        document.getElementById("statNurseCalls").textContent = d.nurse_calls_count || 0;

        const totalSec = Math.floor(d.total_sleep_duration_sec || 0);
        const mins = Math.floor(totalSec / 60);
        const secs = totalSec % 60;
        document.getElementById("statTotalSleep").textContent = `${mins} min ${secs} sec`;
    } catch (err) {
        console.warn("Summary error:", err);
    }
}

/* ==========================================================================
   Activity Events Table
   ========================================================================== */
async function fetchActivities() {
    try {
        const res = await apiFetch("/api/activities");
        if (!res.ok) return;
        const list = await res.json();
        const tbody = document.getElementById("activityTableBody");

        if (!list || list.length === 0) {
            tbody.innerHTML = `<tr><td colspan="9" class="text-center text-muted">Awaiting activity events...</td></tr>`;
            return;
        }

        const reversed = [...list].reverse();
        tbody.innerHTML = reversed.map(item => {
            let badgeClass = "badge-info";
            let icon = "fa-bell";
            let label = escapeHtml(item.event_type);

            if (item.event_type === "no_motion_alarm") {
                badgeClass = "badge-danger";
                icon = "fa-triangle-exclamation";
                label = "Inactivity Alarm";
            } else if (item.event_type === "fall_detected") {
                badgeClass = "badge-danger";
                icon = "fa-person-falling";
                label = "Fall / Collapse";
            } else if (item.event_type === "nurse_call") {
                badgeClass = "badge-warning";
                icon = "fa-bell";
                label = "Nurse Call Request";
            } else if (item.event_type === "staff_checkup") {
                badgeClass = "badge-purple";
                icon = "fa-user-nurse";
                label = "Staff Checkup";
            } else if (item.event_type === "food_intake") {
                badgeClass = "badge-success";
                icon = "fa-utensils";
                label = "Food / Drink";
            } else if (item.event_type === "sleep_phase") {
                badgeClass = "badge-info";
                icon = "fa-moon";
                label = "Sleep Phase";
            }

            return `
                <tr>
                    <td class="font-mono text-muted">${escapeHtml(item.timestamp || "--:--:--")}</td>
                    <td><span class="badge ${badgeClass}"><i class="fa-solid ${icon}"></i> ${label}</span></td>
                    <td class="font-mono">${escapeHtml(item.patient_id)}</td>
                    <td>${escapeHtml(item.ward_id)} / ${escapeHtml(item.camera_id)}</td>
                    <td class="font-mono">${item.start_sec}s</td>
                    <td class="font-mono">${item.end_sec}s</td>
                    <td class="font-mono">${item.duration_sec}s</td>
                    <td><span class="text-cyan font-mono">${((Number(item.confidence) || 0) * 100).toFixed(0)}%</span></td>
                    <td><span class="badge badge-success">RECORDED</span></td>
                </tr>
            `;
        }).join("");
    } catch (err) {
        console.warn("Activities error:", err);
    }
}

/* ==========================================================================
   Telemetry History for Chart
   ========================================================================== */
async function fetchHistory() {
    if (!telemetryChart) return;
    try {
        const res = await apiFetch("/api/history");
        if (!res.ok) return;
        const history = await res.json();
        if (!history || history.length === 0) return;

        telemetryChart.data.labels = history.map(h => h.time);
        telemetryChart.data.datasets[0].data = history.map(h => h.motion);
        telemetryChart.data.datasets[1].data = history.map(h => h.no_motion_sec);
        telemetryChart.data.datasets[2].data = history.map(h => h.heart_rate || 72);
        telemetryChart.update();
    } catch (err) {
        console.warn("History error:", err);
    }
}

/* ==========================================================================
   User Interactions & Modal Handlers
   ========================================================================= */
function initEventListeners() {
    // Acknowledge Alarm
    document.getElementById("ackAlarmBtn").addEventListener("click", async () => {
        try {
            await fetch("/api/alarm/acknowledge", { method: "POST" });
            stopAlarmBeep();
            document.getElementById("emergencyBanner").classList.add("hidden");
            showToast("Critical alert silenced & acknowledged by operator.");
        } catch (e) {
            console.error(e);
        }
    });

    // Nurse Call Button
    document.getElementById("nurseCallBtn").addEventListener("click", async () => {
        try {
            await fetch("/api/nurse_call", { method: "POST" });
            playChime();
            showToast("Nurse Call Dispatched to Central Station!");
            fetchSummary();
            fetchActivities();
        } catch (e) {
            console.error(e);
        }
    });

    // Camera Snapshot Button
    document.getElementById("snapshotBtn").addEventListener("click", async () => {
        try {
            const res = await fetch("/api/snapshot", { method: "POST" });
            const data = await res.json();
            if (!data.success) {
                showToast(data.message || "Snapshot failed.", true);
                return;
            }
            if (data.success) {
                showToast(`Snapshot captured: ${data.filename}`);
                // Trigger download
                const link = document.createElement("a");
                link.href = data.url;
                link.download = data.filename;
                document.body.appendChild(link);
                link.click();
                document.body.removeChild(link);
            }
        } catch (e) {
            showToast("Failed to capture snapshot.", true);
        }
    });

    // Toggle Skeleton Overlay
    const skelBtn = document.getElementById("skeletonToggleBtn");
    skelBtn.addEventListener("click", async () => {
        try {
            const res = await fetch("/api/skeleton/toggle", { method: "POST" });
            const d = await res.json();
            skelBtn.innerHTML = `<i class="fa-solid fa-bone"></i> Skeleton: ${d.show_skeleton ? 'ON' : 'OFF'}`;
            showToast(`Skeletal Pose Rendering: ${d.show_skeleton ? 'ENABLED' : 'DISABLED'}`);
        } catch (e) {
            console.error(e);
        }
    });

    // Refresh Summary
    document.getElementById("refreshSummaryBtn").addEventListener("click", () => {
        fetchSummary();
        showToast("Clinical summary refreshed.");
    });

    // Fullscreen
    const fullScreenBtn = document.getElementById("fullScreenBtn");
    const videoWrapper = document.getElementById("videoWrapper");
    fullScreenBtn.addEventListener("click", () => {
        if (!document.fullscreenElement) {
            videoWrapper.requestFullscreen().catch(err => console.warn(err));
        } else {
            document.exitFullscreen();
        }
    });

    // Toggle Camera / Demo Mode
    document.getElementById("toggleModeBtn").addEventListener("click", async () => {
        const nextMode = currentSourceIsDemo ? "camera" : "demo";
        showToast(nextMode === "camera" ? "Opening webcam..." : "Switching to simulation...");
        try {
            const res = await fetch("/api/camera/mode", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ mode: nextMode, index: 0 })
            });
            const d = await res.json();
            lastCameraError = d.success ? "" : (d.message || "");
            showToast(d.message || `Switched input mode to: ${nextMode.toUpperCase()}`, !d.success);
            fetchStatus();
        } catch (e) {
            showToast("Could not reach the server.", true);
        }
    });

    // Settings Modal
    const modal = document.getElementById("settingsModal");
    const openSettingsBtn = document.getElementById("openSettingsBtn");
    const closeSettingsBtn = document.getElementById("closeSettingsModal");
    const cancelSettingsBtn = document.getElementById("cancelSettingsBtn");

    const closeModal = () => modal.classList.add("hidden");
    openSettingsBtn.addEventListener("click", async () => {
        await fetchSettings();
        const wanted = currentSourceIsDemo ? "demo" : String(Math.max(0, currentCameraIndex));
        const radio = document.querySelector(`input[name="videoSource"][value="${wanted}"]`);
        if (radio) radio.checked = true;
        modal.classList.remove("hidden");
    });
    closeSettingsBtn.addEventListener("click", closeModal);
    cancelSettingsBtn.addEventListener("click", closeModal);
    modal.addEventListener("click", (e) => { if (e.target === modal) closeModal(); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeModal(); });

    const noMotionRange = document.getElementById("cfgNoMotionSeconds");
    const noMotionVal = document.getElementById("cfgNoMotionVal");
    noMotionRange.addEventListener("input", (e) => {
        noMotionVal.textContent = `${e.target.value}s`;
    });

    const motionThreshRange = document.getElementById("cfgMotionThreshold");
    const motionThreshVal = document.getElementById("cfgMotionThreshVal");
    motionThreshRange.addEventListener("input", (e) => {
        motionThreshVal.textContent = parseFloat(e.target.value).toFixed(1);
    });

    const form = document.getElementById("settingsForm");
    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const payload = {
            patient_id: document.getElementById("cfgPatientId").value,
            patient_name: document.getElementById("cfgPatientName").value,
            patient_age: parseInt(document.getElementById("cfgPatientAge").value, 10) || 0,
            condition: document.getElementById("cfgCondition").value,
            ward_id: document.getElementById("cfgWardId").value,
            room_id: document.getElementById("cfgRoomId").value,
            camera_angle: document.querySelector('input[name="cameraAngle"]:checked').value,
            no_motion_alert_seconds: parseFloat(noMotionRange.value),
            motion_threshold: parseFloat(motionThreshRange.value)
        };

        const selectedSource = document.querySelector('input[name="videoSource"]:checked').value;

        try {
            const res = await fetch("/api/settings", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            if (!res.ok) {
                const bad = await res.json().catch(() => ({}));
                showToast(bad.message || "Settings were rejected by the server.", true);
                return;
            }

            // Only touch the camera if the chosen source actually changed
            const sourceChanged = selectedSource === "demo"
                ? !currentSourceIsDemo
                : (currentSourceIsDemo || parseInt(selectedSource) !== currentCameraIndex);
            let sourceMsg = "";
            let sourceOk = true;
            if (sourceChanged) {
                const body = selectedSource === "demo"
                    ? { mode: "demo" }
                    : { mode: "camera", index: parseInt(selectedSource) };
                const camRes = await fetch("/api/camera/mode", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(body)
                });
                const camData = await camRes.json();
                sourceOk = !!camData.success;
                sourceMsg = camData.message || "";
                lastCameraError = sourceOk ? "" : sourceMsg;
            }

            closeModal();
            fetchStatus();
            if (sourceOk) {
                showToast("Settings calibrated & applied successfully!");
            } else {
                showToast(sourceMsg || "Settings saved, but the camera could not be opened.", true);
            }
        } catch (err) {
            console.error(err);
            showToast("Failed to save settings.", true);
        }
    });
}

async function fetchSettings() {
    try {
        const res = await apiFetch("/api/settings");
        if (!res.ok) return;
        const data = await res.json();

        document.getElementById("cfgPatientId").value = data.patient_id || "P001";
        document.getElementById("cfgPatientName").value = data.patient_name || "Eleanor Vance";
        document.getElementById("cfgPatientAge").value = data.patient_age || 68;
        document.getElementById("cfgCondition").value = data.condition || "Post-Op Cardiac Observation";
        document.getElementById("cfgWardId").value = data.ward_id || "WARD-A";
        document.getElementById("cfgRoomId").value = data.room_id || "Room 304 - Bed 2";

        const noMotion = data.no_motion_alert_seconds || 10;
        document.getElementById("cfgNoMotionSeconds").value = noMotion;
        document.getElementById("cfgNoMotionVal").textContent = `${noMotion}s`;

        const motionThresh = data.motion_threshold || 2.0;
        document.getElementById("cfgMotionThreshold").value = motionThresh;
        document.getElementById("cfgMotionThreshVal").textContent = parseFloat(motionThresh).toFixed(1);

        if (data.camera_angle === "overhead") {
            document.getElementById("angleOverhead").checked = true;
        } else {
            document.getElementById("angleDesk").checked = true;
        }
    } catch (e) {
        console.warn("Settings fetch error:", e);
    }
}
