import {
  PoseLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/vision_bundle.mjs";

let poseLandmarker = null;
let lastVideoTime = -1;

// PC 버전(src/vision.py)과 동일한 몸통/팔/다리 연결선 (얼굴 제외)
const POSE_CONNECTIONS = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], // 어깨, 팔꿈치, 손목
  [11, 23], [12, 24], [23, 24],                     // 몸통
  [23, 25], [25, 27], [24, 26], [26, 28],           // 골반, 무릎, 발목
];

async function initPoseLandmarker() {
  try {
    setStatus("AI 로딩 중...");
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
    );
    poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numPoses: 1,
    });
    setStatus("AI 준비 완료");
  } catch (err) {
    console.error("MediaPipe 초기화 실패:", err);
    setStatus("AI 로드 실패");
  }
}

function calcAngle(a, b, c) {
  const rad = Math.atan2(c.y - b.y, c.x - b.x) - Math.atan2(a.y - b.y, a.x - b.x);
  let angle = Math.abs((rad * 180) / Math.PI);
  if (angle > 180) angle = 360 - angle;
  return angle;
}

function drawPoseOverlay(landmarks, w, h) {
  if (!landmarks || landmarks.length === 0) return;

  ctx.save();
  // 전면 카메라(거울 모드)일 때 좌표 좌우 반전 맞춤
  if (facingMode === "user") {
    ctx.translate(w, 0);
    ctx.scale(-1, 1);
  }

  // 1. 뼈대 선 그리기 (라임색)
  ctx.strokeStyle = "#C8FF00";
  ctx.lineWidth = 4;
  ctx.lineCap = "round";
  for (const [s, e] of POSE_CONNECTIONS) {
    const start = landmarks[s];
    const end = landmarks[e];
    if (start && end && start.visibility > 0.5 && end.visibility > 0.5) {
      ctx.beginPath();
      ctx.moveTo(start.x * w, start.y * h);
      ctx.lineTo(end.x * w, end.y * h);
      ctx.stroke();
    }
  }

  // 2. 관절 점 그리기 (얼굴 0~10번 제외)
  ctx.fillStyle = "#FFFFFF";
  for (let i = 11; i < landmarks.length; i++) {
    const lm = landmarks[i];
    if (lm && lm.visibility > 0.5) {
      ctx.beginPath();
      ctx.arc(lm.x * w, lm.y * h, 5, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  ctx.restore();

  // 3. 오른쪽 팔꿈치 각도 텍스트 표시
  const sh = landmarks[12], el = landmarks[14], wr = landmarks[16];
  if (sh && el && wr && sh.visibility > 0.5 && el.visibility > 0.5 && wr.visibility > 0.5) {
    const deg = Math.round(calcAngle(sh, el, wr));
    const tx = facingMode === "user" ? (1 - el.x) * w : el.x * w;
    const ty = el.y * h;
    ctx.font = "bold 20px sans-serif";
    ctx.fillStyle = "#C8FF00";
    ctx.strokeStyle = "#0B0D12";
    ctx.lineWidth = 4;
    ctx.strokeText(`${deg}°`, tx + 10, ty);
    ctx.fillText(`${deg}°`, tx + 10, ty);
  }
}
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const statusBadge = document.getElementById("statusBadge");
const overlayMsg = document.getElementById("overlayMsg");

const btnStart = document.getElementById("btnStart");
const btnDelay = document.getElementById("btnDelay");
const btnPause = document.getElementById("btnPause");
const btnFlip = document.getElementById("btnFlip");
const btnBeepRec = document.getElementById("btnBeepRec");
const btnReplay = document.getElementById("btnReplay");
const btnSave = document.getElementById("btnSave");

let stream = null;
let facingMode = "user"; // "user" (전면 거울) | "environment" (후면)
let delayEnabled = true;
let paused = false;
let animId = null;

// 3초 지연 버퍼 (30fps 기준 약 90프레임)
const DELAY_SECONDS = 3;
const MAX_BUFFER_FRAMES = DELAY_SECONDS * 30;
let frameBuffer = [];

// 프레임 복사 전용 오프스크린 캔버스
const offscreen = document.createElement("canvas");
const offCtx = offscreen.getContext("2d");

function setStatus(text) {
  statusBadge.textContent = text;
}

async function startCamera() {
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
  }

  frameBuffer = [];
  paused = false;
  btnPause.textContent = "일시정지";
  btnPause.classList.remove("active");

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: facingMode,
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });

    video.srcObject = stream;
    await video.play();

    // 캔버스 해상도 맞추기
    canvas.width = video.videoWidth || 1280;
    canvas.height = video.videoHeight || 720;
    offscreen.width = canvas.width;
    offscreen.height = canvas.height;

    overlayMsg.style.display = "none";
    btnDelay.disabled = false;
    btnPause.disabled = false;
    btnFlip.disabled = false;
    btnBeepRec.disabled = false;
    btnStart.textContent = "카메라 재시작";

    setStatus(delayEnabled ? `DELAY ${DELAY_SECONDS}s` : "LIVE");

    if (animId) cancelAnimationFrame(animId);
    renderLoop();
  } catch (err) {
    overlayMsg.style.display = "block";
    overlayMsg.textContent = "카메라 권한이 필요하거나 지원되지 않는 환경입니다.";
    setStatus("오류");
    console.error("카메라 실행 오류:", err);
  }
}

function renderLoop() {
  const w = canvas.width;
  const h = canvas.height;

  // [A] 녹화본 재생(0.5배속 슬로모션 반복) 모드일 때
  if (isReplaying && beepRecFrames.length > 0) {
    const now = performance.now();
    // 0.5배속 = 약 66ms마다 다음 프레임으로 이동 (원래 30fps는 33ms)
    if (now - lastReplayTick >= 66) {
      lastReplayTick = now;
      replayIndex = (replayIndex + 1) % beepRecFrames.length;
    }
    const item = beepRecFrames[replayIndex];
    ctx.putImageData(item.image, 0, 0);
    if (item.landmarks) {
      drawPoseOverlay(item.landmarks, w, h);
    }
    setStatus(`REPLAY 0.5x (${replayIndex + 1}/${beepRecFrames.length})`);
    animId = requestAnimationFrame(renderLoop);
    return;
  }

  // [B] 일반 실시간 / 3초 지연 거울 / 녹화 모드
  if (!paused && video.readyState >= 2) {
    offCtx.save();
    if (facingMode === "user") {
      offCtx.translate(w, 0);
      offCtx.scale(-1, 1);
    }
    offCtx.drawImage(video, 0, 0, w, h);
    offCtx.restore();

    let currentLandmarks = null;
    if (poseLandmarker && video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      const result = poseLandmarker.detectForVideo(video, performance.now());
      if (result.landmarks && result.landmarks.length > 0) {
        currentLandmarks = result.landmarks[0];
      }
    }

    const snapshot = offCtx.getImageData(0, 0, w, h);
    frameBuffer.push({ image: snapshot, landmarks: currentLandmarks });
    if (frameBuffer.length > MAX_BUFFER_FRAMES) {
      frameBuffer.shift();
    }

    // 비프음 6초 녹화 중이면 프레임 저장
    if (isBeepRecording) {
      beepRecFrames.push({ image: snapshot, landmarks: currentLandmarks });
      const remain = Math.max(0, (beepRecEndTime - performance.now()) / 1000);
      btnBeepRec.textContent = `녹화 중... ${remain.toFixed(1)}s`;
      if (performance.now() >= beepRecEndTime) {
        isBeepRecording = false;
        playBeep(1400, 180); // 종료 알림음("삡!")
        btnBeepRec.classList.remove("active");
        btnBeepRec.textContent = "비프음 + 6초 녹화";
        btnReplay.disabled = false;
        btnSave.disabled = false;
        setStatus(`녹화 완료 (${beepRecFrames.length}F)`);
      }
    }

    let targetItem;
    if (delayEnabled && frameBuffer.length >= MAX_BUFFER_FRAMES) {
      targetItem = frameBuffer[0];
      if (!isBeepRecording) setStatus(`DELAY ${DELAY_SECONDS}s`);
    } else if (delayEnabled) {
      targetItem = { image: snapshot, landmarks: currentLandmarks };
      if (!isBeepRecording) setStatus(`BUFFER ${Math.round((frameBuffer.length / MAX_BUFFER_FRAMES) * 100)}%`);
    } else {
      targetItem = { image: snapshot, landmarks: currentLandmarks };
      if (!isBeepRecording) setStatus("LIVE");
    }

    ctx.putImageData(targetItem.image, 0, 0);
    if (targetItem.landmarks) {
      drawPoseOverlay(targetItem.landmarks, w, h);
    }
  }

  animId = requestAnimationFrame(renderLoop);
}

// 버튼 이벤트 연결
btnStart.addEventListener("click", startCamera);

btnDelay.addEventListener("click", () => {
  delayEnabled = !delayEnabled;
  btnDelay.textContent = delayEnabled ? "3초 지연 ON" : "실시간 LIVE";
  btnDelay.classList.toggle("active", !delayEnabled);
  setStatus(delayEnabled ? `DELAY ${DELAY_SECONDS}s` : "LIVE");
});

btnPause.addEventListener("click", () => {
  paused = !paused;
  btnPause.textContent = paused ? "다시 재생" : "일시정지";
  btnPause.classList.toggle("active", paused);
  setStatus(paused ? "PAUSED" : delayEnabled ? `DELAY ${DELAY_SECONDS}s` : "LIVE");
});

btnFlip.addEventListener("click", () => {
  facingMode = facingMode === "user" ? "environment" : "user";
  startCamera();
});
// ===== 비프음(1초 전 ~ 5초 후 = 총 6초) 녹화 / 재생 / 저장 =====
const PRE_BUFFER_FRAMES = 30; // 약 1초 (30fps 기준)
let isBeepRecording = false;
let beepRecFrames = [];
let beepRecEndTime = 0;
let isReplaying = false;
let replayIndex = 0;
let lastReplayTick = 0;

function playBeep(freq = 1000, durationMs = 200) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return;
  const audioCtx = new AudioCtx();
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = "sine";
  osc.frequency.value = freq;
  osc.connect(gain);
  gain.connect(audioCtx.destination);
  osc.start();
  osc.stop(audioCtx.currentTime + durationMs / 1000);
}

btnBeepRec.addEventListener("click", () => {
  if (isBeepRecording) return;
  isReplaying = false;
  btnReplay.classList.remove("active");
  btnReplay.textContent = "녹화본 재생";

  // 1. 비프음 직전 1초(최근 30프레임) 미리 가져오기
  const preFrames = frameBuffer.slice(-PRE_BUFFER_FRAMES);
  beepRecFrames = [...preFrames];

  // 2. "삐!" 소리 울리고 5초간 추가 녹화 시작
  playBeep(1000, 220);
  isBeepRecording = true;
  beepRecEndTime = performance.now() + 5000;
  btnBeepRec.classList.add("active");
  btnReplay.disabled = true;
  btnSave.disabled = true;
});
// 녹화본 0.5x 재생 / 정지 토글
btnReplay.addEventListener("click", () => {
  if (beepRecFrames.length === 0) return;
  isReplaying = !isReplaying;
  replayIndex = 0;
  lastReplayTick = performance.now();
  btnReplay.classList.toggle("active", isReplaying);
  btnReplay.textContent = isReplaying ? "재생 중지" : "녹화본 재생";
});

// 녹화본 동영상 파일(.webm)로 저장
btnSave.addEventListener("click", () => {
  if (beepRecFrames.length === 0) return;
  btnSave.disabled = true;
  btnSave.textContent = "저장 준비 중...";

  const saveCanvas = document.createElement("canvas");
  saveCanvas.width = canvas.width;
  saveCanvas.height = canvas.height;
  const sCtx = saveCanvas.getContext("2d");

  const stream = saveCanvas.captureStream(30);
  const recorder = new MediaRecorder(stream, { mimeType: "video/webm" });
  const chunks = [];

  recorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) chunks.push(e.data);
  };

  recorder.onstop = () => {
    const blob = new Blob(chunks, { type: "video/webm" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `rallyme_${Date.now()}.webm`;
    a.click();
    URL.revokeObjectURL(url);
    btnSave.disabled = false;
    btnSave.textContent = "영상 저장";
  };

  recorder.start();
  let idx = 0;
  const drawNext = () => {
    if (idx >= beepRecFrames.length) {
      recorder.stop();
      return;
    }
    sCtx.putImageData(beepRecFrames[idx].image, 0, 0);
    idx++;
    setTimeout(drawNext, 33);
  };
  drawNext();
});
initPoseLandmarker();