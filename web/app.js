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
  if (!paused && video.readyState >= 2) {
    const w = canvas.width;
    const h = canvas.height;

    // 1. 현재 프레임을 오프스크린에 그리기 (전면 카메라는 좌우 반전 거울 모드)
    offCtx.save();
    if (facingMode === "user") {
      offCtx.translate(w, 0);
      offCtx.scale(-1, 1);
    }
    offCtx.drawImage(video, 0, 0, w, h);
    offCtx.restore();

    // 2. 현재 프레임의 관절 좌표(landmarks) 추출
    let currentLandmarks = null;
    if (poseLandmarker && video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      const result = poseLandmarker.detectForVideo(video, performance.now());
      if (result.landmarks && result.landmarks.length > 0) {
        currentLandmarks = result.landmarks[0];
      }
    }

    // 3. 버퍼에 [영상 + 그때의 관절 좌표]를 함께 저장
    const snapshot = offCtx.getImageData(0, 0, w, h);
    frameBuffer.push({ image: snapshot, landmarks: currentLandmarks });
    if (frameBuffer.length > MAX_BUFFER_FRAMES) {
      frameBuffer.shift();
    }

    // 4. 화면에 출력할 프레임 선택
    let targetItem;
    if (delayEnabled && frameBuffer.length >= MAX_BUFFER_FRAMES) {
      targetItem = frameBuffer[0];
      setStatus(`DELAY ${DELAY_SECONDS}s`);
    } else if (delayEnabled) {
      targetItem = { image: snapshot, landmarks: currentLandmarks };
      setStatus(`BUFFER ${Math.round((frameBuffer.length / MAX_BUFFER_FRAMES) * 100)}%`);
    } else {
      targetItem = { image: snapshot, landmarks: currentLandmarks };
      setStatus("LIVE");
    }

    // 5. 선택된 프레임의 영상과 그 프레임의 뼈대를 동시에 그리기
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
initPoseLandmarker();