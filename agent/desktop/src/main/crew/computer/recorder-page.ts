/**
 * The recorder window's page: records the screen (or, in tests, a drawn canvas) with MediaRecorder,
 * and the microphone when narration is on (or a tone in tests), and streams the bytes to the main
 * process through the window's bridge. Inline only: it loads nothing.
 */
export const RECORDER_PAGE = `<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; media-src 'self' blob: mediastream:">
<canvas width="320" height="200"></canvas>
<script>
(async () => {
  const bridge = window.recorder;
  try {
    const config = await bridge.config();
    let video;
    if (config.synthetic) {
      // Tests: a drawn picture that changes, never the user's screen.
      const canvas = document.querySelector("canvas"); const draw = canvas.getContext("2d"); let n = 0;
      setInterval(() => { draw.fillStyle = "hsl(" + (n++ * 30) + " 50% 50%)"; draw.fillRect(0, 0, 320, 200); }, 100);
      video = canvas.captureStream(10);
    } else {
      video = await navigator.mediaDevices.getUserMedia({ audio: false, video: { mandatory: { chromeMediaSource: "desktop", chromeMediaSourceId: config.sourceId, maxWidth: 1920, maxHeight: 1200, maxFrameRate: 10 } } });
    }
    const recorders = [];
    const record = (stream, kind, mimeType) => {
      const recorder = new MediaRecorder(stream, { mimeType });
      recorder.ondataavailable = async (event) => { if (event.data.size) bridge.chunk(kind, await event.data.arrayBuffer()); };
      recorder.start(1000);
      recorders.push(recorder);
    };
    record(video, "video", "video/webm");
    if (config.narration) {
      let audio;
      if (config.synthetic) {
        const context = new AudioContext(); const tone = context.createOscillator(); const out = context.createMediaStreamDestination();
        tone.connect(out); tone.start(); audio = out.stream;
      } else audio = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      record(audio, "audio", "audio/webm");
    }
    bridge.onStop(async () => {
      await Promise.all(recorders.map((recorder) => new Promise((done) => { recorder.onstop = () => setTimeout(done, 50); recorder.stop(); })));
      bridge.finished();
    });
    bridge.ready();
  } catch (error) { bridge.failed(error && error.message ? error.message : String(error)); }
})();
</script>`;
