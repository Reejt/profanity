const endpoint = 'http://127.0.0.1:5002/api/v1/demo/audio';
const captureLimitMs = 20000;
const mimeType = 'audio/webm;codecs=opus';
let phase = 'idle';
let activeCapture = null;

function showStatus(text, color, title) {
    chrome.runtime.sendMessage({ target: 'worker', type: 'capture-status', text, color, title }).catch(console.error);
}

function release(capture) {
    if (activeCapture === capture) {
        activeCapture = null;
        phase = 'idle';
    }
    clearTimeout(capture.timer);
    for (const track of capture.stream.getTracks()) track.stop();
    capture.playback?.close().catch(console.error);
}

async function start(streamId, demoToken) {
    const stream = await navigator.mediaDevices.getUserMedia({
        audio: { mandatory: { chromeMediaSource: 'tab', chromeMediaSourceId: streamId } },
        video: false,
    });
    const capture = { stream, chunks: [], demoToken };
    activeCapture = capture;
    try {
        capture.playback = new AudioContext();
        capture.playback.createMediaStreamSource(stream).connect(capture.playback.destination);
        capture.playback.resume().catch(console.error);
        const recorder = new MediaRecorder(stream, { mimeType });
        capture.recorder = recorder;
        recorder.addEventListener('dataavailable', event => {
            if (event.data.size) capture.chunks.push(event.data);
        });
        recorder.addEventListener('stop', () => finish(capture), { once: true });
        recorder.addEventListener('error', () => {
            release(capture);
            showStatus('!', '#a34739', 'Capture stopped due to a recording error');
        }, { once: true });
        for (const track of stream.getTracks()) track.addEventListener('ended', stop, { once: true });
        recorder.start();
        phase = 'recording';
        capture.timer = setTimeout(stop, captureLimitMs);
        showStatus('REC', '#a9423b', 'Recording tab audio. Click to stop');
    } catch (error) {
        release(capture);
        throw error;
    }
}

function stop() {
    if (phase !== 'recording') return;
    phase = 'processing';
    showStatus('…', '#6d617c', 'Analyzing tab audio');
    if (activeCapture.recorder.state !== 'inactive') activeCapture.recorder.stop();
}

async function finish(capture) {
    if (activeCapture !== capture) return;
    phase = 'processing';
    // End tab capture immediately while the local model processes the audio.
    clearTimeout(capture.timer);
    for (const track of capture.stream.getTracks()) track.stop();
    await capture.playback.close().catch(console.error);

    try {
        const audio = new Blob(capture.chunks, { type: mimeType });
        if (!audio.size) throw new Error('No audio was recorded');
        const form = new FormData();
        form.append('audio', audio, 'tab-audio.webm');
        form.append('capture_source', 'chrome_tab');
        let response;
        try {
            response = await fetch(endpoint, {
                method: 'POST',
                headers: { 'X-Profanity-Demo-Token': capture.demoToken },
                body: form,
                signal: AbortSignal.timeout(60000),
            });
        } catch {
            throw new Error('The local analyzer did not respond. Check port 5002');
        }
        const result = await response.json();
        if (!response.ok) throw new Error(result.error?.message || 'The analyzer rejected the capture');
        const count = result.incidents.length;
        showStatus(String(Math.min(count, 99)), '#416951', `${count} flag${count === 1 ? '' : 's'} added. Open the Flag Dashboard`);
    } catch (error) {
        showStatus('!', '#a34739', error.message);
    } finally {
        activeCapture = null;
        phase = 'idle';
    }
}

chrome.runtime.onMessage.addListener((message, _sender, respond) => {
    if (message.target !== 'recorder') return;
    if (message.type === 'status') {
        respond({ phase });
    } else if (message.type === 'stop') {
        stop();
        respond({ ok: true });
    } else if (message.type === 'start') {
        start(message.streamId, message.demoToken).then(
            () => respond({ ok: true }),
            error => respond({ ok: false, message: error.message }),
        );
        return true;
    }
});
