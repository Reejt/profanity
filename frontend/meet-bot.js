const endpoint = '/api/v1/demo/meet';
const labels = {
    ready: 'Ready', starting: 'Sending invite', joining: 'Joining', waiting: 'Waiting for entry',
    recording: 'Recording', stopping: 'Stopping', processing: 'Processing', analyzing: 'Analyzing',
    complete: 'Complete', cancelled: 'Canceled', error: 'Needs attention',
};
const messages = {
    waiting: 'Admit Profanity Demo Bot in Google Meet.',
    recording: 'Recording until the meeting ends. Use Stop recording to finish early.',
    processing: 'Waiting for Nylas to process the recording. This can take a few minutes.',
    analyzing: 'Running the recording through the local detector.',
    cancelled: 'The meeting invite was canceled.',
};
const stoppable = new Set(['starting', 'joining', 'waiting', 'recording']);
const active = new Set([...stoppable, 'stopping', 'processing', 'analyzing']);

async function request(path = '', body) {
    let response;
    try {
        response = await fetch(endpoint + path, {
            cache: 'no-store',
            signal: AbortSignal.timeout(8000),
            ...(body && { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
        });
    } catch {
        throw new Error('Could not reach the local analyzer. Try again when it is running.');
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok || !data.state) {
        throw new Error(data.error?.message || 'Meet controls are unavailable. Check that the local analyzer is running.');
    }
    return data;
}

export function initMeetBot(refreshFlags) {
    const byId = id => document.getElementById(id);
    const form = byId('meet-form');
    const link = byId('meet-link');
    const start = byId('meet-start');
    const stop = byId('meet-stop');
    const badge = byId('meet-badge');
    const message = byId('meet-status');
    const showFlags = byId('meet-flags');
    let job;
    let changing = false;
    let polling = false;
    let version = 0;
    let statusUnavailable = false;

    function setMessage(value) {
        if (message.textContent !== value) message.textContent = value;
    }

    function syncControls() {
        const state = job?.state;
        const recording = active.has(state);
        link.disabled = changing || recording;
        start.hidden = recording;
        start.disabled = changing || !job?.configured;
        stop.hidden = !stoppable.has(state);
        stop.disabled = changing;
        stop.textContent = state === 'recording' ? 'Stop recording' : 'Cancel join';
    }

    function render(next) {
        const changed = job?.state !== next.state || job?.id !== next.id || job?.configured !== next.configured;
        job = next;
        badge.dataset.state = job.state;
        badge.textContent = job.configured ? labels[job.state] || 'Unknown' : 'Setup required';
        const complete = job.state === 'complete';
        const count = job.flags || 0;
        showFlags.hidden = !complete || !count;
        if (changed || statusUnavailable) {
            const result = count ? `${count} ${count === 1 ? 'flag' : 'flags'} added to the dashboard.` : 'No flags detected in this recording.';
            const detail = job.detail || (job.configured ? messages[job.state] : 'The Meet bot needs setup on the local server.');
            setMessage(complete ? result : detail || '');
            if (changed && complete) refreshFlags();
        }
        statusUnavailable = false;
        syncControls();
    }

    async function refresh() {
        if (changing || polling || document.hidden) return;
        const observedVersion = version;
        polling = true;
        try {
            const next = await request();
            if (observedVersion === version) render(next);
        } catch (error) {
            if (observedVersion === version) {
                statusUnavailable = true;
                setMessage(error.message);
            }
        } finally {
            polling = false;
        }
    }

    async function update(path, body) {
        if (changing) return;
        changing = true;
        version += 1;
        setMessage('');
        syncControls();
        try {
            render(await request(path, body));
        } catch (error) {
            setMessage(error.message);
        } finally {
            changing = false;
            syncControls();
        }
    }

    form.addEventListener('submit', event => {
        event.preventDefault();
        update('', { meeting_url: link.value });
    });
    stop.addEventListener('click', () => update('/stop', { id: job.id }));
    document.addEventListener('visibilitychange', refresh);
    window.setInterval(refresh, 2000);
    refresh();
}
