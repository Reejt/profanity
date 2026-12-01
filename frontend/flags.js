import { readBrowserFlags, sampleFlags } from './flag-data.js';
import { initMeetBot } from './meet-bot.js';

const byId = id => document.getElementById(id);
const controls = {
    dataset: byId('dataset'), period: byId('period'), search: byId('search'), type: byId('type'),
};
const pageSize = 6;
const typeNames = { text: 'Text', audio: 'Audio' };
const dateFormat = new Intl.DateTimeFormat('en', { month: 'short', day: 'numeric' });
const timeFormat = new Intl.DateTimeFormat('en', { hour: 'numeric', minute: '2-digit' });
const weekdayFormat = new Intl.DateTimeFormat('en', { weekday: 'short' });
const personName = flag => flag.person || (flag.type === 'audio' ? 'Unknown speaker' : 'Unknown author');
const titleCase = value => value.replaceAll('_', ' ').replace(/^\w/, character => character.toUpperCase());
const reviewLabels = [
    'no_harm', 'ambient_profanity', 'directed_profanity', 'demeaning_insult',
    'sexual_harassment', 'identity_attack', 'threat', 'self_harm_encouragement',
];
const reviewLabelName = label => label === 'no_harm' ? 'No harm / ordinary use' : titleCase(label);
const safe = value => String(value ?? '').replace(/[&<>"']/g, character => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
}[character]));

const samples = sampleFlags();
const backendNotes = {
    loading: 'Loading flags from the analyzer…',
    ready: 'Detections from the analyzer. Attribution is supplied with each submission.',
    'local-only': 'Backend flag history is available on the local analyzer.',
    unavailable: 'Could not refresh backend flags.',
};
let browserFlags = [];
let backendFlags = [];
let backendStatus = 'loading';
let refreshing = false;
let periodFlags = [];
let source = '';
let page = 0;

try {
    browserFlags = readBrowserFlags();
} catch {
    // Sample and backend data remain available when browser storage is blocked.
}

async function refreshBackendFlags() {
    if (controls.dataset.value !== 'backend' || refreshing || document.hidden) return;
    refreshing = true;
    let status;
    let records = backendFlags;
    try {
        const response = await fetch('/api/v1/flags', { cache: 'no-store', signal: AbortSignal.timeout(8000) });
        if (response.ok) {
            const { flags } = await response.json();
            if (!Array.isArray(flags)) throw new Error('Unexpected flag history response');
            records = flags;
            status = 'ready';
        } else {
            status = response.status === 403 ? 'local-only' : 'unavailable';
        }
    } catch {
        status = 'unavailable';
    } finally {
        refreshing = false;
    }
    if (status === 'local-only') records = [];
    const changed = status !== backendStatus || records.length !== backendFlags.length ||
        records.some((record, index) => record.id !== backendFlags[index].id ||
            record.reviewLabel !== backendFlags[index].reviewLabel);
    if (!changed) return;
    if (records.length < backendFlags.length) page = 0;
    backendFlags = records;
    backendStatus = status;
    if (controls.dataset.value === 'backend') renderOverview();
}

function startOfDay(now, offset) {
    const day = new Date(now);
    day.setDate(day.getDate() + offset);
    day.setHours(0, 0, 0, 0);
    return day;
}

function plural(count, label) {
    return `${count} ${label}${count === 1 ? '' : 's'}`;
}

function renderOverview() {
    const mode = controls.dataset.value;
    const now = new Date();
    const dayMs = 24 * 60 * 60 * 1000;
    const records = mode === 'backend' ? backendFlags : mode === 'sample' ? samples : browserFlags;
    const end = startOfDay(now, 1);
    const allTime = controls.period.value === 'all';
    const days = allTime ? records.reduce((span, flag) => {
        const earliestDay = startOfDay(new Date(flag.detectedAt), 0);
        return Math.max(span, Math.round((end - earliestDay) / dayMs));
    }, 7) : Number(controls.period.value);
    const start = startOfDay(now, 1 - days);
    periodFlags = records
        .filter(flag => allTime || (new Date(flag.detectedAt) >= start && new Date(flag.detectedAt) < end))
        .sort((a, b) => b.detectedAt.localeCompare(a.detectedAt));

    const text = periodFlags.filter(flag => flag.type === 'text');
    const audio = periodFlags.filter(flag => flag.type === 'audio');
    const elevated = periodFlags.filter(flag => ['high', 'severe'].includes(flag.band)).length;
    byId('total-count').textContent = periodFlags.length;
    byId('text-count').textContent = text.length;
    byId('audio-count').textContent = audio.length;
    byId('total-note').textContent = `${elevated} high or severe`;
    byId('text-note').textContent = `Across ${plural(new Set(text.map(flag => flag.platform)).size, 'source')}`;
    byId('audio-note').textContent = `Across ${plural(new Set(audio.map(flag => flag.platform)).size, 'source')}`;
    const note = {
        backend: backendNotes[backendStatus],
        sample: 'Fictional examples for this workspace preview.',
        local: 'Flags from the earlier dashboard saved on this browser.',
    };
    byId('dataset-note').textContent = note[mode];
    byId('feedback-export').hidden = mode !== 'backend' || backendStatus !== 'ready';
    document.body.dataset.mode = mode;

    const sources = new Map();
    for (const flag of periodFlags) sources.set(flag.platform, (sources.get(flag.platform) || 0) + 1);
    if (!sources.has(source)) source = '';
    renderSources(sources);
    renderChart(now, days);
    renderLog();
}

function renderChart(now, days) {
    const step = Math.ceil(days / 7);
    const groups = Array.from({ length: Math.ceil(days / step) }, (_, index) => {
        const offset = 1 - days + index * step;
        const start = startOfDay(now, offset);
        const endOffset = Math.min(offset + step, 1);
        const end = startOfDay(now, endOffset);
        const dates = dateFormat.formatRange(start, startOfDay(now, endOffset - 1));
        const flags = periodFlags.filter(flag => new Date(flag.detectedAt) >= start && new Date(flag.detectedAt) < end);
        const audio = flags.filter(flag => flag.type === 'audio').length;
        return { label: step === 1 ? weekdayFormat.format(start) : dateFormat.format(start), dates, audio, text: flags.length - audio };
    });
    const peak = Math.max(4, ...groups.flatMap(group => [group.text, group.audio]));
    const interval = Math.ceil(peak / 4);
    const maximum = interval * 4;
    const chart = byId('chart');
    byId('chart-range').textContent = dateFormat.formatRange(startOfDay(now, 1 - days), now);
    chart.setAttribute('aria-label', groups.map(group => `${group.dates}: ${group.text} text and ${group.audio} audio`).join('. '));
    chart.innerHTML = `
        <div class="axis" aria-hidden="true">${[4, 3, 2, 1, 0].map(level => `<span>${level * interval}</span>`).join('')}</div>
        <div class="plot" aria-hidden="true" style="--groups:${groups.length}">
            <div class="gridlines">${'<i></i>'.repeat(5)}</div>
            ${groups.map(({ label, dates, text, audio }) => `
                <div class="bar-group" title="${safe(dates)} · ${text} text · ${audio} audio">
                    <div class="bar-pair">
                        <i class="text-bar" style="height:${text / maximum * 100}%"></i>
                        <i class="audio-bar" style="height:${audio / maximum * 100}%"></i>
                    </div>
                    <span>${safe(label)}</span>
                </div>`).join('')}
        </div>`;
}

function renderSources(sources) {
    const ranked = [...sources.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    byId('sources-empty').hidden = ranked.length > 0;
    byId('sources').innerHTML = ranked.map(([platform, count]) => {
        const share = Math.round(count / periodFlags.length * 100);
        return `<li><button type="button" data-source="${safe(platform)}" aria-label="Filter flag log by ${safe(platform)}, ${plural(count, 'flag')}" aria-pressed="${platform === source}">
            <span class="source-line"><span>${safe(platform)}</span><strong>${count}</strong></span>
            <span class="source-track" aria-hidden="true"><span style="width:${share}%"></span></span>
        </button></li>`;
    }).join('');
}

function renderLog() {
    const query = controls.search.value.trim().toLowerCase();
    const type = controls.type.value;
    const filtered = periodFlags.filter(flag =>
        (type === 'all' || flag.type === type) && (!source || source === flag.platform) &&
        [titleCase(flag.category), flag.band, personName(flag), flag.team, flag.platform, flag.context]
            .some(value => value?.toLowerCase().includes(query)),
    );
    const start = page * pageSize;
    const shown = filtered.slice(start, start + pageSize);

    const sourceFilter = byId('source-filter');
    sourceFilter.hidden = !source;
    sourceFilter.innerHTML = source ? `<button type="button" id="clear-source">Source · ${safe(source)} <span aria-hidden="true">×</span><span class="sr-only">, clear filter</span></button>` : '';
    byId('rows').innerHTML = shown.map(renderRow).join('');
    const empty = byId('empty');
    empty.hidden = shown.length > 0;
    if (!shown.length) {
        if (controls.dataset.value === 'backend' && backendStatus !== 'ready') {
            empty.textContent = backendNotes[backendStatus];
        } else if (controls.dataset.value === 'backend' && !backendFlags.length) {
            empty.innerHTML = 'No detections yet. <a href="/">Run a text or audio analysis</a> to see flags here.';
        } else {
            empty.textContent = 'No flags match this view.';
        }
    }
    byId('row-count').textContent = shown.length ? `Showing ${start + 1}–${start + shown.length} of ${filtered.length} flags` : '0 flags';
    byId('previous').disabled = page === 0;
    byId('next').disabled = start + pageSize >= filtered.length;
}

function renderRow(flag) {
    const audio = flag.type === 'audio';
    const timing = audio && flag.startMs != null ? ` · ${clipTime(flag.startMs)}` : '';
    const date = new Date(flag.detectedAt);
    const initials = flag.person ? flag.person.split(/\s+/).slice(0, 2).map(word => Array.from(word)[0]).join('').toUpperCase() : '?';
    const accent = flag.person ? flag.person.length % 4 : 4;
    return `<tr>
        <td><button class="flag-open" type="button" data-flag="${safe(flag.id)}">
            <span class="row-icon ${audio ? 'audio-color' : 'text-color'}"><i class="icon ${audio ? 'wave-icon' : 'message-icon'}" aria-hidden="true"></i></span>
            <span><strong>${safe(titleCase(flag.category))}</strong><small>${typeNames[flag.type]}${timing}</small>
            ${flag.reviewText ? `<small class="feedback-state">${flag.reviewLabel ? 'Reviewed' : 'Model-only · Needs review'}</small>` : ''}</span>
        </button></td>
        <td><div class="person"><span class="avatar accent-${accent}" aria-hidden="true">${safe(initials)}</span>
            <span><strong>${safe(personName(flag))}</strong>${flag.team ? `<small>${safe(flag.team)}</small>` : ''}</span></div></td>
        <td><strong>${safe(flag.platform)}</strong>${flag.context ? `<small>${safe(flag.context)}</small>` : ''}</td>
        <td><span class="severity ${safe(flag.band)}">${safe(titleCase(flag.band))}</span></td>
        <td><div class="detected"><time datetime="${safe(flag.detectedAt)}"><strong>${dateFormat.format(date)}</strong><small>${timeFormat.format(date)}</small></time><span class="row-arrow" aria-hidden="true">›</span></div></td>
    </tr>`;
}

function clipTime(milliseconds) {
    const seconds = Math.floor(milliseconds / 1000);
    return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
}

function openDetail(flag) {
    const date = new Date(flag.detectedAt);
    const timing = flag.startMs == null ? '' : `${clipTime(flag.startMs)}–${clipTime(flag.endMs ?? flag.startMs)}`;
    const details = [
        ['Person', personName(flag)],
        ['Source', flag.platform],
        ['Channel or call', flag.context],
        ['Input', flag.inputSource],
        ['Detected', `${dateFormat.format(date)} · ${timeFormat.format(date)}`],
        ['Audio position', timing],
        ['Speech recognizer', flag.speechRecognizer === 'faster_whisper' ? 'Faster-Whisper' : flag.speechRecognizer],
        ['Model evidence', flag.modelEvidence],
    ];
    const reviewable = controls.dataset.value === 'backend' && Boolean(flag.reviewText);
    byId('detail-content').innerHTML = `
        <p class="detail-type ${flag.type === 'audio' ? 'audio-color' : 'text-color'}">${typeNames[flag.type]} flag</p>
        <h2 id="detail-title">${safe(titleCase(flag.category))}</h2>
        <div class="detail-score"><span class="severity ${safe(flag.band)}">${safe(titleCase(flag.band))}</span><span>Policy score ${safe(flag.score)}/100</span></div>
        <dl>${details.filter(([, value]) => value).map(([label, value]) => `<div><dt>${label}</dt><dd>${safe(value)}</dd></div>`).join('')}</dl>
        <h3>${flag.type === 'audio' ? 'Flagged transcript' : reviewable ? 'Flagged text' : 'Flagged excerpt'}</h3>
        <blockquote>${safe((reviewable ? flag.reviewText : flag.quote) || 'No excerpt available.')}</blockquote>
        ${flag.explanation ? `<p class="explanation">${safe(flag.explanation)}</p>` : ''}
        <p class="review-note">${controls.dataset.value === 'sample' ? 'Fictional example.' : flag.person ? 'Attribution was entered by the reviewer.' : 'The author or speaker is unknown.'} Automated flags require human review.</p>
        ${reviewable ? `
            <form id="feedback-form" class="feedback-form">
                <h3>Review for the dataset</h3>
                <label for="feedback-label">Your label for the text above</label>
                <div class="feedback-controls">
                    <select id="feedback-label" name="label" required>
                        <option value="" disabled ${flag.reviewLabel ? '' : 'selected'}>Choose a label</option>
                        ${reviewLabels.map(label => `<option value="${label}" ${label === flag.reviewLabel ? 'selected' : ''}>${reviewLabelName(label)}</option>`).join('')}
                    </select>
                    <button type="submit">Save example</button>
                </div>
                <p class="feedback-status" role="status">${flag.reviewLabel ? 'Saved to the feedback dataset.' : ''}</p>
            </form>` : ''}`;
    if (reviewable) {
        byId('feedback-form').addEventListener('submit', event => saveReview(event, flag.id));
    }
    byId('detail').showModal();
}

async function saveReview(event, flagId) {
    event.preventDefault();
    const form = event.currentTarget;
    const select = form.elements.namedItem('label');
    const button = form.querySelector('button');
    const status = form.querySelector('[role="status"]');
    const label = select.value;
    select.disabled = button.disabled = true;
    status.textContent = 'Saving…';
    try {
        const response = await fetch(`/api/v1/flags/${encodeURIComponent(flagId)}/review`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ label }),
            signal: AbortSignal.timeout(8000),
        });
        const result = await response.json();
        if (!response.ok) {
            status.textContent = result.error?.message || 'The example could not be saved.';
            return;
        }
        const flag = backendFlags.find(record => record.id === flagId);
        if (flag) flag.reviewLabel = result.label;
        const rowStatus = byId('rows').querySelector(`[data-flag="${CSS.escape(flagId)}"] .feedback-state`);
        if (rowStatus) rowStatus.textContent = 'Reviewed';
        status.textContent = 'Saved to the feedback dataset.';
    } catch {
        status.textContent = 'Could not confirm the save. Try again.';
    } finally {
        select.disabled = button.disabled = false;
    }
}

function filterLog() {
    page = 0;
    renderLog();
}

byId('browser-history-option').hidden = !browserFlags.length;
const requestedDataset = new URLSearchParams(location.search).get('data');
controls.dataset.value = requestedDataset === 'sample' || (requestedDataset === 'local' && browserFlags.length)
    ? requestedDataset : 'backend';
controls.dataset.addEventListener('change', () => {
    const url = new URL(location.href);
    url.searchParams.set('data', controls.dataset.value);
    history.replaceState(null, '', url);
    source = '';
    controls.search.value = '';
    controls.type.value = 'all';
    page = 0;
    renderOverview();
    refreshBackendFlags();
});
controls.period.addEventListener('change', () => { page = 0; renderOverview(); });
controls.search.addEventListener('input', filterLog);
controls.type.addEventListener('change', filterLog);

byId('sources').addEventListener('click', event => {
    const button = event.target.closest('[data-source]');
    if (!button) return;
    source = source === button.dataset.source ? '' : button.dataset.source;
    for (const item of byId('sources').querySelectorAll('button')) {
        item.setAttribute('aria-pressed', String(item.dataset.source === source));
    }
    filterLog();
    if (source) byId('flag-log').scrollIntoView({ block: 'start' });
});
byId('source-filter').addEventListener('click', event => {
    if (!event.target.closest('#clear-source')) return;
    source = '';
    byId('sources').querySelector('[aria-pressed="true"]')?.setAttribute('aria-pressed', 'false');
    filterLog();
    controls.search.focus({ preventScroll: true });
});
byId('rows').addEventListener('click', event => {
    const button = event.target.closest('tr')?.querySelector('[data-flag]');
    if (!button) return;
    button.focus({ preventScroll: true });
    openDetail(periodFlags.find(flag => flag.id === button.dataset.flag));
});
byId('previous').addEventListener('click', () => { page -= 1; renderLog(); });
byId('next').addEventListener('click', () => { page += 1; renderLog(); });
byId('detail').addEventListener('click', event => {
    if (event.target !== event.currentTarget) return;
    const { left, right, top, bottom } = event.currentTarget.getBoundingClientRect();
    if (event.clientX < left || event.clientX > right || event.clientY < top || event.clientY > bottom) event.currentTarget.close();
});
window.addEventListener('pageshow', refreshBackendFlags);
document.addEventListener('visibilitychange', refreshBackendFlags);
window.setInterval(refreshBackendFlags, 10000);

renderOverview();
refreshBackendFlags();
initMeetBot(refreshBackendFlags);
