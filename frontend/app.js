const MAX_RECORDING_MS = 100000;
const REQUEST_TIMEOUT_MS = 30000;

class HarmDashboard {
    constructor() {
        this.selectedAudio = null;
        this.isRecording = false;
        this.isStartingRecording = false;
        this.audioContext = null;
        this.mediaStream = null;
        this.audioSource = null;
        this.audioProcessor = null;
        this.audioMuteNode = null;
        this.recordedChunks = [];
        this.recordStartedAt = 0;
        this.recordTimer = null;
        this.audioLoading = false;
        this.audioSelectionVersion = 0;
        this.bindEvents();
        this.updateCharacterCount();
        this.selectSection();
    }

    element(id) {
        return document.getElementById(id);
    }

    bindEvents() {
        window.addEventListener('hashchange', () => this.selectSection(true));
        this.element('textTab').addEventListener('click', () => this.selectTab('text'));
        this.element('audioTab').addEventListener('click', () => this.selectTab('audio'));
        this.element('textForm').addEventListener('submit', (event) => this.analyzeText(event));
        this.element('inputText').addEventListener('input', () => this.updateCharacterCount());
        this.element('audioFile').addEventListener('change', (event) => this.selectAudio(event.target.files[0]));
        this.element('clearAudioButton').addEventListener('click', () => this.clearAudio());
        this.element('analyzeAudioButton').addEventListener('click', () => this.analyzeAudio());
        this.element('recordButton').addEventListener('click', () => this.toggleRecording());

        document.querySelectorAll('.example-button').forEach((button) => {
            button.addEventListener('click', () => {
                this.element('inputText').value = button.dataset.example;
                this.updateCharacterCount();
                this.element('inputText').focus();
            });
        });

        const uploadZone = this.element('uploadZone');
        ['dragenter', 'dragover'].forEach((eventName) => {
            uploadZone.addEventListener(eventName, (event) => {
                event.preventDefault();
                uploadZone.classList.add('is-dragging');
            });
        });
        ['dragleave', 'drop'].forEach((eventName) => {
            uploadZone.addEventListener(eventName, (event) => {
                event.preventDefault();
                uploadZone.classList.remove('is-dragging');
            });
        });
        uploadZone.addEventListener('drop', (event) => this.selectAudio(event.dataTransfer.files[0]));
    }

    selectSection(focus = false) {
        const section = window.location.hash.slice(1);
        const architectureSelected = section === 'architecture';
        this.element('architecture').hidden = !architectureSelected;
        this.element('analyze').hidden = architectureSelected;
        this.element('results').hidden = architectureSelected;
        this.element('pageTitle').textContent = architectureSelected ? 'System architecture' : 'Harm analysis';
        document.querySelectorAll('.nav-item').forEach((link) => {
            const active = link.hash === (architectureSelected ? '#architecture' : section === 'results' ? '#results' : '#analyze');
            link.classList.toggle('is-active', active);
            if (active) link.setAttribute('aria-current', 'page');
            else link.removeAttribute('aria-current');
        });
        if (focus) {
            this.element('pageTitle').focus({ preventScroll: true });
            if (section === 'results') this.element('results').scrollIntoView();
            else window.scrollTo(0, 0);
        }
    }

    selectTab(tabName) {
        const textSelected = tabName === 'text';
        this.element('textTab').classList.toggle('is-active', textSelected);
        this.element('textTab').setAttribute('aria-selected', String(textSelected));
        this.element('audioTab').classList.toggle('is-active', !textSelected);
        this.element('audioTab').setAttribute('aria-selected', String(!textSelected));
        this.element('textPanel').hidden = !textSelected;
        this.element('audioPanel').hidden = textSelected;
    }

    updateCharacterCount() {
        const length = this.element('inputText').value.length;
        this.element('charCount').textContent = `${length.toLocaleString()} / 20,000`;
    }

    setStatus(type, message, isError = false) {
        const status = this.element(type === 'audio' ? 'audioStatus' : 'textStatus');
        status.textContent = message;
        status.classList.toggle('is-error', isError);
    }

    setLoading(buttonId, loading) {
        const button = this.element(buttonId);
        button.disabled = loading;
        button.classList.toggle('is-loading', loading);
        button.setAttribute('aria-busy', String(loading));
    }

    syncAudioControls() {
        this.element('analyzeAudioButton').disabled = this.audioLoading || this.isRecording || !this.selectedAudio;
    }

    async request(url, options) {
        const controller = new AbortController();
        const timeout = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
        try {
            const response = await fetch(url, { ...options, signal: controller.signal });
            let payload;
            try {
                payload = await response.json();
            } catch (error) {
                throw new Error('The backend returned an unreadable response.');
            }
            if (!response.ok) {
                throw new Error(payload.error?.message || 'The analysis could not be completed.');
            }
            return payload;
        } catch (error) {
            if (error.name === 'AbortError') throw new Error('The analysis timed out. Please try again.');
            throw error;
        } finally {
            window.clearTimeout(timeout);
        }
    }

    async analyzeText(event) {
        event.preventDefault();
        const text = this.element('inputText').value;
        if (!text.trim()) {
            this.setStatus('text', 'Enter some text before running the analysis.', true);
            this.element('inputText').focus();
            return;
        }

        this.setLoading('analyzeTextButton', true);
        this.setStatus('text', 'Analyzing language and context…');
        try {
            const result = await this.request('/api/v1/analyze-text', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text, ...this.submissionContext() })
            });
            this.renderResult(result);
            this.setStatus('text', 'Analysis complete.');
        } catch (error) {
            this.setStatus('text', error.message, true);
            this.showToast(error.message);
        } finally {
            this.setLoading('analyzeTextButton', false);
        }
    }

    submissionContext() {
        const personField = this.element('flagPerson');
        const person = personField.value.trim();
        personField.value = '';
        return {
            source: this.element('flagSource').value.trim(),
            context: this.element('flagChannel').value.trim(),
            person,
        };
    }

    selectAudio(file, source = 'wav') {
        if (!file) return;
        const isWav = file.type === 'audio/wav' || file.type === 'audio/x-wav' || file.name.toLowerCase().endsWith('.wav');
        if (!isWav) {
            this.clearAudio();
            this.setStatus('audio', 'Choose a WAV file. Compressed audio is not supported in this demo.', true);
            return;
        }
        this.selectedAudio = file;
        this.audioInputSource = source;
        this.audioSelectionVersion += 1;
        this.element('selectedFileName').textContent = file.name || 'microphone-recording.wav';
        this.element('selectedFileMeta').textContent = this.formatBytes(file.size);
        this.element('selectedFile').hidden = false;
        this.syncAudioControls();
        this.setStatus('audio', 'Audio ready to analyze.');
    }

    clearAudio() {
        this.selectedAudio = null;
        this.audioSelectionVersion += 1;
        this.element('audioFile').value = '';
        this.element('selectedFile').hidden = true;
        this.syncAudioControls();
        this.setStatus('audio', '');
    }

    async analyzeAudio() {
        if (!this.selectedAudio) return;
        const audio = this.selectedAudio;
        const inputSource = this.audioInputSource;
        const selectionVersion = this.audioSelectionVersion;
        this.audioLoading = true;
        this.setLoading('analyzeAudioButton', true);
        this.setStatus('audio', 'Validating, transcribing, and analyzing audio…');
        try {
            const formData = new FormData();
            formData.append('audio', audio, audio.name || 'microphone-recording.wav');
            formData.append('input_source', inputSource);
            for (const [key, value] of Object.entries(this.submissionContext())) formData.append(key, value);
            const result = await this.request('/api/v1/analyze-audio', { method: 'POST', body: formData });
            if (selectionVersion !== this.audioSelectionVersion) return;
            this.renderResult(result);
            this.setStatus('audio', 'Audio analysis complete.');
        } catch (error) {
            if (selectionVersion !== this.audioSelectionVersion) return;
            this.setStatus('audio', error.message, true);
            this.showToast(error.message);
        } finally {
            this.audioLoading = false;
            this.setLoading('analyzeAudioButton', false);
            this.syncAudioControls();
        }
    }

    async toggleRecording() {
        if (this.isStartingRecording) return;
        if (this.isRecording) {
            await this.stopRecording();
        } else {
            await this.startRecording();
        }
    }

    async startRecording() {
        if (!navigator.mediaDevices?.getUserMedia || !(window.AudioContext || window.webkitAudioContext)) {
            this.setStatus('audio', 'Microphone recording is not supported in this browser.', true);
            return;
        }
        this.isStartingRecording = true;
        this.element('recordButton').disabled = true;
        try {
            this.mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
            this.audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 48000 });
            this.audioSource = this.audioContext.createMediaStreamSource(this.mediaStream);
            this.audioProcessor = this.audioContext.createScriptProcessor(4096, 1, 1);
            this.audioMuteNode = this.audioContext.createGain();
            this.audioMuteNode.gain.value = 0;
            this.recordedChunks = [];
            this.mediaStream.getTracks().forEach((track) => {
                track.onended = () => {
                    if (this.isRecording) this.stopRecording();
                };
            });

            this.audioProcessor.onaudioprocess = (event) => {
                if (!this.isRecording) return;
                const source = event.inputBuffer.getChannelData(0);
                const copy = source.slice();
                this.recordedChunks.push(copy);
                let squareSum = 0;
                for (const sample of copy) squareSum += sample * sample;
                const rms = Math.sqrt(squareSum / Math.max(copy.length, 1));
                const meter = this.element('recordMeter');
                const meterWidth = `${Math.min(100, Math.max(3, rms * 360))}%`;
                if (meter.style.width !== meterWidth) meter.style.width = meterWidth;
            };

            this.audioSource.connect(this.audioProcessor);
            this.audioProcessor.connect(this.audioMuteNode);
            this.audioMuteNode.connect(this.audioContext.destination);
            this.isRecording = true;
            this.recordStartedAt = Date.now();
            this.element('recordButton').textContent = 'Stop recording';
            this.element('recordButton').classList.add('is-recording');
            this.element('recordButton').closest('.record-zone').classList.add('is-recording');
            this.syncAudioControls();
            this.updateRecordingTime();
            this.recordTimer = window.setInterval(() => this.updateRecordingTime(), 250);
            this.setStatus('audio', 'Recording locally. Stop when you are finished.');
        } catch (error) {
            this.setStatus('audio', 'Microphone permission was denied or no microphone is available.', true);
            this.cleanupRecording();
        } finally {
            this.isStartingRecording = false;
            this.element('recordButton').disabled = false;
        }
    }

    updateRecordingTime() {
        const elapsed = Math.max(0, Date.now() - this.recordStartedAt);
        this.element('recordDescription').textContent = `Recording · ${this.formatTime(elapsed)}`;
        if (elapsed >= MAX_RECORDING_MS) this.stopRecording();
    }

    async stopRecording() {
        if (!this.isRecording) return;
        const sampleRate = this.audioContext?.sampleRate || 48000;
        const elapsed = Date.now() - this.recordStartedAt;
        this.isRecording = false;
        const chunks = this.recordedChunks.slice();
        this.cleanupRecording();

        if (elapsed < 250 || !chunks.length) {
            this.recordedChunks = [];
            this.setStatus('audio', 'Record at least a quarter of a second before stopping.', true);
            return;
        }
        const outputRate = Math.min(sampleRate, 48000);
        const outputChunks = this.resampleChunks(chunks, sampleRate, outputRate);
        const blob = this.encodeWav(outputChunks, outputRate);
        this.recordedChunks = [];
        const file = new File([blob], `microphone-${new Date().toISOString().replace(/[:.]/g, '-')}.wav`, { type: 'audio/wav' });
        this.selectAudio(file, 'microphone');
        this.element('recordDescription').textContent = `Recorded ${this.formatTime(elapsed)}`;
    }

    cleanupRecording() {
        if (this.recordTimer) window.clearInterval(this.recordTimer);
        if (this.audioProcessor) {
            this.audioProcessor.onaudioprocess = null;
            this.audioProcessor.disconnect();
        }
        if (this.audioSource) this.audioSource.disconnect();
        if (this.audioMuteNode) this.audioMuteNode.disconnect();
        if (this.mediaStream) this.mediaStream.getTracks().forEach((track) => {
            track.onended = null;
            track.stop();
        });
        if (this.audioContext && this.audioContext.state !== 'closed') this.audioContext.close().catch(() => {});
        this.element('recordButton').textContent = 'Start recording';
        this.element('recordButton').classList.remove('is-recording');
        this.element('recordButton').closest('.record-zone').classList.remove('is-recording');
        this.element('recordMeter').style.width = '0';
        this.mediaStream = null;
        this.audioContext = null;
        this.audioSource = null;
        this.audioProcessor = null;
        this.audioMuteNode = null;
        this.recordTimer = null;
        this.syncAudioControls();
    }

    encodeWav(chunks, sampleRate) {
        const totalSamples = chunks.reduce((total, chunk) => total + chunk.length, 0);
        const buffer = new ArrayBuffer(44 + totalSamples * 2);
        const view = new DataView(buffer);
        const write = (offset, text) => Array.from(text).forEach((character, index) => view.setUint8(offset + index, character.charCodeAt(0)));
        write(0, 'RIFF');
        view.setUint32(4, 36 + totalSamples * 2, true);
        write(8, 'WAVE');
        write(12, 'fmt ');
        view.setUint32(16, 16, true);
        view.setUint16(20, 1, true);
        view.setUint16(22, 1, true);
        view.setUint32(24, sampleRate, true);
        view.setUint32(28, sampleRate * 2, true);
        view.setUint16(32, 2, true);
        view.setUint16(34, 16, true);
        write(36, 'data');
        view.setUint32(40, totalSamples * 2, true);
        let offset = 44;
        chunks.forEach((chunk) => chunk.forEach((sample) => {
            const clamped = Math.max(-1, Math.min(1, sample));
            view.setInt16(offset, clamped < 0 ? clamped * 32768 : clamped * 32767, true);
            offset += 2;
        }));
        return new Blob([view], { type: 'audio/wav' });
    }

    resampleChunks(chunks, sourceRate, targetRate) {
        if (sourceRate <= targetRate) return chunks;
        const totalSamples = chunks.reduce((total, chunk) => total + chunk.length, 0);
        const source = new Float32Array(totalSamples);
        let sourceOffset = 0;
        chunks.forEach((chunk) => {
            source.set(chunk, sourceOffset);
            sourceOffset += chunk.length;
        });
        const output = new Float32Array(Math.floor(totalSamples * targetRate / sourceRate));
        const ratio = sourceRate / targetRate;
        for (let index = 0; index < output.length; index += 1) {
            const position = index * ratio;
            const left = Math.floor(position);
            const right = Math.min(left + 1, source.length - 1);
            const mix = position - left;
            output[index] = source[left] * (1 - mix) + source[right] * mix;
        }
        return [output];
    }

    renderResult(result) {
        const summary = result.summary || {};
        const incidents = Array.isArray(result.incidents) ? result.incidents : [];
        const transcript = Array.isArray(result.transcript) ? result.transcript : [];
        const score = Number(summary.score || 0);
        const band = String(summary.band || 'none').toLowerCase();
        const highestIncident = incidents.reduce((highest, item) => Number(item.score) > Number(highest?.score || -1) ? item : highest, null);

        this.element('emptyState').hidden = true;
        this.element('resultContent').hidden = false;
        this.element('analysisId').textContent = result.analysis_id ? `ID ${result.analysis_id.slice(0, 8)}` : '';
        this.element('analysisId').title = result.analysis_id || '';
        this.element('riskScore').textContent = score;
        this.element('riskBand').textContent = band;
        this.element('scoreBar').style.width = `${Math.max(0, Math.min(100, score))}%`;
        this.element('riskScore').closest('.risk-card').dataset.band = band;
        this.element('primaryCategory').textContent = this.formatLabel(summary.primary_category || 'No harm detected');
        this.element('harmVerdict').textContent = summary.harm_detected ? 'Harm signal detected' : 'No review required';
        this.element('incidentCount').textContent = Number(summary.incident_count || incidents.length);
        this.element('incidentNote').textContent = incidents.length ? `${incidents.length} evidence item${incidents.length === 1 ? '' : 's'} shown` : 'No evidence found';
        this.element('suggestedAction').textContent = this.formatLabel(highestIncident?.action || (summary.harm_detected ? 'review' : 'allow'));
        this.element('incidentBadge').textContent = `${incidents.length} item${incidents.length === 1 ? '' : 's'}`;

        this.renderCategories(result.insights?.category_counts || {});
        this.renderTimeline(transcript, incidents, result.input || {});
        this.renderIncidents(incidents);
        this.renderWarnings(result.warnings || []);
        this.element('results').scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    renderCategories(categoryCounts) {
        const chart = this.element('categoryChart');
        const entries = Object.entries(categoryCounts);
        if (!entries.length) {
            chart.innerHTML = '<div class="chart-empty">No harmful categories were detected.</div>';
            return;
        }
        const maximum = Math.max(...entries.map(([, count]) => Number(count)));
        chart.innerHTML = entries
            .sort((a, b) => Number(b[1]) - Number(a[1]))
            .map(([category, count]) => `
                <div class="category-row">
                    <span class="category-name" title="${this.escape(category)}">${this.escape(this.formatLabel(category))}</span>
                    <span class="category-bar"><span style="width:${Math.max(8, Number(count) / maximum * 100)}%"></span></span>
                    <span class="category-count">${Number(count)}</span>
                </div>`).join('');
    }

    renderTimeline(transcript, incidents, input) {
        const timeline = this.element('timeline');
        if (!transcript.length) {
            timeline.innerHTML = '<div class="timeline-empty">No transcript was returned.</div>';
            return;
        }
        const incidentsBySegment = new Map();
        incidents.forEach((incident) => {
            const key = incident.segment_index == null ? 'untimed' : incident.segment_index;
            if (!incidentsBySegment.has(key)) incidentsBySegment.set(key, []);
            incidentsBySegment.get(key).push(incident);
        });
        timeline.innerHTML = transcript.map((segment, index) => {
            const segmentIncidents = incidentsBySegment.get(segment.start_ms == null ? 'untimed' : index) || [];
            const highestScore = Math.max(0, ...segmentIncidents.map((incident) => Number(incident.score || 0)));
            const time = segment.start_ms == null ? (input.kind === 'text' ? 'Text input' : 'Untimed') : `${this.formatTime(segment.start_ms)}–${this.formatTime(segment.end_ms)}`;
            return `<div class="timeline-item ${segmentIncidents.length ? 'has-incident' : ''}">
                <span class="timeline-dot" aria-hidden="true"></span>
                <div class="timeline-time">${this.escape(time)}${highestScore ? `<span class="timeline-score">risk ${highestScore}</span>` : ''}</div>
                <div class="timeline-text">${this.escape(segment.text || '')}</div>
            </div>`;
        }).join('');
    }

    renderIncidents(incidents) {
        const list = this.element('incidentList');
        if (!incidents.length) {
            list.innerHTML = '<div class="incident-empty">No harm or abuse incidents were found. Ambient profanity may still appear as a low-risk signal.</div>';
            return;
        }
        list.innerHTML = incidents.map((incident) => {
            const signal = (incident.signals || []).find((item) => item.matched_text) || (incident.signals || [])[0] || {};
            const matchedText = signal.matched_text || incident.matched_text || '';
            const timing = incident.start_ms == null ? 'Text input' : `${this.formatTime(incident.start_ms)}–${this.formatTime(incident.end_ms)}`;
            const signalKinds = [...new Set((incident.signals || []).map((item) => this.formatLabel(item.kind)).filter(Boolean))];
            return `<article class="incident-item">
                <div class="incident-top">
                    <div class="incident-title">${this.escape(this.formatLabel(incident.category || 'harm signal'))}<span class="incident-score">${Number(incident.score || 0)}/100</span></div>
                    <span class="incident-action">${this.escape(this.formatLabel(incident.action || 'review'))}</span>
                </div>
                <div class="incident-evidence">${matchedText ? `Matched <q>${this.escape(matchedText)}</q>` : 'Contextual pattern detected.'}</div>
                <div class="incident-meta">${this.escape(timing)}${signalKinds.length ? ` · ${this.escape(signalKinds.join(', '))}` : ''}</div>
            </article>`;
        }).join('');
    }

    renderWarnings(warnings) {
        this.element('warningsList').innerHTML = warnings.map((warning) => `<li>${this.escape(warning)}</li>`).join('');
    }

    showToast(message) {
        const toast = this.element('toast');
        toast.textContent = message;
        toast.hidden = false;
        window.clearTimeout(this.toastTimer);
        this.toastTimer = window.setTimeout(() => { toast.hidden = true; }, 4000);
    }

    formatLabel(value) {
        return String(value || '').replaceAll('_', ' ').replace(/\b\w/g, (letter) => letter.toUpperCase());
    }

    formatTime(milliseconds) {
        if (milliseconds == null) return 'Untimed';
        const totalTenths = Math.round(Math.max(0, Number(milliseconds)) / 100);
        const minutes = Math.floor(totalTenths / 600);
        const seconds = ((totalTenths % 600) / 10).toFixed(1).padStart(4, '0');
        return `${minutes}:${seconds}`;
    }

    formatBytes(bytes) {
        if (bytes < 1024) return `${bytes} B`;
        if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
        return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
    }

    escape(value) {
        return String(value ?? '')
            .replaceAll('&', '&amp;')
            .replaceAll('<', '&lt;')
            .replaceAll('>', '&gt;')
            .replaceAll('"', '&quot;')
            .replaceAll("'", '&#039;');
    }
}

document.addEventListener('DOMContentLoaded', () => new HarmDashboard());
