const recorderUrl = chrome.runtime.getURL('recorder.html');
let changing = false;

function showStatus(text, color, title) {
    return Promise.all([
        chrome.action.setBadgeText({ text }),
        chrome.action.setBadgeBackgroundColor({ color }),
        chrome.action.setTitle({ title: `Profanity Demo Capture — ${title}` }),
    ]);
}

chrome.runtime.onMessage.addListener(message => {
    if (message.target === 'worker' && message.type === 'capture-status') {
        showStatus(message.text, message.color, message.title).catch(console.error);
    }
});

chrome.action.onClicked.addListener(async tab => {
    if (changing) return;
    changing = true;
    try {
        const contexts = await chrome.runtime.getContexts({
            contextTypes: ['OFFSCREEN_DOCUMENT'],
            documentUrls: [recorderUrl],
        });
        if (contexts.length) {
            const { phase } = await chrome.runtime.sendMessage({ target: 'recorder', type: 'status' });
            if (phase === 'processing') return;
            if (phase === 'recording') {
                await chrome.runtime.sendMessage({ target: 'recorder', type: 'stop' });
                return;
            }
        }

        const { demoToken } = await chrome.storage.local.get('demoToken');
        if (!demoToken) {
            await chrome.runtime.openOptionsPage();
            return;
        }
        if (!contexts.length) {
            await chrome.offscreen.createDocument({
                url: 'recorder.html',
                reasons: ['USER_MEDIA'],
                justification: 'Record up to 20 seconds of audio after the user starts tab capture.',
            });
        }
        const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id });
        const response = await chrome.runtime.sendMessage({ target: 'recorder', type: 'start', streamId, demoToken });
        if (!response.ok) throw new Error(response.message);
    } catch (error) {
        await showStatus('!', '#a34739', `${error.message} Try a regular browser tab.`);
    } finally {
        changing = false;
    }
});
