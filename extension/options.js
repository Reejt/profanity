const tokenInput = document.querySelector('#token');
const status = document.querySelector('#status');

chrome.storage.local.get('demoToken').then(({ demoToken }) => {
    if (demoToken) status.textContent = 'A token is saved.';
});

document.querySelector('form').addEventListener('submit', async event => {
    event.preventDefault();
    const demoToken = tokenInput.value.trim();
    if (!demoToken) {
        status.textContent = 'Enter a demo token.';
        return;
    }
    try {
        await chrome.storage.local.set({ demoToken });
        tokenInput.value = '';
        status.textContent = 'Token saved.';
    } catch {
        status.textContent = 'Chrome could not save the token.';
    }
});
