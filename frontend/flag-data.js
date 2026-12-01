const storagePrefix = 'profanity:flags:';

export function readBrowserFlags() {
    return Object.keys(localStorage)
        .filter(key => key.startsWith(storagePrefix))
        .flatMap(key => JSON.parse(localStorage.getItem(key)) ?? []);
}

export function sampleFlags(now = new Date()) {
    const alex = ['Alex Morgan', 'Product'];
    const nina = ['Nina Park', 'Operations'];
    const jamie = ['Jamie Rivera', 'Engineering'];
    const sara = ['Sara Mehta', 'Customer Success'];
    const daniel = ['Daniel Kim', 'Sales'];
    const slack = ['Slack', '#product-ops'];
    const eng = ['Slack', '#engineering'];
    const teams = ['Microsoft Teams', 'Operations sync'];
    const teamsChat = ['Microsoft Teams', 'Project chat'];
    const zoom = ['Zoom', 'Weekly sales review'];
    const launch = ['Zoom', 'Launch planning'];
    const insults = ['demeaning_insult', 'moderate', 60, 'You are useless on this project.'];
    const profanity = ['directed_profanity', 'moderate', 50, 'You’re such a damn idiot.'];
    const harassment = ['sexual_harassment', 'high', 80, 'Send me nude photos if you want this promotion.'];
    const threat = ['threat', 'severe', 95, 'I’m going to hurt you.'];
    const attack = ['identity_attack', 'severe', 85, 'People from your religion don’t belong here.'];
    const groups = [
        [[slack, alex, insults], [teams, nina, harassment, 74000], [eng, jamie, profanity], [zoom, daniel, insults, 192000]],
        [[slack, sara, profanity], [launch, null, threat, 312000], [eng, jamie, insults], [launch, alex, insults, 85000], [teamsChat, nina, profanity]],
        [[slack, alex, insults], [eng, null, profanity]],
        [[teams, nina, insults, 97000], [slack, sara, insults], [zoom, daniel, profanity, 41000], [eng, jamie, profanity], [teamsChat, nina, insults], [slack, alex, profanity]],
        [[slack, alex, harassment], [teams, nina, insults, 248000], [eng, jamie, profanity]],
        [[zoom, daniel, profanity, 67000], [slack, sara, insults], [teamsChat, nina, attack], [eng, jamie, insults], [launch, null, profanity, 58000]],
        [[slack, sara, insults], [teamsChat, nina, profanity], [zoom, daniel, threat, 39000], [slack, alex, profanity]],
        [[eng, jamie, insults]],
        [[teams, nina, insults, 41000], [slack, alex, profanity]],
        [[launch, null, profanity, 13000], [teamsChat, nina, insults]],
    ];
    const olderOffsets = [10, 16, 24];

    return groups.flatMap((group, day) => group.map(([source, attribution, finding, startMs], index) => {
        const offset = day < 7 ? day : olderOffsets[day - 7];
        const detectedAt = new Date(now);
        detectedAt.setDate(now.getDate() - offset);
        detectedAt.setHours(14 - index, [42, 18, 56, 23, 8, 31][index], 0, 0);
        const [platform, context] = source;
        const [category, band, score, quote] = finding;
        return {
            id: `sample-${day + 1}-${index + 1}`, type: startMs == null ? 'text' : 'audio',
            category, band, score, quote, platform, context,
            person: attribution?.[0], team: attribution?.[1],
            startMs, endMs: startMs == null ? null : startMs + 4200,
            detectedAt: detectedAt.toISOString(),
        };
    }));
}
