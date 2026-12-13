// A worker has its own module registry. Carry over the release query from
// the page so an earlier quantizer cannot process a new color-card request.
self.onmessage = async event => {
    const module = await import('./raster.js' + self.location.search).catch(() => null);
    if (!module) { self.postMessage({fallback: true}); return; }
    try {
        self.postMessage({pattern: module.fromPixels(...event.data)});
    } catch (error) {
        self.postMessage({error: error.message});
    }
};
