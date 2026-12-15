# Lightdesk — interactive color, depth and normal study

Goal: judge the artwork with separate camera and light controls, without touching a drive. Integration includes `kai/bd-lightdesk` (accepted review of `67d1181`) and the two sample sets. Tested tree `79b508e` on `cacbd04`; this receipt adds no runtime changes.

- [x] From `studio/`: `npm ci --offline --no-audit --no-fund`, `npm run build`, `npm test`. Chromium WebGL 2 passed orbit, lighting, displacement, flat invariance, import transactions, bad inputs, PNG and responsive layout. Nonblocking Vite bundle size warning.
- [x] Separate Radeon Chromium check of the static build: imported the three 1920² Quartet images, dragged camera and light separately, saved PNG, checked 320–1440 px viewport widths. Only app and bundled sample requests observed.
- [x] Inspected both sample portraits at opposing angles and the stacked phone layout. Recorded a 24 s, 720-frame demonstration of this interface, supplied separately from the repo.

Limits: browser-sized height precision, stretched edges at steep viewing angles and invalid normals near zero (use a forward normal, not gray). No physical phone test or optical playback claim. No changes to the recording pipeline.
