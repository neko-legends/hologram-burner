# Lightdesk

Local Three.js preview of color, height and normal maps. This is a perspective relief study, **not** an optical replay, print file or prediction of diffraction on a disc.

## Run

From `studio/` with Node 24 and npm:

```sh
npm ci
npm run dev
# or build the static version and exercise it in Chromium:
npm run build
npm test
```

Serve the contents of `dist/` over static HTTP, including `samples/`. Paths are relative; a subdirectory is fine. No backend, CDN, uploads or persistence. Use a current browser with WebGL 2 and `createImageBitmap`. Tests start their own loopback Vite preview of the **existing build** using Playwright Core and SwiftShader. Set `CHROMIUM` if Chromium isn't `/usr/lib/chromium/chromium`; set `CAPTURES` to an existing directory to write the desktop and phone QA views.

## Work with a set

- Choose Silver Dragon or DeepSeek, or drop files named e.g. `study_color.png`, `study_depth.png`, `study_normal.png` together anywhere. For arbitrary names click or drop on each thumbnail in any order. PNG, JPEG and WebP; use PNG for alpha and lossless data.
- The first accepted custom file clears **all** sample maps. Missing inputs use neutral gray color, zero relief or a forward normal, as marked on the thumbnails. Later files replace the corresponding custom slots. To start another aspect ratio, drop all three new files together or choose a sample before the first replacement. A bad batch leaves the previous preview intact.
- Align the same crop across all maps. Resolutions may differ; aspect ratios must agree within 1%. Color is sRGB and supplies the silhouette. Depth uses red, white near; normals are linear RGB with OpenGL +Y up. Invert depth or flip green for opposite conventions. For missing normal data use a forward-facing normal (128, 128, 255), not mid-gray: vectors near zero have no reliable direction when normalized. The browser preview may reduce 16-bit depth to 8-bit. Dimensions must fit the browser's texture limit.
- Orbit by dragging or touching the preview. Move light with the other tool, Shift-drag or the gold pad. Focus the canvas and use arrows (Shift for light), `+` / `-` for zoom, or use the wheel. Focus the pad for light arrows. Reset restores the default settings, not the files.
- Flat shows the unlit original front-on. Depth and Normals inspect the data on an undisplaced plane. Relief uses a displaced grid, a warm point light and ambient fill. The grid smooths height steps; extreme angles or high depth can stretch edges. There is no hidden geometry behind the image. Save PNG exports the current canvas with its backdrop, without controls.

## Reproducible frames

Wait for `window.lightdesk.get().ready`. `await lightdesk.sample('dragon')` or `await lightdesk.sample('whale')` loads a set. `lightdesk.set({mode:'relief', yaw:10, pitch:0, lightX:-.48, lightY:.56, depth:.55, intensity:1, zoom:1})` updates controls and draws synchronously, stopping motion unless `auto:true` is supplied. Read `lightdesk.canvas` for the frame. Angles are degrees (yaw ±35, pitch ±24); light axes ±1 with positive Y up, depth 0–1, intensity 0–2, zoom 0.6–1.6. Other fields: `invert`, `flip`, `tool` (`orbit` or `light`); modes `flat`, `relief`, `depth`, `normal`.

## Artwork

Portraits adapted by Neko Legends from [AI Girls 3D by Manny / ningfangtianwai-pixel](https://github.com/ningfangtianwai-pixel/ai-girls-3d), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). New poses, compositions, color art, estimated maps and silhouette preparation; see [sample credits](public/samples/CREDITS.txt). No endorsement implied.
