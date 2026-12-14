"""A geometric design proof, NOT the diffracted replay or the appearance of a recorded BD-R."""

import argparse
import math
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def project(x, y, z, ex, ey, distance=530.0):
    return (distance * x - z * ex) / (distance - z), (distance * y - z * ey) / (
        distance - z
    )


class Proof:
    def __init__(self, folder):
        self.rgba = np.array(Image.open(folder / "color.png").convert("RGBA"))
        self.z = cv.imread(str(folder / "depth.png"), -1)
        self.normal = (
            np.asarray(Image.open(folder / "normal.png").convert("RGB"), np.float32)
            / 127.5
            - 1
        )
        self.n = self.rgba.shape[0]
        if (
            self.z.shape != (self.n, self.n)
            or self.z.dtype != np.uint16
            or self.normal.shape != (self.n, self.n, 3)
        ):
            raise ValueError(
                "Expect square aligned RGBA + grayscale16 depth + RGB normals"
            )
        self.z = np.where(
            self.rgba[:, :, 3] > 0, -8.0 + 7.0 * self.z.astype("f") / 65535, 0.0
        ).astype("f")

    def view(self, ax, ay, width=1200, span=124, center=(0.0, 0.0)):
        # Camera coordinates in mm. The outer disc is stationary; ONLY the contents move.
        ex, ey = np.tan(np.radians(np.array([ax, ay], np.float32))) * 530
        x = (np.arange(width, dtype="f") + 0.5 - width / 2) * (span / width) + center[0]
        y = (
            -(np.arange(width, dtype="f") + 0.5 - width / 2) * (span / width)
            + center[1]
        )
        X, Y = np.meshgrid(x, y)
        r = np.hypot(X, Y)
        # Nearest projected sample wins. Oversampled forward splat leaves disocclusions visible, no invented backs.
        margin = 2.25
        pp = self.n / 120
        lo, hi = (
            np.maximum(
                0,
                (
                    (np.array([center[0], -center[1]]) - span / 2 - margin + 60) * pp
                ).astype(int),
            ),
            np.minimum(
                self.n,
                (
                    (np.array([center[0], -center[1]]) + span / 2 + margin + 60) * pp
                ).astype(int),
            ),
        )
        v, u = np.nonzero(self.z[lo[1] : hi[1], lo[0] : hi[0]] < 0)
        u += lo[0]
        v += lo[1]
        z = self.z[v, u]
        px, py = project((u + 0.5) / pp - 60, 60 - (v + 0.5) / pp, z, ex, ey)
        q = self.n * (span / 120)
        side = int(min(2048, q))
        sx = np.floor((px - center[0]) * side / span + side / 2).astype("i")
        sy = np.floor((center[1] - py) * side / span + side / 2).astype("i")
        inside = (sx >= 0) & (sx < side) & (sy >= 0) & (sy < side)
        dest = (sy * side + sx)[inside]
        src = (v * self.n + u)[inside]
        # Depth is uint16; the source index breaks ties reproducibly.
        packed = (self.depth_code(src) << 32) | (src + 1)
        buffer = np.zeros(side * side, "int64")
        np.maximum.at(buffer, dest, packed)
        ii = np.flatnonzero(buffer)
        idx = (buffer[ii] & 0xFFFFFFFF) - 1
        colors = self.rgba.reshape(-1, 4)[idx, :3].astype("f")
        norm = self.normal.reshape(-1, 3)[idx]
        shade = np.maximum(0, norm @ np.array([-0.36, 0.48, 0.8], "f"))
        layer = np.zeros((side * side, 4), np.uint8)
        layer[ii, :3] = np.clip(colors * (0.79 + 0.21 * shade[:, None]), 0, 255).astype(
            "uint8"
        )
        layer[ii, 3] = 255
        layer = layer.reshape(side, side, 4)
        # Fill only single-raster sampling pinholes, never a missing back surface.
        pin = (
            cv.morphologyEx(layer[:, :, 3], cv.MORPH_CLOSE, np.ones((3, 3), "uint8"))
            > 0
        ) & (layer[:, :, 3] == 0)
        layer[pin] = cv.dilate(layer, np.ones((3, 3), "uint8"))[pin]
        layer = cv.resize(
            layer,
            (width, width),
            interpolation=cv.INTER_AREA if side >= width else cv.INTER_CUBIC,
        )
        live = (r >= 26) & (r <= 56)
        base = np.zeros((width, width, 3), np.float32)
        base[:] = [12, 16, 30]
        base[r < 60] = [24, 30, 49]
        base[live] = [7, 9, 20]
        for radius, thick, col in [
            (59.5, 0.25, (145, 163, 190)),
            (58.5, 0.15, (74, 97, 139)),
            (24.4, 0.18, (95, 115, 157)),
            (21.0, 0.13, (70, 90, 135)),
            (8, 0.46, (147, 164, 206)),
        ]:
            base[abs(r - radius) < thick] = col
        base[r < 7.5] = [8, 10, 20]
        a = layer[:, :, 3:4] / 255.0
        base[live] = (base * (1 - a) + layer[:, :, :3])[live]
        return Image.fromarray(base.clip(0, 255).astype("uint8"))

    def depth_code(self, i):
        return np.round((self.z.ravel()[i] + 8) * (65535 / 7)).astype("int64")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("maps", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--video", action="store_true")
    p.add_argument(
        "--font", help="Optional TrueType font (default: Pillow's built-in font)"
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv.setNumThreads(2)
    src = Proof(args.maps)
    src.view(0, 0, 1600).save(args.out / "Quartet-layout.webp", quality=96)
    if not args.video:
        return
    # Four close-ups plus the layout; camera orbits behind the plane of the artwork.
    size = 900
    fps = 24
    duration = 16
    # Resolve fonts before starting ffmpeg so a bad path cannot truncate a prior video.
    try:
        fonts = [
            ImageFont.truetype(args.font, size)
            if args.font
            else ImageFont.load_default(size=size)
            for size in (32, 24, 22)
        ]
    except OSError as exc:
        p.error(f"Cannot load --font {args.font}: {exc}")
    ff = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{size}x{size + 144}",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            "-threads",
            "4",
            "-movflags",
            "+faststart",
            str(args.out / "Quartet-Depth-Study.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    scenes = [
        (0, 0, "AI-CHAN QUARTET"),
        (-29.05, 29.05, "DEEPSEEK"),
        (29.05, 29.05, "CLAUDE"),
        (-29.05, -29.05, "GEMINI"),
        (29.05, -29.05, "GPT"),
        (0, 0, "AI-CHAN QUARTET"),
    ]
    colors = ["#d4daef", "#8ed9fa", "#ffc59e", "#d2b5ff", "#f9f7ff", "#d4daef"]
    for f in range(fps * duration):
        t = f / fps
        i = np.searchsorted([2, 5, 8, 11, 14], t, side="right")
        cx, cy, label = scenes[i]
        phase = 2 * math.pi * ((t - 2) / 3 if i in range(1, 5) else (t / 2))
        ax = 8 * math.sin(phase)
        ay = 5 * math.sin(phase * 2 + 0.3)
        image = src.view(ax, ay, size, 124 if i in (0, 5) else 36, (cx, cy))
        out = Image.new("RGB", (size, size + 144), "#0c101e")
        out.paste(image, (0, 72))
        draw = ImageDraw.Draw(out)
        draw.text((26, 36), label, font=fonts[0], anchor="lm", fill=colors[i])
        draw.text(
            (size - 25, 36), "DEPTH PREVIEW", font=fonts[1], fill="white", anchor="rm"
        )
        draw.text(
            (26, size + 108),
            "Color artwork · not optical playback",
            font=fonts[2],
            fill="#c5cce4",
            anchor="lm",
        )
        draw.text(
            (size - 25, size + 108),
            f"X {ax:+4.1f}°   Y {ay:+4.1f}°",
            font=fonts[1],
            fill=colors[i],
            anchor="rm",
        )
        ff.stdin.write(out.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit(f"ffmpeg failed with exit code {ff.returncode}")


if __name__ == "__main__":
    main()
