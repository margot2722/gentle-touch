"""Makes demo.gif: the same patient, with the two methods side by side."""
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from control import LOWER, SCAN, TARGET, run
from scene import Patient, draw_skin

W, H, GRAPH = 400, 330, 130
TOP = 20                                       # top of the graph, in newtons
GREEN, RED, INK = (20, 140, 80), (205, 50, 45), (40, 45, 55)


def film(patient, mode):
    frames, renderer = [], []

    def on_frame(model, data, patient, ball, depth, log):
        if not renderer:
            renderer.append(mujoco.Renderer(model, H, W))
        if len(log) % 10:                      # 10 pictures per second
            return
        draw_skin(model, patient, data.time, ball, depth)
        mujoco.mjr_uploadHField(model, renderer[0]._mjr_context, 0)
        renderer[0].update_scene(data, "photo")
        frames.append((renderer[0].render().copy(), np.array(log)))

    run(patient, mode, on_frame=on_frame)
    renderer[0].close()
    return frames


def panel(picture, log, title):
    im = Image.new("RGB", (W, 34 + H + GRAPH), "white")
    im.paste(Image.fromarray(picture), (0, 34))
    d = ImageDraw.Draw(im)
    font, small = ImageFont.load_default(17), ImageFont.load_default(13)
    d.text((10, 7), title, INK, font)
    left, right, bottom, top = 34, W - 10, 34 + H + GRAPH - 12, 34 + H + 12
    y = lambda n: bottom - (bottom - top) * min(n, TOP) / TOP
    d.rectangle([left, y(TARGET + 1), right, y(TARGET - 1)], fill=(205, 238, 218))
    for n in (0, 5, 10, 15, 20):
        d.text((8, y(n) - 8), str(n), (120, 125, 135), small)
        d.line([left, y(n), right, y(n)], (228, 230, 234))
    colour = GREEN if abs(log[-1, 1] - TARGET) < 1 else RED
    points = [(left + (right - left) * t / (LOWER + SCAN), y(n)) for t, n in log[::3, :2]]
    if len(points) > 1:
        d.line(points, INK, 2)
    d.ellipse([points[-1][0] - 4, points[-1][1] - 4, points[-1][0] + 4, points[-1][1] + 4], fill=colour)
    d.text((W - 92, 7), f"{log[-1, 1]:.1f} N", colour, font)
    return im


if __name__ == "__main__":
    patient = Patient(height_error=0.004, breathing=0.008, bump=0.010, bump_y=0.03, stiffness=700)
    both = [film(patient, m) for m in ("fixed", "feel")]
    frames = []
    for a, b in zip(*both):
        im = Image.new("RGB", (2 * W + 10, 34 + H + GRAPH), "white")
        im.paste(panel(*a, "Follows the plan"), (0, 0))
        im.paste(panel(*b, "Feels the force"), (W + 10, 0))
        frames.append(im)
    # A GIF has few colours. We add big red, green and blue squares so that these are kept.
    sample = Image.new("RGB", (frames[60].width, frames[60].height + 100), "white")
    sample.paste(frames[60], (0, 0))
    for i, colour in enumerate((RED, GREEN, INK, (26, 89, 178), (205, 238, 218))):
        sample.paste(colour, (i * 150, frames[60].height, i * 150 + 150, frames[60].height + 100))
    palette = sample.quantize(160)
    small = [f.quantize(palette=palette, dither=0) for f in frames]
    small[0].save("demo.gif", save_all=True, append_images=small[1:], duration=100, loop=0)
