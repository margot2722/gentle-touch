"""The scene: a robot arm that holds a probe, above a soft patient.

Run:  python scene.py --view   -> opens the 3D viewer
      python scene.py          -> saves scene.png
"""
import sys

import mujoco
import numpy as np

ROBOT = "mujoco_menagerie/franka_emika_panda/scene.xml"
START = [0, 0.2, 0, -2.0, 0, 2.2, 0.7853]   # 7 joint angles (radians): hand above the patient
RADIUS = 0.015                    # the end of the probe is a ball of 1.5 cm
CENTRE = np.array([0.5, 0.0])     # middle of the patient on the table, in metres
SIZE = np.array([0.16, 0.26])     # half size of the patient
GRID = 241                        # points per side in the drawing of the skin


class Patient:
    """The skin. We compute its push ourselves: like a spring, the deeper the probe, the harder it pushes."""

    def __init__(self, height_error=0.0, breathing=0.0, bump=0.0, bump_y=0.0, stiffness=600.0, phase=0.0):
        self.height_error = height_error      # the patient is higher or lower than planned (m)
        self.breathing = breathing            # how far the skin goes up and down (m)
        self.bump, self.bump_y = bump, bump_y # a bump that is not in the plan (m)
        self.stiffness = stiffness            # newtons per metre: 600 means 6 N for 1 cm
        self.phase = phase

    @staticmethod
    def planned_height(x, y):
        """The skin height the robot expects: a rounded body, 12 cm high in the middle."""
        u, v = (x - CENTRE[0]) / SIZE[0], (y - CENTRE[1]) / SIZE[1]
        return 0.12 * np.sqrt(np.clip(1 - u**2 - v**2, 0, None))

    def height(self, x, y, t):
        """The real skin height at time t."""
        bump = self.bump * np.exp(-((x - CENTRE[0])**2 + (y - self.bump_y)**2) / (2 * 0.025**2))
        breath = self.breathing * np.sin(2 * np.pi * 0.25 * t + self.phase)     # 15 breaths a minute
        return self.planned_height(x, y) + self.height_error + bump + breath

    def push(self, ball, speed, t):
        """The force of the skin on the probe (a 3D vector), and how deep the probe is."""
        x, y, z = ball
        e = 1e-4
        now = self.height(x, y, t)
        slope = np.array([-(self.height(x + e, y, t) - now) / e, -(self.height(x, y + e, t) - now) / e, 1])
        out = slope / np.linalg.norm(slope)                  # direction pointing out of the skin
        depth = (now - z) * out[2] + RADIUS
        if depth <= 0:
            return np.zeros(3), 0.0
        rising = (self.height(x, y, t + e) - now) / e        # breathing speed
        going_in = (rising - speed[2]) * out[2] - speed[:2] @ out[:2]
        force = max(0, self.stiffness * depth + 10 * going_in)
        slide = speed - (speed @ out) * out
        friction = -0.1 * force * slide / max(np.linalg.norm(slide), 0.005)     # little friction: there is gel
        return force * out + friction, depth


def build():
    spec = mujoco.MjSpec.from_file(ROBOT)
    for key in list(spec.keys):
        spec.delete(key)
    # Take the fingers off: the robot holds a probe instead.
    for thing in list(spec.equalities) + list(spec.tendons) + [spec.actuator("actuator8")]:
        spec.delete(thing)
    for name in ("left_finger", "right_finger"):
        spec.delete(spec.body(name))
    for body in spec.bodies[1:]:
        body.gravcomp = 1                                    # like the real arm, it carries its own weight

    floor = next(g for g in spec.geoms if g.name == "floor")
    floor.material, floor.rgba = "", [0.32, 0.36, 0.42, 1]

    for light in spec.lights:
        light.castshadow = False
        light.diffuse, light.pos, light.dir = [0.45] * 3, [1.0, 1.5, 1.2], [-0.35, -0.8, -0.55]
    spec.visual.headlight.diffuse, spec.visual.headlight.ambient = [0.3] * 3, [0.3] * 3
    spec.visual.headlight.specular = [0, 0, 0]

    probe = spec.body("hand").add_body(name="probe", pos=[0, 0, 0.06])
    probe.gravcomp = 1
    look = dict(contype=0, conaffinity=0)
    probe.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, 0, 0, 0.07], size=[0.018, 0, 0],
                   rgba=[0.92, 0.93, 0.95, 1], mass=0.15, **look)
    probe.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0.07, 0, 0, 0.10], size=[RADIUS, 0, 0],
                   rgba=[0.1, 0.35, 0.7, 1], mass=0.05, **look)
    probe.add_site(name="ball", pos=[0, 0, 0.10])
    probe.add_site(name="sensor", pos=[0, 0, 0])
    spec.add_sensor(name="force", type=mujoco.mjtSensor.mjSENS_FORCE, objtype=mujoco.mjtObj.mjOBJ_SITE,
                    objname="sensor")

    spec.add_hfield(name="skin", nrow=GRID, ncol=GRID, size=[*SIZE, 0.21, 0.01], userdata=np.zeros(GRID * GRID))
    spec.worldbody.add_geom(name="skin", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="skin", pos=[*CENTRE, -0.01],
                            rgba=[0.85, 0.58, 0.46, 1], **look)
    spec.worldbody.add_camera(name="photo", pos=[1.35, -0.62, 0.66], fovy=25,
                              xyaxes=[0.58, 0.81, 0, -0.32, 0.23, 0.92])
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:] = data.ctrl[:] = START
    mujoco.mj_forward(model, data)
    return model, data


def draw_skin(model, patient, t, ball=None, depth=0.0):
    """Only for the pictures: draw the skin, with a dent under the probe."""
    x, y = np.meshgrid(np.linspace(-1, 1, GRID) * SIZE[0] + CENTRE[0], np.linspace(-1, 1, GRID) * SIZE[1] + CENTRE[1])
    z = patient.height(x, y, t)
    if depth > 0:
        away = np.hypot(x - ball[0], y - ball[1])
        dent = z - depth * np.exp(-(away / 0.03)**2)
        under = ball[2] - np.sqrt(np.clip(RADIUS**2 - away**2, 0, None))
        z = np.where(away < RADIUS, np.minimum(dent, under - 0.0005), dent)
    z = np.where(patient.planned_height(x, y) > 0, z, -0.01)          # nothing outside the body
    model.hfield_data[:] = np.clip((z + 0.01) / 0.21, 0, 1).ravel()


if __name__ == "__main__":
    model, data = build()
    draw_skin(model, Patient(), 0)
    if "--view" in sys.argv:
        import mujoco.viewer
        mujoco.viewer.launch(model, data)
    else:
        from PIL import Image
        with mujoco.Renderer(model, 720, 960) as r:
            r.update_scene(data, "photo")
            Image.fromarray(r.render()).save("scene.png")
