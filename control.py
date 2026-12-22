"""Two ways to slide a probe on the skin.

fixed : the robot follows the path that was planned. It does not feel anything.
feel  : the robot reads its force sensor and goes up or down to keep the same push.
"""
import mujoco
import numpy as np

from scene import CENTRE, RADIUS, Patient, build

TARGET = 5.0          # the push we want, in newtons (about the weight of half a litre of water)
GAIN = 0.02           # for each newton missing, go down at 2 cm per second
FASTEST = 0.06        # never go up or down faster than 6 cm per second
CONTROL = 0.01        # the robot decides 100 times per second
PLANNED_STIFFNESS = 600.0
LOWER, SCAN = 2.0, 8.0           # seconds: first go down on the skin, then slide
FROM, TO = -0.10, 0.10           # slide 20 cm along the patient


class Arm:
    def __init__(self, model, data):
        self.model, self.data = model, data
        self.ghost = mujoco.MjData(model)      # a copy, to compute joint angles without moving the real arm
        self.q = data.qpos[:7].copy()
        self.site = model.site("ball").id
        self.probe = model.body("probe").id
        self.down = data.site_xmat[self.site].reshape(3, 3).copy()

    def straighten(self):
        """Before we start: find the joint angles that put the probe exactly vertical above the start."""
        self.down = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])
        for _ in range(200):
            self.aim([CENTRE[0], FROM, 0.20])
        self.data.qpos[:] = self.data.ctrl[:] = self.q
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def aim(self, point):
        """Inverse kinematics: one small step of the 7 joints towards `point`, probe vertical."""
        g, m = self.ghost, self.model
        g.qpos[:] = self.q
        mujoco.mj_kinematics(m, g)
        mujoco.mj_comPos(m, g)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, g, jp, jr, self.site)
        rot = g.site_xmat[self.site].reshape(3, 3)
        turn = 0.5 * sum(np.cross(rot[:, i], self.down[:, i]) for i in range(3))
        J = np.vstack([jp, jr])
        step = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), np.concatenate([point - g.site_xpos[self.site], turn]))
        before = self.q
        self.q = np.clip(self.q + np.clip(step, -0.05, 0.05), m.jnt_range[:7, 0], m.jnt_range[:7, 1])
        # The motors of this arm answer 0.1 s late. Aiming a little ahead removes the delay.
        self.data.ctrl[:7] = self.q + 0.1 * (self.q - before) / CONTROL


def run(patient, mode, seed=0, on_frame=None):
    """Do one scan. Return the time, the real push and the push that the sensor read."""
    rng = np.random.default_rng(seed)
    model, data = build()
    arm = Arm(model, data)
    arm.straighten()
    z = 0.20
    felt = 0.0
    log, weight = [], []
    inner = round(CONTROL / model.opt.timestep)
    jac = np.zeros((3, model.nv))
    for step in range(round((LOWER + SCAN) / CONTROL)):
        t = step * CONTROL
        y = FROM + (TO - FROM) * np.clip((t - LOWER) / SCAN, 0, 1)

        if mode == "feel":
            # Too soft: go down. Too hard: go up.
            z -= CONTROL * np.clip(GAIN * (TARGET - felt), -FASTEST, FASTEST)
        else:
            # Press as deep as needed for 5 N, if the patient is exactly as planned.
            plan = Patient.planned_height(CENTRE[0], y) + RADIUS - TARGET / PLANNED_STIFFNESS
            z = plan + (0.20 - plan) * np.clip(1 - t / (LOWER * 0.75), 0, 1)
        arm.aim(np.array([CENTRE[0], y, z]))

        for _ in range(inner):
            ball = data.site_xpos[arm.site]
            mujoco.mj_jacSite(model, data, jac, None, arm.site)
            force, depth = patient.push(ball, jac @ data.qvel, data.time)
            data.xfrc_applied[arm.probe] = [*force, *np.cross(ball - data.xipos[arm.probe], force)]
            mujoco.mj_step(model, data)

        # The sensor is between the hand and the probe. It is noisy, so we smooth it a little.
        # In the air it reads the weight of the probe, so we remove that value.
        reading = data.sensor("force").data[2] + rng.normal(0, 0.2)
        if t < 0.3:
            weight.append(reading)
            reading, z = np.mean(weight), 0.20
        felt += 0.4 * (reading - np.mean(weight) - felt)
        log.append((t, force[2], felt))
        if on_frame:
            on_frame(model, data, patient, ball, depth, log)
    return np.array(log)


def score(log):
    """Numbers for one scan, from 0.5 s after the start of the slide."""
    push = log[log[:, 0] > LOWER + 0.5, 1]
    return {"error": np.abs(push - TARGET).mean(), "hardest": push.max(),
            "good": 100 * np.mean(np.abs(push - TARGET) < 1), "lost": 100 * np.mean(push < 0.5)}


if __name__ == "__main__":
    patient = Patient(height_error=0.005, breathing=0.008, bump=0.008)
    for mode in ("fixed", "feel"):
        s = score(run(patient, mode))
        print(f"{mode:6s} average error {s['error']:.1f} N   hardest push {s['hardest']:.1f} N   "
              f"good push {s['good']:.0f} % of the time   lost the skin {s['lost']:.0f} %")
