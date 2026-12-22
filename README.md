# Gentle touch

A simulated robot arm that slides a probe over soft skin and always presses with the same force, even when the patient breathes.

![demo](demo.gif)

Left: the robot follows its plan and presses too hard. Right: the robot feels the force and corrects.
The graph shows the push in newtons, and the green band is what we want.

## Why

For an ultrasound scan, the probe must touch the skin all the time, but never press too hard. A robot cannot
know exactly where the skin is: people breathe, move, and all have a different body. So it has to feel.

## How it works

1. **The skin** (`scene.py`) pushes back like a spring: the deeper the probe, the harder the push.
2. **The sensor** between the hand and the probe measures the push, 100 times per second, with some noise.
3. **The rule** (`control.py`): if the push is under 5 N, go down a little. If it is over 5 N, go up a little.
4. **The arm** turns this into movements of its 7 joints, with the probe always vertical.

The other method, "follows the plan", goes exactly where the skin should be and does not use the sensor.

## Results

50 random patients for each situation. The goal is a push of 5 N.

| Situation | Follows the plan: average error | Feels the force: average error | Hardest push, plan | Hardest push, feel |
|---|---|---|---|---|
| Exactly as planned | 0.3 N | 0.1 N | 4.8 N | 5.4 N |
| Up to 1 cm too high or too low | 2.7 N | 0.1 N | 9.8 N | 5.4 N |
| Breathing | 2.5 N | 0.4 N | 10.3 N | 6.0 N |
| Hidden bump | 1.3 N | 0.2 N | 11.3 N | 5.7 N |
| Softer or harder skin | 1.6 N | 0.1 N | 8.9 N | 5.4 N |
| **Everything together** | **4.3 N** | **0.4 N** | **26.3 N** | **6.1 N** |

When the patient is exactly as planned, both methods work. The sensor matters when something is different.
With everything together, the plan stays within 1 N of the goal 16 % of the time, and the sensor 99 %.

These patients were not used to choose the settings. Run `python test.py` to get the same numbers.

## What went wrong

- At first the robot pushed with more than 100 N. The sensor read nothing, because I applied the push of the skin
  to the joints and not to the probe. So the robot thought it was still in the air and kept going down.
  A real robot would need a second safety limit for this.
- The motors answer about 0.1 s late. The robot now aims a little ahead to cancel this delay.

## Limits

- It is a simulation. Real skin is not a perfect spring, and a real robot has other delays.
- The probe stays vertical. A real scan also needs it to follow the angle of the skin.
- The probe moves along one straight line.

## Run it

```bash
python3 -m venv venv && source venv/bin/activate
pip install mujoco numpy pillow
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie
cd mujoco_menagerie && git sparse-checkout set franka_emika_panda && cd ..
python control.py         # one patient, the two methods
python demo.py            # saves demo.gif
python scene.py --view    # opens the scene in 3D
python test.py            # the full test, a few minutes
```

## Credits

Built with help from Claude (AI). Simulator: [MuJoCo](https://mujoco.org). Robot model:
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
