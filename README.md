# Microduck Stunt Show 🦆🔥

A tiny robot duck does big stunts: trampoline somersaults, and a jump through a
burning ring on roller skates. A crowd of Microducks goes wild, three Reachy
Minis hold up the score cards.

Everything runs in [MuJoCo](https://github.com/google-deepmind/mujoco) with the
[Microduck](https://github.com/pollen-robotics/microduck_rl) robot model.
**Simulation only, just for fun:** a real Microduck would not survive any of this.

![The duck jumps through the burning ring](docs/stunt.gif)

**[▶ Watch it with sound](docs/stunt.mp4)**. The skate beat, the fire and all the quacking are synthesized in Python.

| Act | Stunt | Status |
|---|---|---|
| 1 | [Trampoline somersault](#act-1-the-trampoline-) | ✅ trained nets, flips and ends standing (not every time, see below) |
| 2 | [Ring of fire on roller skates](#act-2-the-ring-of-fire-) | 🚧 jumps through the ring and touches down on the ramp, then still falls over |

## Act 1: the trampoline 🤸

Hop off the diving board, land on the trampoline, front flip on the rebound,
land on the feet, stand up straight.

![Board, trampoline, flip, stand](docs/board_flip_stand_gala.gif)

This one is learned: reinforcement learning (PPO, with mjlab and rsl_rl), trained
in stages on a single RTX 5090. One net does the flip. 0.3 s after the landing it
hands over to a second net, which stands the duck up.

- 4 of 5 hops off the board end in a flip and a straight stand.
- From starts in mid-air it is 26 of 64.

The trained nets are on Hugging Face:
[DenRakEiw/microduck-trampoline](https://huggingface.co/DenRakEiw/microduck-trampoline).
The arena comes in two looks, `pastel` and `gala`:

| `pastel` | `gala` |
|---|---|
| ![pastel arena](docs/hero.jpg) | ![gala arena](docs/hero_gala.jpg) |

**[All the details](docs/TRAMPOLINE.md):** arena physics, every training stage, what failed, and how to run it.

## Act 2: the ring of fire 🔥

A skate park at night. The duck rolls down the ramp, takes off at about 2.5 m/s
and flies through a burning ring, with at least 7 cm between it and the tube.

| | |
|---|---|
| ![arena](docs/stunt_arena.jpg) | ![ring](docs/stunt_ring.jpg) |
| ![jury](docs/stunt_jury.jpg) | ![crowd](docs/stunt_crowd.jpg) |

**Where it stands (work in progress):**

- The run in the video is a real physics simulation, but it stops shortly before
  the duck tips over, about 1.3 m after touchdown.
- There is no neural net yet. A small hand-built balance controller drives the duck, with
  parameters found by a CMA-ES search on the CPU. It only works from this exact
  start; small changes make it fall earlier.
- The skate wheels use a more realistic inertia than the original robot model
  (`armature` 2e-6 instead of 1e-4). With the original value the wheels brake the feet downhill
  and the duck tips forward right away.
- Next step: train a real net that lands, brakes and stays on its feet.

### The sound

`stunt_sound.py` builds the whole soundtrack from code, without samples:

- The star speaks with a Python port of the robot's own voice synth (`quack.py`).
- Each of the 44 fans gets its own voice. They hush in slow motion and explode on the landing.
- Rolling noise, take-off and touchdown follow the simulated run, slow motion included.
- The music is an original little skate beat with a quacking lead. It drops exactly on the landing.

### Try it

Needs `mujoco`, `numpy`, `scipy`, `pillow`, `imageio`, `imageio-ffmpeg` and the
robot model from [microduck_rl](https://github.com/pollen-robotics/microduck_rl):
install `mjlab_microduck`, or point `MICRODUCK_XML_DIR` to its `robot/microduck` folder.

```bash
# render the recorded run, then add the sound
python render_stunt_video.py assets/stunt/preview_run.npz --out renders/stunt/stunt.mp4
python stunt_sound.py assets/stunt/preview_run.npz --video renders/stunt/stunt.mp4 --out renders/stunt/stunt_sound.mp4

# simulate the run again from the controller parameters (this one shows the fall)
python render_stunt_video.py assets/stunt/reflex_params.npz --out renders/stunt/full_run.mp4

# search for a better controller (CPU)
python stunt_reflex.py --nominal --gens 80 --workers 8 --init assets/stunt/reflex_params.npz --out renders/stunt/reflex.npz
```

| File | What it does |
|---|---|
| `stunt_track.py` | ramp geometry and physics |
| `stunt_arena.py` | the skate park, the fire, the crowd, the jury |
| `stunt_reflex.py` | balance controller and its parameter search |
| `render_stunt_video.py` | camera cuts and rendering |
| `stunt_sound.py`, `quack.py` | soundtrack and duck voices |
| `make_stunt_textures.py` | draws the graffiti, wood and banners (needs Edge or Chrome) |

## Credits and licences

- Microduck robot model and the base RL environment:
  [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl), Apache-2.0.
  Not copied here, loaded from the installed package.
- Reachy Mini model: [pollen-robotics/reachy_mini](https://github.com/pollen-robotics/reachy_mini),
  Apache-2.0, converted meshes in `assets/reachy/` (see `NOTICE.md` there).
- `quack.py`: from [pollen-robotics/microduck_emotions](https://github.com/pollen-robotics/microduck_emotions),
  Apache-2.0, a port of the voice synth in [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck).
- The Hugging Face and Pollen Robotics logos belong to their owners and are not
  covered by this repository's licence. This is an unofficial fan project.
- [mjlab](https://github.com/mujocolab/mjlab), MuJoCo, MuJoCo Warp, rsl_rl.
- The trampoline was inspired by HannesVonEssen's microduck-swing on Hugging Face.

This repository: Apache-2.0.
