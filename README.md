# Microduck Stunt Show 🦆🔥

A tiny robot duck does big stunts: trampoline somersaults, a jump through a
burning ring on roller skates, a night session in an empty swimming pool, a leap
from one skyscraper to the next, a burning loop at a midnight funfair, a ninja course
over moonlit water, a flying act in a pirate circus, and a backflip on a tiny BMX. A crowd of Microducks goes wild, three Reachy Minis hold
up the score cards.

Everything runs in [MuJoCo](https://github.com/google-deepmind/mujoco) with the
[Microduck](https://github.com/pollen-robotics/microduck_rl) robot model.
**Simulation only, just for fun:** a real Microduck would not survive any of this.

![The duck jumps through the burning ring](docs/stunt.gif)

**[▶ Watch it with sound](docs/stunt.mp4)**. The skate beat, the fire and all the quacking are synthesized in Python.

| Act | Stunt | Status |
|---|---|---|
| 1 | [Trampoline somersault](#act-1-the-trampoline-) | ✅ trained nets, flips and ends standing (not every time, see below) |
| 2 | [Ring of fire on roller skates](#act-2-the-ring-of-fire-) | 🚧 jumps through the ring and touches down on the ramp, then still falls over |
| 3 | [Pool session: big air and a rail grind](#act-3-the-pool-) | 🚧 both tricks work as rehearsed runs, clean endings still missing |
| 4 | [Skyscraper jump](#act-4-the-skyscrapers-) | 🚧 one rehearsed run lands on its wheels and rolls into the foam pit, not robust yet |
| 5 | [Loop of Death](#act-5-the-loop-of-death-) | 🚧 one rehearsed run goes all the way round and lands upright in the popcorn, not robust yet |
| 6 | [Dojo of Doom](#act-6-the-dojo-of-doom-) | 🚧 one rehearsed run clears the whole ninja course and hits the buzzer, not robust yet |
| 7 | [The Flying Quacks](#act-7-the-flying-quacks-) | 🚧 triple somersault from basket to basket, solo and as a pair; rehearsed, with a winch and a brake helping |
| 8 | [BMX Park](#act-8-the-bmx-park-) | 🚧 lands a backflip and rides away, in about 4 of 10 slightly disturbed runs; strapped to the bike |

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

### The sound of act 2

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

## Act 3: the pool 🌙

<img src="assets/logo/ducksher.png" alt="DUCKSHER" width="420">

An empty kidney-shaped pool behind a 70s bungalow, in the middle of the night.
Skating is strictly forbidden, and the caretaker is not amused.

| | |
|---|---|
| ![pool arena](docs/pool_arena.jpg) | ![caretaker](docs/pool_caretaker.jpg) |
| ![jump](docs/pool_jump.jpg) | ![grind](docs/pool_grind.jpg) |

### Big air

Down a 60 cm ramp, through the pool, up the wall and out: the wheels get about
20 cm above the rim. Then she drops back in and lands on her wheels.

![Jump out of the pool](docs/pool_jump.gif)

**[▶ Watch it with sound](docs/pool_jump.mp4)**

### Rail grind

Down the run-in, off the kicker at about 2.9 m/s, a quarter turn in the air, and
both skates land across the rail. She slides about 1.05 m of the 1.22 m rail.

![Rail grind](docs/pool_grind.gif)

**[▶ Watch it with sound](docs/pool_grind.mp4)**

**Where it stands (work in progress):**

- Both clips are real physics simulations with full collisions, and both stop while the duck
  is still up. At the end of the rail she stops for a moment and then tips over backwards.
  After the pool landing she gets wobbly.
- No neural net and no GPU training: a few posture keyframes plus balance feedback,
  found by a CMA-ES search on the CPU. Each trick is one rehearsed run from one exact
  start. It is not a robust skill.
- The runs are replayed from their parameters. Contacts are chaotic, so another MuJoCo
  version or CPU may give a different ending.
- The robot model has no collision shape between the skate wheels. For the grind I added
  a box under each skate frame (friction 0.15).

### Try it

Same requirements as act 2.

```bash
# the arena from every camera
python pool_arena.py

# check frames of both runs
python pool_video.py assets/stunt/pool_run.npz --seconds 3.04 --zoom --stills --out renders/pool/pool_jump.mp4
python grind_video.py assets/stunt/grind_run.npz --stills --out renders/pool/pool_grind.mp4

# the full video: render the frames, then run it again without --part to add the sound
python grind_video.py assets/stunt/grind_run.npz --part 0 1 --out renders/pool/pool_grind.mp4
python grind_video.py assets/stunt/grind_run.npz --out renders/pool/pool_grind.mp4
```

| File | What it does |
|---|---|
| `pool_track.py`, `pool_arena.py` | pool, ramps and rail; the whole night scene |
| `pool_reflex.py`, `pool_wall.py` | controller search for the ride and for the jump |
| `grind_reflex.py` | controller search for take-off, turn and slide |
| `pool_video.py`, `grind_video.py` | camera cuts, rendering, sound |
| `pool_check.py`, `grind_check.py`, `grind_run.py`, `grind_spin.py` | feasibility measurements: speed, rail fit, run-in height, turning in the air |
| `make_pool_textures.py`, `make_logo.py` | draw the graffiti and the DUCKSHER logo (needs Edge or Chrome) |

## Act 4: the skyscrapers 🌆

Sunset, two rooftops, a street far below, and a crane sign that says "Don't look down!".

![Skyscraper jump](docs/tower_jump.gif)

**[▶ Watch it with sound](docs/tower_jump.mp4)**

| | |
|---|---|
| ![rooftops](docs/tower_arena.jpg) | ![jump](docs/tower_gap.jpg) |
| ![view down](docs/tower_down.jpg) | ![jury](docs/tower_jury.jpg) |

Down the mega ramp, off the lip at about 4.3 m/s, across a 1.5 m gap, and down onto the
wheels on the second roof. She nearly tips over on the way out, catches herself and ends
up in a foam pit with only her head sticking out.

**Where it stands (work in progress):**

- The clip is one rehearsed run from one exact start, found by a CMA-ES search on the
  CPU. No neural net, no GPU training.
- It is not robust. The best variant from a search over several starts crossed the gap in
  31 of 40 slightly changed starts, but fell over during the roll-out every time.
- The ride is simulated with the ramps and roofs only, then replayed in the decorated
  arena. Contacts are chaotic, so another MuJoCo version or CPU may give a different ending.
- The foam is simplified: it slows the duck down and carries her. The cubes are scenery
  and do not move.

### Try it

Same requirements as act 2.

```bash
# the arena from every camera
python tower_arena.py

# simulate the recorded run and print how it went
python tower_jump.py show assets/stunt/tower_run.npz

# check frames
python tower_video.py assets/stunt/tower_run.npz --stills

# the full video: render the frames, then run it again without --part to add the sound
python tower_video.py assets/stunt/tower_run.npz --part 0 1
python tower_video.py assets/stunt/tower_run.npz
```

| File | What it does |
|---|---|
| `tower_check.py` | how fast, how far, how hard: measures ramp shapes with a simple sled |
| `tower_arena.py` | rooftops, ramps, city, foam pit, crowd |
| `tower_jump.py` | controller search for run-up, jump, landing and roll-out |
| `tower_video.py` | camera cuts, rendering, sound |
| `make_tower_textures.py` | draws the sky, windows, street and signs (needs Edge or Chrome) |

## Act 5: the loop of death 🎡

A funfair at midnight: a burning loop, a ferris wheel full of Microducks, a circus tent
and a giant box of QUACKCORN.

![Loop of death](docs/loop_ride.gif)

**[▶ Watch it with sound](docs/loop_ride.mp4)**

| | |
|---|---|
| ![funfair](docs/loop_arena.jpg) | ![upside down](docs/loop_top.jpg) |
| ![ride-along camera](docs/loop_chase.jpg) | ![jury](docs/loop_jury.jpg) |

Down a 1.15 m ramp, into a 1 m high loop at about 4.4 m/s, over the top at about 1.5 m/s,
and out into the popcorn, still upright. In every simulated control step inside the loop at
least one wheel is on the track (gap of 0.2 mm at most), and no other part of her touches it.

The loop is a teardrop, not a circle: its shape is computed from how hard she should be
pressed onto the track at the bottom and at the top. It is also twisted by 9 degrees, so
entry and exit lie side by side and she never has to steer.

**Where it stands (work in progress):**

- The clip is one rehearsed run from one exact start, found by a CMA-ES search on the
  CPU. No neural net, no GPU training.
- It is not robust. With slightly changed starts, 0 of 40 made it all the way and 2 of 40 got over
  the top. A short search over several starts got 6 of 40 over the top, but still none to the end.
- The ride is simulated with the bare track only, then replayed in the decorated arena.
  Contacts are chaotic, so another MuJoCo version or CPU may give a different ending.
- The popcorn is simplified: it slows the duck down and carries her. The pieces are
  scenery and do not move.

### Try it

Same requirements as act 2.

```bash
# the arena from every camera
python loop_arena.py

# simulate the recorded run and print how it went, then try 40 slightly changed starts
python loop_ride.py show assets/stunt/loop_run.npz
python loop_ride.py test assets/stunt/loop_run.npz --lam 40

# check frames
python loop_video.py assets/stunt/loop_run.npz --stills

# the full video: render the frames, then run it again without --part to add the sound
python loop_video.py assets/stunt/loop_run.npz --part 0 1
python loop_video.py assets/stunt/loop_run.npz
```

| File | What it does |
|---|---|
| `loop_track.py` | shape and physics of the ramp and the loop |
| `loop_arena.py` | the funfair, ferris wheel, fire, popcorn, crowd |
| `loop_ride.py` | controller search for the run-up and the loop |
| `loop_video.py` | camera cuts, rendering, sound |
| `make_loop_textures.py` | draws the sky, ground and signs (needs Edge or Chrome) |

## Act 6: the dojo of doom 🥷

A ninja course over the water on a full moon night, with cherry blossoms, taiko drums
and a red headband.

![Dojo of Doom](docs/ninja_run.gif)

**[▶ Watch it with sound](docs/ninja_run.mp4)**

| | |
|---|---|
| ![dojo](docs/ninja_arena.jpg) | ![rope bridge](docs/ninja_bridge.jpg) |
| ![hammers](docs/ninja_hammers.jpg) | ![ducking under the beams](docs/ninja_beams.jpg) |

Down the ramp, over a rope bridge, past three swinging hammers, under two spinning beams,
up a rise and into the QUACK! buzzer, about 5 seconds in all. The obstacles are real moving
bodies: the bridge is a chain of 18 planks under rope tension, the hammers swing freely and
the beams spin freely. She ducks from 30 cm down to about 15 cm to fit under the beams.

In the recorded run nothing hits her. The closest hammer misses by 4.5 cm, the closest beam
by 1.3 cm (measured once per control step, every 0.02 s).

**Where it stands (work in progress):**

- The clip is one rehearsed run from one exact start, found by a CMA-ES search on the
  CPU. No neural net, no GPU training.
- The hammers and beams are timed to this run. She does not see them and does not react to them.
- It is not robust. With slightly changed starts, 0 of 40 reached the buzzer, and only 6 of 40
  got across the bridge. A search over 12 starts got 12 of 40 across, but still none to the buzzer.
- The ride is simulated with the bare course only, then replayed in the decorated arena.
  Contacts are chaotic, so another MuJoCo version or CPU may give a different ending.

### The duel 🔨

Two ducks, two lanes. Red makes it to the buzzer. Blue does not.

![Ninja duel](docs/ninja_duel.gif)

**[▶ Watch it with sound](docs/ninja_duel.mp4)**

Blue is hit by the third hammer, on purpose: it is timed to meet her, and its head weighs
1.5 kg. The hit, the flight and the fall are simulated and send her off at up to 3.7 m/s.
The kicking legs are scripted, the water is a simple buoyancy and drag model, and the
droplets, stars and the BONK! are just effects. Both runs are simulated separately, then
shown together in one arena.

### Try it

Same requirements as act 2.

```bash
# the arena from every camera
python ninja_arena.py

# simulate the recorded run and print how it went, then try 40 slightly changed starts
python ninja_ride.py show assets/stunt/ninja_run.npz
python ninja_ride.py test assets/stunt/ninja_run.npz --lam 40

# check frames
python ninja_video.py assets/stunt/ninja_run.npz --stills

# the full video: render the frames, then run it again without --part to add the sound
python ninja_video.py assets/stunt/ninja_run.npz --part 0 1
python ninja_video.py assets/stunt/ninja_run.npz

# the duel: simulate the hit, then render the video the same way
python ninja_duel.py
python ninja_duel_video.py --part 0 1
python ninja_duel_video.py
```

| File | What it does |
|---|---|
| `ninja_track.py` | shape and physics of the course: bridge, hammers, beams, buzzer |
| `ninja_arena.py` | the dojo, water, cherry trees, lanterns, confetti, crowd |
| `ninja_ride.py` | controller search for the four sections, obstacle timing |
| `ninja_video.py` | camera cuts, rendering, sound |
| `ninja_duel.py` | the blue duck: hammer hit, flight, water |
| `ninja_duel_video.py` | two-lane video: camera cuts, effects, sound |
| `make_ninja_textures.py` | draws the sky, signs, flags and drums (needs Edge or Chrome) |

## Act 7: The Flying Quacks 🎪

A pirate circus at night: two pirate ships hang from the roof of a big top above a lagoon,
with a steam organ, a kraken and a crowd in pirate hats.

![The Flying Quacks](docs/flying_quacks.gif)

**[▶ Watch it with sound](docs/flying_quacks.mp4)**

| | |
|---|---|
| ![circus](docs/circus_arena.jpg) | ![somersault](docs/circus_fly.jpg) |
| ![view from above](docs/circus_top.jpg) | ![BONK](docs/circus_bonk.jpg) |

She sits loose in a treasure chest on a 1.6 m swing. The chest slams into a stop, she trips
over its low front edge, turns a triple somersault and drops into a net basket with a foam
floor, after about 1.06 s in the air. Then two ducks do it at the same time and pass each
other in mid-air, in lanes 50 cm apart. No magnets, no glue: only contacts and gravity.
In flight she falls at 9.81 m/s² and touches nothing.

**The outtake:** "Rehearsal, day 1". Both ducks in the same lane, no nets yet. They meet head
on at 4.6 m/s. BONK.

**Where it stands (work in progress):**

- The posture sequence is rehearsed: found by a CMA-ES search on the CPU. No neural net,
  no GPU training. She does not see the basket and does not react to it.
- She gets help. A strong winch pumps the swing and pulls it through the last pass, and a brake
  holds the catching basket and lets it go at the right moment.
- With small disturbances (winch 1 %, brake timing 3 ms, basket angle 0.5 degrees) both ducks
  ended up in their baskets in 37 of 40 tries.
- The landing is hard: the 6 cm foam is squeezed almost flat. She stays lying in the basket
  and does not stand up.
- The run is simulated with the bare swings only, then replayed in the decorated arena.
  Another MuJoCo version or CPU may give a different ending.
- In the outtake the kicking legs are scripted, the water is a simple buoyancy and drag model,
  and the droplets, stars and the BONK! are just effects.

### Try it

Same requirements as act 2.

```bash
# the arena from every camera
python circus_arena.py

# simulate all three numbers (the video needs them)
python circus_video.py --sim solo
python circus_video.py --sim duo
python circus_video.py --sim outtake

# check the physics, then try 10 slightly disturbed runs
python circus_check.py flight
python circus_check.py noise 100 110

# the full video: render the frames, then run it again without --part to add the sound
python circus_video.py --part 0 1
python circus_video.py
```

| File | What it does |
|---|---|
| `basket_check.py` | swings, baskets and the duck: the bare physics model |
| `circus_run.py` | pumping the swing, search for the somersault and the catch |
| `circus_show.py` | solo, crossing and outtake with two ducks in one simulation |
| `circus_check.py` | free fall, contacts in flight, rotation, disturbed runs |
| `circus_arena.py` | the tent, ships, lagoon, kraken, crowd, effects |
| `circus_video.py` | camera cuts, rendering, sound |
| `make_circus_textures.py` | draws the canvas, sails, moon and signs (needs Edge or Chrome) |

## Act 8: the BMX park 🚲

Sunset in the mountains, dirt ramps, hot-air balloons, and a BMX that is 30 cm long.

![BMX backflip](docs/bmx_backflip.gif)

**[▶ Watch it with sound](docs/bmx_backflip.mp4)**

| | |
|---|---|
| ![BMX park](docs/bmx_arena.jpg) | ![upside down](docs/bmx_flip.jpg) |
| ![BONK](docs/bmx_bonk.jpg) | ![Take 10^27](docs/bmx_take.jpg) |

The bike is modelled in Blender, by a script: frame, spokes, chain, knobbly tyres. This is the
Microduck with its normal feet, no skates.

![The BMX in Blender](docs/bmx_blender.jpg)

She rolls down a 2.2 m ramp, hits the dirt kicker at about 5 m/s, turns one full backflip in
0.73 s of air time, lands 1.6 m further on and rides away on both tyres.

- **Steering:** only by turning her head. The bike has a second fork that holds the sides of her
  beak, and a learned controller steers into the fall to keep the balance. Without steering the bike
  falls over in about a second.
- **The flip:** it comes mostly from the suspension fork. It is squeezed on the curved part of the
  kicker and pushes the front wheel up at the lip.

**Where it stands (work in progress):**

- Posture and steering gains were found by a CMA-ES search on the CPU. No neural net, no GPU
  training. The landing hill is shaped to fit the flight.
- She gets help from the bike: pedal straps, a belt that holds her hips to the frame (the yellow ring),
  the beak fork and the suspension fork.
- With small random disturbances at the start and in the steering signal she lands and rides on in
  23 of 60 tries. Without disturbances she also lands with a two and four times smaller time step.
- The clip shows the cleanest of these disturbed runs. The crash in take 1 is a real simulated run too.
  The number on the second sign is slightly exaggerated.
- The ride is simulated with the bare track only, then replayed in the decorated arena.
  Another MuJoCo version or CPU may give a different ending. The dust, stars, confetti and
  the BONK! are just effects.

### Try it

Same requirements as act 2, plus Blender if you want to rebuild the bike.

```bash
# check the physics: time step, free fall, contacts, 80 disturbed runs
python bmx_check.py

# the arena from every camera
python bmx_arena.py

# simulate both takes (the video needs them)
python bmx_video.py --sim crash 3
python bmx_video.py --sim flip 5011

# the full video: render the frames, then run it again without --part to add the sound
python bmx_video.py --part 0 1
python bmx_video.py

# rebuild the bike and render it
python bmx_ride.py export
blender -b --factory-startup -P bmx_blender.py -- --render --duck
```

| File | What it does |
|---|---|
| `bmx_fit.py` | dimensions of the bike and the riding posture |
| `bmx_blender.py` | models the bike in Blender and exports the meshes |
| `bmx_ride.py` | physics model of the bike with the duck on it |
| `bmx_tune.py`, `bmx_push.py` | steering gains per speed, push tests |
| `bmx_jump.py`, `bmx_land.py` | ramp, landing hill, search for the backflip and the landing |
| `bmx_check.py` | time step, free fall, contacts, disturbed runs |
| `bmx_arena.py` | the park, balloons, crowd, dust, confetti |
| `bmx_video.py` | camera cuts, rendering, sound |
| `make_bmx_textures.py` | draws the sky, dirt, balloons and signs (needs Edge or Chrome) |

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
- DUCKSHER is a self-drawn parody of a skate magazine logo, with no connection to that magazine.
- [mjlab](https://github.com/mujocolab/mjlab), MuJoCo, MuJoCo Warp, rsl_rl.
- The trampoline was inspired by HannesVonEssen's microduck-swing on Hugging Face.

This repository: Apache-2.0.
