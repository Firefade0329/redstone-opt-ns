# Redstone rules used by the engine

Target: Minecraft Java 1.20–1.21.x with the default wire algorithm (the optional "Redstone Experiments" data
pack of 1.21.2+ is not modelled). No pistons, observers, containers or entities. One time step is one game
tick (gt); 1 redstone tick = 2 gt.

Tunable facts live in `configs/physics_java_1_21.yaml`. Two implementations share only the config, the
placement check and the port rules:

| Module | Role |
|---|---|
| `src/physics/rules.py` + `simulator.py` | Resolves the layout once into a signal graph, then runs it event by event. Used by everything else. |
| `src/physics/vanilla.py` | Block-by-block port of the game code with the game's own update order. Slow second opinion. |

## 1. Blocks

Axes: +x east, +y up, +z south. `direction` is the **output** side of a repeater or comparator (the game's
`facing` is the opposite) and points away from the host for a torch.

| Block | Conductor | Notes |
|---|---|---|
| `SOLID`, `TARGET` | yes | can be powered; cuts diagonal dust; dust also connects to `TARGET` |
| `GLASS`, `SLAB_TOP` | no | carries parts, never holds power |
| `RS_BLOCK` | no | constant source of 15; does not power neighbouring blocks |

Placement: dust, repeaters and comparators stand on any of the five blocks above. Torches need `SOLID` or
`TARGET` as host. (The game accepts more hosts; those torches are constant, so the engine leaves them out.)

## 2. Dust

**Connections.** Dust connects towards a horizontal neighbour cell `u` if
- `u` holds dust, a torch, a redstone block, a target or a comparator (any side), or a repeater whose axis runs along that direction;
- dust lies on top of `u` and the cell above this dust is not a conductor (climbing);
- dust lies below `u` and `u` is not a conductor (descending).

**Pointing.** Dust points in every connected direction. With connections on one axis only it is a straight
line and points both ways along it. With none it is a cross (all four ways), or, if `dust_dot` is set, a dot
that points nowhere.

**Level.** `level = max(direct sources, best feeding dust − 1, 0)`, solved instantly. Direct sources on any of
the six sides: lit torch, redstone block, repeater/comparator pointing at the dust, and *strongly* powered
conductors. A feeding dust is
- any dust on the same level next to it;
- the dust one up, if its support is a conductor and nothing conductive is above the lower dust;
- the dust one down, if the cell above that dust is not a conductor.

So a signal climbs over glass, top slabs and redstone blocks but never comes down from them.

## 3. Power in conductors

- **Strong**: a lit torch directly below, or a repeater/comparator pointing in (with its own level).
- **Weak**: dust on top or dust pointing in.

Dust reads strong power only. Torches, repeaters and comparators read the maximum of both.

## 4. Timed parts

| Part | Delay | Output when its tick fires |
|---|---|---|
| Torch | 2 gt | 0 if the host is powered, else 15 |
| Repeater, setting 1–4 | 2/4/6/8 gt | see below; 15 if the cell behind has any level |
| Comparator, compare | 2 gt | `rear` if `rear ≥ side`, else 0 |
| Comparator, subtract | 2 gt | `max(0, rear − side)` |

The rear of a repeater or comparator reads dust, torches, redstone blocks, diodes pointing at it, or the power
of a conductor. Comparator sides read dust, redstone blocks and diodes pointing at them, never powered blocks or
torches; the stronger side counts. A repeater is **locked** while a powered repeater or comparator points at one
of its sides.

**These parts are not delay lines.** Each has an output and at most one scheduled tick.

1. When something it reads changes, the output differs from the wanted one and no tick is pending, the part books
   a tick `delay` later. A locked repeater books nothing.
2. When the tick fires, the part looks at its input **again**:
   - torch, comparator: take the output that fits the input now;
   - repeater, locked: nothing happens, the tick is lost;
   - repeater, on: turn off if the input is off;
   - repeater, off: turn on **unconditionally**; if the input is already off, book the turn-off one delay later.

Consequences: a repeater stretches on-pulses shorter than its delay to exactly the delay and swallows shorter
off-pulses; torches and comparators ignore 1 gt pulses; locking does not cancel a booked tick.

**Order inside one gt.** Due ticks run one after another, each seeing the results of the previous ones, by
priority and then by booking order:

| Priority | Who |
|---|---|
| −3 | repeater whose front cell holds a repeater/comparator that does not point back at it |
| −2 | other repeater turning off |
| −1 | other repeater turning on; comparator facing a diode as above |
| 0 | other comparators; torches |

Hence a 2 gt pulse from a repeater never reaches a torch or comparator behind it: the repeater is off again before
they run.

**Burn-out.** Only turn-offs count. The 8th turn-off within 60 gt (a difference of exactly 60 still counts) burns
the torch out; it then retries 160 gt later. A torch whose own turn-off unpowers its host at once books a normal
2 gt tick instead, which comes too early, and stays off until some later block update. The signal graph only knows
updates of what a part reads, so recovery through unrelated updates is modelled in `vanilla.py` alone. Any burnt
torch is treated as a failure of the circuit.

## 5. Race-free runs

Ties at equal priority are resolved by booking order, and booking order depends on block updates whose sequence
varies with the world position of the build. A result that hangs on a tie may differ after moving or rotating the
circuit.

A run is **race-free** if it is the same for every order of tied ticks, neighbour notifications and simultaneous
input changes. `StaticRedstoneSimulator(order="random")` shuffles all three (and books the superfluous ticks that
half-finished updates can cause); many seeds must give one trajectory. `VanillaWorld(origin=...)` tests real update
orders at different positions. Circuits that are not race-free are rejected, not simulated "correctly".

A useful sufficient condition: whenever a part fires, what it reads is the same at the end of the previous gt and at
the end of the current one. Then a single evaluation per step describes the game exactly.

## 6. Ports

An input at level `x` acts through the block at its coordinate:

| Block at the port | Effect (`auto`) |
|---|---|
| dust | the dust is driven to at least `x` (like a strongly powered neighbour) |
| solid, target | weak power `x`; `drive_mode="strong"` gives strong power |
| repeater, comparator | `x` is added to the rear input |

An output port reads the level of a part or dust, or the stored power (weak or strong) of a conductor. In the event
simulator inputs change at the start of a gt, before the ticks due then; the shuffled order tries both.

## 7. Differences from the original specification

Evidence: **measured** = seen on the official servers of 1.20.1, 1.20.4, 1.21.1, 1.21.4 and 1.21.11, with the same
result on all five; **code** = Mojang source lines visible as context in public Paper 1.21.4 / NeoForge 1.20–1.21
patches; **third party** = independent reimplementations (MCHPRS, Pumpkin) or the Minecraft Wiki. The measurements
were made in a separate check, outside this repository; see section 8.

| # | Specification | Engine | Evidence | Consequence |
|---|---|---|---|---|
| 1 | Torch, repeater, comparator are shift registers, `out(t+D) = f(in(t))` | one pending tick, input re-read when it fires | measured; code | short pulses behave differently; pulse and flip-flop designs found with shift registers may fail in the game |
| 2 | A lock clears the delay queue | booked tick stays; lost only if still locked when it fires | measured | an early unlock keeps the original time; a vanished input can still produce a pulse |
| 3 | All parts step simultaneously | sequential by priority, later parts see earlier results | measured; code (part) | an RS-NOR released on both sides settles instead of flashing; 2 gt repeater pulses vanish at torches and comparators |
| 4 | Not mentioned: ties | order-dependent circuits are rejected | third party (Mojang bug MC-11193) | solutions work at any position |
| 5 | Burn-out when on and off edges in 60 gt exceed 7 | 8th turn-off within 60 gt | measured: turn-offs only, the 8th one, 60 gt apart still counts and 61 does not | about twice as many toggles allowed |
| 6 | Burnt torch stays off for good | retry after 160 gt | measured; code | irrelevant for accepted circuits |
| 7 | Redstone block cuts diagonal dust | it does not (not a conductor) | measured; code (conductor test) | levels are unchanged, but the shape of the dust and so the blocks it powers can differ |
| 8 | No repeater or comparator on glass | allowed | measured; wiki (since 1.14) | more layouts are legal |
| 9 | Dust blockstate not discussed | all four sides must be written when exporting | third party | dust saved with default sides is a dot and stops powering its neighbours |

Everything else in the specification's rule tables (strong/weak power, decay, the 16 pointing masks, one-way glass and
slabs, comparator formulas and side inputs, `facing` on export) agrees with the rules above. Its remark that pulses of
4–20 gt cover observers to stone buttons does not hold: an observer gives 2 gt, a wooden button 30 gt.

## 8. Evidence

| Check | Size | Result |
|---|---|---|
| Hand-derived micro-circuits, `tests/test_physics_vanilla_parity.py` | 49 tests, 132 layout/input variants on both implementations, fixed and shuffled order, two world positions | all pass |
| Case file written separately from the same sources, `tests/data/redstone_cases.json` | 91 cases, same four set-ups | all pass |
| Event simulator against `vanilla.py`, `tests/test_simulator_fuzz.py` | 7,200 random seeds per run, 3 world positions, every gt | no mismatch on order-independent runs |
| Event simulator against MCHPRS commit 3c93c33, `scripts/oracle/` | 3,000 random lever-driven circuits with activity, about 63 steps of 2 gt each | no mismatch |
| **Official servers**, five versions | the 91 cases of the case file in 8 orientations each | all as predicted |
| **Official servers** against the model in `tests/measured_model.py` | 3,000 random lever-driven circuits, every gt | no mismatch |
| Event simulator against `tests/measured_model.py`, `tests/test_measured_model.py` | 5,000 random circuits per run, every gt; also every published design | no mismatch |

The official-server evidence reaches the engine in two ways: directly through the 91 cases, which are
part of the test suite, and through the measured model, a third implementation by another author. What this does **not**
show is that every possible layout behaves as computed.

Not measured: importing a `.litematic` with a mod, levers pulled by hand (the tests set them by command), and the
"Redstone Experiments" data pack.
