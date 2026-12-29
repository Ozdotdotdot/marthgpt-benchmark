"""Actor schema v1. Pack only explicit inputs, never the gym's flat observation."""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from ssbu_gym import kinds
from ssbu_gym.memory.schema import FIELD_INDEX


from .actions import GRID

# Each fighter: 24 scalar slots then three exact small embedding indices.
FIGHTER = 27
CONTEXT = 2 * FIGHTER
HISTORY = CONTEXT + 32
WIDTH = HISTORY + 32
PAD = 13  # a pad's inputs: nine buttons, four stick axes
MAX_DELAY = 15  # frames, as in match_env.rs

# Further inputs, in groups that are on or off for a whole run. While a group is off its slots stay zero, as they were for
# every policy before the groups existed. `match_env.rs` writes the same layout. Each entry: slot, group, name, and how a
# player knows it; nothing else about the match may go in here.
INPUT_GROUPS = {"body": 1, "tank": 2, "objects": 4, "score": 8, "second": 16}
ALL_INPUTS = 15  # every group but "second", which is for two R.O.B.s and has to be named: it makes an observation wider
INPUT_SLOT = CONTEXT + 6
CLOCK_UNIT = 18_000  # frames; for every clock length, as the critic's
LASERS = 2
_THING = (
    ("dx", "seen"),
    ("dy", "seen"),
    ("speed_x", "seen from one frame to the next"),
    ("speed_y", "seen from one frame to the next"),
)
_FIRST = (
    ("body", "own shield", "the bubble's size, and counting"),
    ("body", "other shield", "the bubble's size, and counting"),
    (
        "body",
        "own hitstun left",
        "the hit and its launch are seen; its length follows from them",
    ),
    (
        "body",
        "other hitstun left",
        "the hit and its launch are seen; its length follows from them",
    ),
    ("score", "own stocks", "on the screen"),
    ("score", "other stocks", "on the screen"),
    ("tank", "R.O.B.'s fuel", "the gauge on his base"),
    ("tank", "R.O.B.'s laser charge", "the light on his head"),
    ("score", "time left", "on the screen"),
    *(
        ("objects", f"laser {i + 1} {name}", how)
        for i in range(LASERS)
        for name, how in (("there", "seen"), *_THING)
    ),
    *(
        ("objects", f"Gyro {name}", how)
        for name, how in (
            ("there", "seen"),
            *_THING,
            ("held", "seen"),
            ("mine or his", "seen: who holds it or held it last"),
        )
    ),
)
_MORE = (
    ("body", "own hitlag left", "the freeze is seen; its length follows from the hit"),
    (
        "body",
        "other hitlag left",
        "the freeze is seen; its length follows from the hit",
    ),
    ("body", "own hit status", "he flashes or dodges: 1/2 invincible, 1 intangible"),
    ("body", "other hit status", "he flashes or dodges: 1/2 invincible, 1 intangible"),
    ("body", "own ledge grabs since the floor", "counting"),
    ("body", "other ledge grabs since the floor", "counting"),
    ("body", "own air dodge used", "it was seen; it comes back on the floor"),
    ("body", "other air dodge used", "it was seen; it comes back on the floor"),
    (
        "tank",
        "R.O.B.'s Gyro charge",
        "the charging is seen, and a part charge that he keeps is counted",
    ),
    ("objects", "Gyro's spin left", "seen: it slows down and tips over"),
    (
        "objects",
        "Gyro's time left on the floor",
        "counting; it is the same for every Gyro",
    ),
    ("body", "own dodges' wear", "counting: the most used of the four"),
    ("body", "other dodges' wear", "counting: the most used of the four"),
    (
        "body",
        "own next ledge grab intangible",
        "counting: only the first since the floor or a hit",
    ),
    (
        "body",
        "other next ledge grab intangible",
        "counting: only the first since the floor or a hit",
    ),
)
MORE_SLOT = HISTORY + 15  # after the last action
# The last two of the WIDTH slots, which the engine leaves zero: how many frames late the player's own pads reach the game in this match, over
# MAX_DELAY, and a 1 that says so, as a zero alone could also mean "not told". Only for policies trained with it (`Policy.informed`,
# fast.py --delay-mix); whoever plays one writes them with `tell_delay`.
TOLD_SLOT = MORE_SLOT + 15
INPUTS = (
    *((INPUT_SLOT + i, *row) for i, row in enumerate(_FIRST)),
    *((MORE_SLOT + i, *row) for i, row in enumerate(_MORE)),
)
# Between two R.O.B.s, "tank" and "objects" show a R.O.B. his own fuel, charges, lasers and the Gyro he made; "second" shows
# him the other's. These stand behind the WIDTH inputs, before the earlier pads, and only while the group is on; in every
# other match they are zero.
SECOND_SLOT = WIDTH
SECOND_INPUTS = tuple(
    (SECOND_SLOT + i, "second", *row)
    for i, row in enumerate(
        (
            ("his fuel", "the gauge on his base"),
            ("his laser charge", "the light on his head"),
            (
                "his Gyro charge",
                "the charging is seen, and a part charge that he keeps is counted",
            ),
            *(
                (f"his laser {i + 1} {name}", how)
                for i in range(LASERS)
                for name, how in (("there", "seen"), *_THING)
            ),
            *(
                (f"his Gyro {name}", how)
                for name, how in (
                    ("there", "seen"),
                    *_THING,
                    ("held", "seen"),
                    ("mine or his", "seen: who holds it or held it last"),
                    ("spin left", "seen: it slows down and tips over"),
                    (
                        "time left on the floor",
                        "counting; it is the same for every Gyro",
                    ),
                )
            ),
        )
    )
)
SECOND = len(SECOND_INPUTS)
ROBOT_BEAM, ROBOT_GYRO = (
    (1, 0xB9),
    (4, 0x7A),
)  # (pool, kind): WEAPON_KIND_ROBOT_BEAM, ITEM_KIND_ROBOTGYRO


def input_mask(groups: str | None) -> int:
    """`none`, or names of INPUT_GROUPS and `all` (every group but "second") joined by commas, as the sum the engine takes."""
    if groups in (None, "", "none"):
        return 0
    known, mask = {**INPUT_GROUPS, "all": ALL_INPUTS}, 0
    if unknown := set(groups.split(",")) - set(known):
        raise ValueError(
            f"unknown inputs {sorted(unknown)}; the groups are {', '.join(INPUT_GROUPS)}"
        )
    for name in groups.split(","):
        mask |= known[name]
    return mask


def input_slots(mask: int) -> list[int]:
    """The slots of a sum of groups."""
    return [
        slot
        for slot, group, *_ in (*INPUTS, *SECOND_INPUTS)
        if INPUT_GROUPS[group] & mask
    ]


def obs_width(mask: int) -> int:
    """How wide an observation is with these groups on, without earlier pads."""
    return WIDTH + (SECOND if mask & INPUT_GROUPS["second"] else 0)


def tell_delay(obs, delay) -> None:
    """Writes into observations (..., WIDTH and more), in place, how many frames late their players' pads are: a number, or one for each row."""
    obs[..., TOLD_SLOT] = np.asarray(delay, np.float32) / MAX_DELAY
    obs[..., TOLD_SLOT + 1] = 1


@lru_cache(maxsize=4096)
def motion_id(name):
    if not name:
        return None
    if name.lower().startswith("0x"):
        try:
            return int(name, 16)
        except ValueError:
            return None
    return kinds.hash40(name)


@dataclass
class Vocabulary:
    kind: dict
    status: dict
    motion: dict

    def to_json(self) -> dict:
        return {
            "kind": [[int(k), int(v)] for k, v in self.kind.items()],
            "status": [[int(k[0]), int(k[1]), int(v)] for k, v in self.status.items()],
            "motion": [[int(k[0]), int(k[1]), int(v)] for k, v in self.motion.items()],
        }

    @classmethod
    def from_json(cls, doc: dict) -> "Vocabulary":
        return cls(
            {int(k): int(v) for k, v in doc["kind"]},
            {(int(a), int(b)): int(v) for a, b, v in doc["status"]},
            {(int(a), int(b)): int(v) for a, b, v in doc["motion"]},
        )


def valid(f, field):
    return (
        field in f
        and f.get("raw_flags", 0) & (1 << FIELD_INDEX[field])
        and math.isfinite(f[field])
    )


# The gym can silently replace unavailable extra Work and stop counters.
# Omit shield, ledge and reaction extras pending field-level validity.
SCALARS = (
    ("x", 100),
    ("y", 100),
    ("facing", 1),
    ("damage", 100),
    ("action_frame", 60),
    ("on_ground", 1),
    ("jumps_left", 1),
)


def gyro_facts(gyro, robot, before=None):
    """The thrown Gyro as both ports see it, None while there is none. `gyro`: its holder's port or None, spin and time
    left; `before`: this function's answer for the frame before. It counts `by` its holder, else the last one, and R.O.B.
    (port `robot`) before anyone has held it."""
    if gyro is None:
        return None
    holder, spin, life = gyro
    by = holder if holder is not None else robot if before is None else before["by"]
    return dict(holder=holder, by=by, spin=spin, life=life)


def _tank(fighter):
    has = fighter["resources"]
    return (
        has["booster_fuel"] / 160,
        has["laser_energy"] / 1000,
        has["gyro_charge"] / 90,
    )


def _lasers_and_gyro(state, things, facts):
    """The nearest lasers of `things`, five values each, and the Gyro among them, nine."""

    def seen(p):
        return p["dx"] / 100, p["dy"] / 100, p["vx"] / 10, p["vy"] / 10

    lasers, row = np.zeros((LASERS, 5)), np.zeros(9)
    beams = [p for p in things if (p["pool"], p["kind"]) == ROBOT_BEAM]
    for i, p in enumerate(beams[:LASERS]):  # the reader lists the nearest first
        lasers[i] = 1, *seen(p)
    gyro = next((p for p in things if (p["pool"], p["kind"]) == ROBOT_GYRO), None)
    if gyro is not None:
        row[:] = (
            1,
            *seen(gyro),
            facts["holder"] is not None,
            1 if facts["by"] == state["side"] else -1,
            facts["spin"] / 100,
            facts["life"] / 1400,
        )
    return lasers.ravel(), row


def _encode_inputs(out, more, second, state, mask):
    """The groups in `mask`. Between two R.O.B.s a thing's `owner` is who made it, and `gyros` has the facts of each port's
    Gyro. A value the reader did not deliver is an error here, never a guess."""
    sides = (state["self"], state["opponent"])
    if mask & INPUT_GROUPS["body"]:
        out[:2] = [f["shield_hp"] / 50 for f in sides]
        out[2:4] = [f["hitstun_frames"] / 60 for f in sides]
        for i, field, unit in (
            (0, "hitlag", 20),
            (2, "hit_status", 2),
            (4, "ledge_grabs", 5),
            (6, "air_dodge_used", 1),
            (11, "dodge_wear", 5),
            (13, "ledge_intangible", 1),
        ):
            more[i : i + 2] = [f[field] / unit for f in sides]
    if mask & INPUT_GROUPS["score"]:
        out[4:6] = [f["stocks_left"] / 3 for f in sides]
        out[8] = state["time_left"] / CLOCK_UNIT
    robots = [f for f in sides if f["kind"] == kinds.fighter_kind("robot")]
    two, side = len(robots) == 2, state.get("side")

    def things(owner, port):
        if not two:
            return _lasers_and_gyro(state, state["projectiles"], state.get("gyro"))
        return _lasers_and_gyro(
            state,
            [p for p in state["projectiles"] if p["owner"] == owner],
            state["gyros"][port],
        )

    if mask & INPUT_GROUPS["tank"]:
        if robots:  # with two Marths: zeros, as the engine writes them
            out[6], out[7], more[8] = _tank(robots[0])
    if mask & INPUT_GROUPS["objects"]:
        lasers, gyro = things("self", side)
        out[9 : 9 + 5 * LASERS], out[9 + 5 * LASERS : 16 + 5 * LASERS], more[9:11] = (
            lasers,
            gyro[:7],
            gyro[7:],
        )
    if mask & INPUT_GROUPS["second"] and two:
        second[:3] = _tank(robots[1])
        second[3 : 3 + 5 * LASERS], second[3 + 5 * LASERS :] = things(
            "opponent", 1 - side
        )


def pad_inputs(pad):
    return [*pad[:9], *(GRID[i] for i in pad[9:])]


def encode(state, vocab, previous=None, issued=None, age=1, inputs=0, earlier=()):
    """One ego state plus last pre-action state and own issued controller; `inputs`: the sum of INPUT_GROUPS that are on.

    `earlier` are the pads before `issued`, the latest first, for a policy whose pads arrive late (`Policy.delayed`)."""
    width = obs_width(inputs)
    out = np.zeros(width + PAD * len(earlier), np.float32)
    same_tick_stream = previous is not None and state["frame"] == previous["frame"] + 1
    for offset, role in ((0, "self"), (FIGHTER, "opponent")):
        f = state[role]
        row = out[offset : offset + FIGHTER]
        if not valid(f, "entry_id") or f["entry_id"] < 0 or not valid(f, "kind"):
            continue
        kind = f["kind"]
        row[24] = vocab.kind.get(kind, 0)
        if valid(f, "action_state"):
            row[25] = vocab.status.get((kind, f["action_state"]), 0)
        row[26] = vocab.motion.get((kind, motion_id(f.get("motion"))), 0)
        for j, (field, scale) in enumerate(SCALARS):
            if valid(f, field):
                row[j], row[j + 10] = f[field] / scale, 1
        if same_tick_stream:
            old = previous[role]
            if (
                old.get("entry_id") == f["entry_id"]
                and old.get("kind") == kind
                and old.get("stocks_left") == f.get("stocks_left")
                and not old.get("is_on_rebirth")
                and not f.get("is_on_rebirth")
                and all(valid(a, k) for a in (old, f) for k in ("x", "y"))
            ):
                row[7:10] = ((f["x"] - old["x"]) / 10, (f["y"] - old["y"]) / 10, 1)
        row[17:20] = row[24:27] != 0
    me, other = out[:FIGHTER], out[FIGHTER:CONTEXT]
    if me[10] and me[11] and other[10] and other[11]:
        out[CONTEXT : CONTEXT + 2] = other[:2] - me[:2]
        out[CONTEXT + 2] = 1
    if me[9] and other[9]:
        out[CONTEXT + 3 : CONTEXT + 5] = other[7:9] - me[7:9]
        out[CONTEXT + 5] = 1
    if inputs:
        _encode_inputs(
            out[INPUT_SLOT:HISTORY],
            out[MORE_SLOT:WIDTH],
            out[WIDTH:width],
            state,
            inputs,
        )
    if issued is not None:
        out[HISTORY : HISTORY + PAD] = pad_inputs(issued)
        out[HISTORY + 13 : HISTORY + 15] = (age / 60, 1)
    for k, pad in enumerate(earlier):
        out[width + PAD * k : width + PAD * (k + 1)] = pad_inputs(pad)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite feature")
    return out
