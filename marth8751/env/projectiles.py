"""What flies or lies on the stage, for any fighter: the same slots from a Switch packet and from the engine.

The typed inputs of `features.py` know R.O.B.'s laser and his Gyro. These know no kind of thing at all: where it is, how it moves and whose it
is, as far as the console tells. Both sources give pool, id, kind, owner and place of a thing, and neither a speed, so speed is what
the same thing did since the frame before: never across a lost packet, never from later frames, and never from what only the engine knows.
Whatever is not known has a bit that says so.

Layout, THINGS columns, always the last of an observation (`Policy.tracked`):

    told        1: this block was written. All zero means "nobody looked", not "nothing there"
    count       how many things there are, over MAX_THINGS
    more        1: there is something these slots do not show: no slot was left, the packet had no room, or a thing could not be read
    SLOTS x     there, dx/100, dy/100, vx/10, vy/10, speed known, owner known, mine, his      the nearest first

A slot is not a thing's own: when two change places in distance they change slots. The speed is therefore worked out by id, before the
slots are given out. A shot that is reflected keeps the entry of who made it: so it is in the recordings of the recompiled game, for R.O.B.'s
laser, for Cloud's Blade Beam, for Samus's and Young Link's weapons and for Bowser's flames. UNVERIFIED: the same from a Switch.

The Charge Shot that Samus charges is a thing on her arm, as it is in the game; one that she has stored is none, and shows nowhere.
Young Link's arrow and boomerang are things from the moment they leave him (`IN_HAND`). His bomb is an item like the Gyro and so nobody's, also while
somebody holds it: it is then where the hand is. Each flame of Bowser's Fire Breath is a thing of its own (WEAPON_KIND_KOOPA_BREATH, 0x6D) for the 12 frames
that it lives, two at a time as a rule; he wears and holds nothing that the console would list.
Captain Falcon has no thing here at all: the bird of his Falcon Punch is only to be seen, hits nobody and is no object of the engine's (`PROPS`).
"""

import math
from typing import NamedTuple

import numpy as np

SLOTS = 6
HEADER = ("told", "count", "more")
SLOT = ("there", "dx", "dy", "vx", "vy", "speed known", "owner known", "mine", "his")
THINGS = (
    len(HEADER) + SLOTS * len(SLOT)
)  # 57. Its remainder by 13 lets a policy's width alone tell that it has them (model.behind)
MAX_THINGS = 8  # plugin/marthgpt-bridge/src/state.rs MAX_THINGS: a packet has room for so many, in the order of the game's pools
NEW_THING = 40.0  # farther than this in one frame is another thing that got the same id (ObjectTracker.max_jump, match_env.rs NEW_OBJECT)
WEAPON, ITEM = 1, 4  # pools
# Weapons that the console lists and the engine does not: R.O.B.'s Gyro and its holder while he charges, which his status shows. They are
# left out of both, or a policy would meet things on the console that training never had. The next fighter's props belong here too.
# Samus's are her cannon (in the recordings, now and then) and her grapple beam, which her status shows.
# Young Link's are his bow, the Hookshot and its hand, and the fairy and the milk of his taunts.
# Captain Falcon's is the bird of the Falcon Punch, which has no hitbox; his status shows the punch.
PROPS = frozenset(
    {
        (WEAPON, 0xB7),
        (WEAPON, 0xB8),
        (WEAPON, 0x2A),
        (
            WEAPON,
            0x2D,
        ),  # WEAPON_KIND_ROBOT_GYRO, _GYRO_HOLDER, WEAPON_KIND_SAMUS_GUN, _GBEAM
        *(
            (WEAPON, kind) for kind in (0x1A7, 0x1A9, 0x1AA, 0x1AB, 0x1AC)
        ),  # WEAPON_KIND_YOUNGLINK_BOW, _HOOKSHOT, _HOOKSHOT_HAND, _NAVY, _MILK
        (WEAPON, 0x58),
    }
)  # WEAPON_KIND_CAPTAIN_FALCONPUNCH
# (pool, kind, status) of what the console lists already while it is in his hand, by the kind and the id that it flies with: Young Link's arrow on the
# drawn bow (WEAPON_KIND_YOUNGLINK_BOWARROW) and his boomerang before the throw (_BOOMERANG). The engine has them once they fly.
IN_HAND = frozenset({(WEAPON, 0x1A8, 0), (WEAPON, 0x1A6, 1)})
# What fighters outside our engine wear or hold, for `Tracker(props=PROPS | WORN[...])`; not in PROPS, so nobody's view changes by itself.
# Mario: the cape, FLUDD's pump, the warp pipe and Cappy. Only Cappy is confirmed on 13.0.5 (74 frames of two up-Bs in a recorded match, never
# more than 5 units from Mario). UNVERIFIED: that the others are listed as things at all; they are here by their names in the game's own table.
WORN = {
    "mario": frozenset({(WEAPON, 0x16), (WEAPON, 0x17), (WEAPON, 0x1A), (WEAPON, 0x1B)})
}


class Thing(NamedTuple):
    pool: int
    id: int
    kind: int
    owner: int | None  # 0 or 1, the place in `Frame.at`; None: the source does not say
    x: float
    y: float
    readable: bool = True

    @property
    def key(self):
        return self.pool, self.id, self.kind


class Frame(NamedTuple):
    """One frame of either source."""

    frame: int
    fight: int
    at: tuple  # both fighters' (x, y)
    things: tuple
    more: bool = False  # the source itself left something out


def _owner(pool, owner, entries):
    """An item has no owner in the game's memory. A weapon's is an entry, not a place: in a watched match entries are arena seats."""
    return (
        entries.index(owner)
        if pool == WEAPON and owner >= 0 and owner in entries
        else None
    )


def from_objects(frame: int, fight: int, at, objects) -> Frame:
    """The recompiled game: `objects` from `ssbu_gym.objects.ObjectReader.read()`, `at` both ports' (x, y). As much as a Switch packet would hold:
    weapons, then items, at most MAX_THINGS. Not the dicts of `state["projectiles"]`, which have no id, and nothing here uses their speeds.

    That reader leaves out a thing whose place it cannot read and does not say so, so `more` cannot tell of it, which a packet does."""
    rows = sorted(
        (o for o in objects if o.pool in (WEAPON, ITEM)), key=lambda o: o.pool
    )  # stable: the order of the pool stays
    things = tuple(
        Thing(o.pool, o.id, o.kind, _owner(o.pool, o.owner, (0, 1)), o.x, o.y)
        for o in rows[:MAX_THINGS]
        if (o.pool, o.kind, o.status_kind) not in IN_HAND
    )
    return Frame(
        int(frame),
        fight,
        tuple((float(x), float(y)) for x, y in at),
        things,
        len(rows) > MAX_THINGS,
    )


class Tracker:
    """Give it every frame there is, in order, also those on which the policy does not look (--act-every)."""

    def __init__(self, props=PROPS):
        self.props = props
        self.reset()

    def reset(self):
        self.frame = self.fight = self.last = None
        self.now, self.before = {}, {}

    def update(self, f: Frame):
        """Takes a frame in. The same frame twice changes nothing; after a gap, an older frame or another fight every speed is unknown."""
        if f.fight != self.fight:
            self.reset()
        if f.frame != self.frame:
            self.before = (
                self.now if self.frame is not None and f.frame == self.frame + 1 else {}
            )
        self.now, seen, self.hidden = {}, [], bool(f.more)
        for t in f.things:
            if (t.pool, t.kind) in self.props:
                continue
            if not (t.readable and math.isfinite(t.x) and math.isfinite(t.y)):
                self.hidden = True
                continue
            seen.append(t)
            self.now[t.key] = (
                None if t.key in self.now else (t.x, t.y)
            )  # an id that is there twice names neither of them
        self.last, self.frame, self.fight, self.seen = f, f.frame, f.fight, seen
        return self

    def speed(self, t: Thing):
        """Its way since the frame before, None when that is not known."""
        old, now = self.before.get(t.key), self.now[t.key]
        if (
            old is None
            or now is None
            or math.hypot(t.x - old[0], t.y - old[1]) > NEW_THING
        ):
            return None
        return t.x - old[0], t.y - old[1]

    def view(self, me: int) -> np.ndarray:
        """The block for the fighter in place `me` (0 or 1), THINGS floats. Same units as the typed slots."""
        out = np.zeros(THINGS, np.float32)
        x, y = self.last.at[me]
        near = sorted(
            self.seen,
            key=lambda t: ((t.x - x) ** 2 + (t.y - y) ** 2, t.pool, t.id, t.kind),
        )  # no order of the source's in a tie
        out[: len(HEADER)] = (
            1,
            min(len(near), MAX_THINGS) / MAX_THINGS,
            self.hidden or len(near) > SLOTS,
        )
        for row, t in zip(out[len(HEADER) :].reshape(SLOTS, len(SLOT)), near):
            way = self.speed(t)
            row[:] = (
                1,
                (t.x - x) / 100,
                (t.y - y) / 100,
                *((way[0] / 10, way[1] / 10, 1) if way else (0, 0, 0)),
                t.owner is not None,
                t.owner == me,
                t.owner == 1 - me,
            )
        return out
