"""Policy integers: nine bits and four unsigned indices into the signed-byte grid."""

from functools import lru_cache
from math import isqrt


BUTTONS = (0, 1, 2, 3, 4, 5, 6, 10, 11)
GRID = tuple(i / (128 if i < 0 else 127) for i in range(-128, 128))
NEUTRAL = (0,) * 9 + (128,) * 4


PAD = tuple(
    round(v * 32767) for v in GRID
)  # what the gym's pad and the engine make of a grid place


@lru_cache(maxsize=None)
def _stick_in_circle(i: int, j: int) -> tuple[int, int]:
    x, y = PAD[i], PAD[j]
    if x * x + y * y <= 32767**2:
        return i, j
    length = isqrt((x * 32767) ** 2 + (y * 32767) ** 2)

    def inside(v):
        sign, steps = (-1, 128) if v < 0 else (1, 127)
        v = abs(v) * 32767**2 // length
        k = v * steps // 32767
        return 128 + sign * (k + (k < steps and abs(PAD[128 + sign * (k + 1)]) <= v))

    return inside(x), inside(y)


def in_circle(action) -> tuple[int, ...]:
    """The action with both sticks inside the circle to which the console limits a stick.

    A place outside keeps its direction and gets the console's length, then goes to the next grid place toward zero on
    each axis; a place inside stays. The engine has the same function, `in_circle` in mgpt-py/src/action.rs, where the
    source is named: what it gives is what is sent, and what the bot sees as its own last input.
    """
    a = tuple(int(v) for v in action)
    return a[:9] + _stick_in_circle(*a[9:11]) + _stick_in_circle(*a[11:])


def one_way(action) -> tuple[int, ...]:
    """The action without D-pad right where D-pad left is held too.

    The game itself never sees both: of two opposite directions it keeps left (and up, which this action has not), on every
    frame, whichever came first. Measured on the real Switch (hw-1, 22 Dec 2026). The engine has the same function.
    """
    a = tuple(int(v) for v in action)
    return a[:8] + (0,) + a[9:] if a[7] else a


def let_through(action, circle: bool, dpad: bool) -> tuple[int, ...]:
    """What gets through of a chosen action, by the two settings of its policy: `in_circle` and `one_way`."""
    a = in_circle(action) if circle else tuple(int(v) for v in action)
    return one_way(a) if dpad else a


class Underway:
    """One player's pads on their way to the game, which reads each `delay` frames later than without a delay. The engine's
    `MatchEnv.set_delay` does the same for the trainer. Empty at a game's start: the game then reads an untouched pad."""

    def __init__(self, delay: int = 0):
        self.pads = [NEUTRAL] * (
            int(delay) + 1
        )  # the newest first, the one the game has read last at the end

    def send(self, pad):
        """Takes in the newest pad and returns the one that the game reads now."""
        self.pads = [pad, *self.pads[:-1]]
        return self.pads[-1]

    @property
    def earlier(self):
        """The pads before the newest, for `features.encode`."""
        return self.pads[1:]


def to_gym(action):
    buttons = [0] * 12
    for slot, held in zip(BUTTONS, action[:9], strict=True):
        buttons[slot] = int(held)
    x, y, cx, cy = (GRID[i] for i in action[9:])
    return {"buttons": buttons, "stick": [x, y], "cstick": [cx, cy]}
