"""An opponent of whom the policy is told only what every fighter has: the fighter UNKNOWN, for a whole match.

A policy that is to beat a fighter it never met must learn to play without knowing whom it faces. `Blind` rewrites its observations: the
opponent's fighter becomes UNKNOWN, his statuses and motions become UNKNOWN's own rows for what all fighters share, and what only one
fighter has becomes 0, "not known". Place, speed, damage, shield, hitstun, animation frame and the like stay: they are seen, not looked up.

Marth's "wait" and R.O.B.'s "wait" are two rows of a policy's table, so keeping the row would name the fighter; that is why UNKNOWN needs rows
of its own, and with them a wider table (`bot/widen.py`). No weight, height or fall speed of a fighter may ever be added here: a policy that
looks those up is another experiment, with inputs of its own.

What still tells something, because it is seen in any match: how he moves, how long his animations last, which moves show as 0, and the policy's
own status when a throw of one fighter alone holds it ("clung_ganon"). None of the fighters in our engine has such a throw.
"""

import torch
from ssbu_gym import kinds


from ..model import behind
from .features import (
    CONTEXT,
    FIGHTER,
    HISTORY,
    INPUT_GROUPS,
    WIDTH,
    Vocabulary,
    encode,
    input_slots,
)

OWN = 480

UNKNOWN = (
    -1
)  # the fighter kind of nobody in particular, in a Vocabulary beside the game's kinds
BEGINS = HISTORY + 14  # 0 on a match's first frame only (vector.ISSUED)
TYPED = input_slots(
    INPUT_GROUPS["tank"] | INPUT_GROUPS["objects"]
)  # R.O.B.'s fuel, charges, lasers and Gyro: they name him


def readable(vocab: Vocabulary, kind: int) -> Vocabulary:
    """`vocab`, in which a fighter whom it does not know (Mario on a Switch) reads as UNKNOWN. Not for `unseen.stand_in`'s guesses."""
    if kind in vocab.kind:
        return vocab
    return Vocabulary(
        vocab.kind | {kind: vocab.kind[UNKNOWN]},
        vocab.status
        | {(kind, c): i for (k, c), i in vocab.status.items() if k == UNKNOWN},
        vocab.motion
        | {(kind, h): i for (k, h), i in vocab.motion.items() if k == UNKNOWN},
    )


class Blind:
    """Rewrites observations (..., WIDTH and what stands behind) so that they do not tell who the opponent is."""

    def __init__(self, vocab: Vocabulary, device="cpu"):
        if UNKNOWN not in vocab.kind:
            raise ValueError(
                "this vocabulary has no UNKNOWN fighter (env.blind.extended, bot/widen.py)"
            )
        self.unknown, self.robot = (
            vocab.kind[UNKNOWN],
            vocab.kind.get(kinds.fighter_kind("robot"), -1),
        )

        def table(
            ids,
        ):  # id -> UNKNOWN's id for the same status or motion, 0 without one
            out = torch.zeros(max(ids.values()) + 1, dtype=torch.long, device=device)
            for (_, what), i in ids.items():
                out[i] = ids.get((UNKNOWN, what), 0)
            return out

        self.status, self.motion = table(vocab.status), table(vocab.motion)
        self.typed, self.second = (
            torch.tensor(slots, device=device)
            for slots in (TYPED, input_slots(INPUT_GROUPS["second"]))
        )

    def __call__(
        self, x: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> torch.Tensor:
        """A copy of `x`, blind in the rows of `hidden` (its shape without the last), in all of them without it.

        R.O.B.'s own tank and things stay for a R.O.B.; for anyone else they are the opponent's and go, and so does all of the group
        "second". His shots are then seen in `env.projectiles`' slots or not at all."""
        y = x.clone()
        his = y[..., FIGHTER:CONTEXT]
        kind, status, motion = his[..., 24:].long().unbind(-1)
        there = (kind != 0) | (his[..., 10] == 1)
        ids = torch.stack(
            (there * self.unknown, self.status[status], self.motion[motion]), -1
        )
        his[..., 24:] = ids.to(y.dtype)
        his[..., 17:20] = (ids != 0).to(y.dtype)
        y[..., self.typed] *= (y[..., 24:25] == self.robot).to(y.dtype)
        if behind(y.shape[-1] - WIDTH)[0]:
            y[..., self.second] = 0
        return y if hidden is None else torch.where(hidden.unsqueeze(-1), y, x)


def encode_blind(state: dict, vocab: Vocabulary, blind: Blind, *args, **kwargs):
    """`features.encode` for one player who is not told whom he faces, the engine's or a Switch's state alike."""
    x = encode(state, readable(vocab, state["opponent"]["kind"]), *args, **kwargs)
    return blind(torch.from_numpy(x)).numpy()
