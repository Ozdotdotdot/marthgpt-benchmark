"""Frozen Marth policy for offline, frame-by-frame evaluation."""

from pathlib import Path
import collections
import json
import torch
import numpy as np
from safetensors.torch import load_file
from ssbu_gym import kinds
from .env import projectiles
from .env.actions import Underway, let_through, to_gym
from .env.blind import Blind, encode_blind
from .env.features import Vocabulary
from .model import HIDDEN, Policy, configure_torch, sample

FIREBALL = (1, 0x15)


class Sight:
    def __init__(self, vocab, inputs):
        self.vocab, self.inputs = vocab, inputs
        self.unseen, self.cutoff, self.things, self.told, self.delay = (
            "unknown",
            None,
            True,
            False,
            0,
        )
        self.blind = Blind(vocab)
        self.fight, self.tracker = (
            0,
            projectiles.Tracker(projectiles.PROPS | projectiles.WORN["mario"]),
        )
        self.reset()

    def reset(self) -> None:
        self.fight, self.previous, self.counts, self.kinds = (
            self.fight + 1,
            None,
            collections.Counter(),
            collections.Counter(),
        )

    def see(self, state: dict, objects, issued=None, earlier=()) -> np.ndarray:
        """`state`: the enriched ego state, Mario still himself. `objects`: `ObjectReader.read()` in the same frame."""
        how = dict(inputs=self.inputs, earlier=earlier)
        x = encode_blind(state, self.vocab, self.blind, self.previous, issued, **how)
        self.previous = state
        me, sides = state["side"], (state["self"], state["opponent"])
        frame = projectiles.from_objects(
            state["frame"],
            self.fight,
            [(f["x"], f["y"]) for f in (sides if me == 0 else sides[::-1])],
            objects,
        )
        self.tracker.update(frame)
        self.counts["frames"] += 1
        self.kinds.update((t.pool, t.kind) for t in frame.things)
        self.counts["fireball there"] += any(
            (t.pool, t.kind) == FIREBALL for t in frame.things
        )
        if not self.things:
            return x
        block, (x0, y0) = self.tracker.view(me), frame.at[me]
        near = sorted(
            self.tracker.seen, key=lambda t: (t.x - x0) ** 2 + (t.y - y0) ** 2
        )[: projectiles.SLOTS]
        if balls := [t for t in near if (t.pool, t.kind) == FIREBALL]:
            self.counts["fireball shown"] += 1
            self.counts["fireball with a speed"] += any(
                self.tracker.speed(t) is not None for t in balls
            )
        self.counts["not all shown"] += bool(block[2])
        return np.concatenate((x, block))

    def describe(self) -> dict:
        """The way it sees, for a log."""
        return dict(
            unseen=self.unseen,
            cutoff=self.cutoff,
            projectiles=self.things,
            laser_slot="never a fireball",
            told=self.told,
            delay=self.delay,
        )

    def report(self) -> dict:
        """What was there and what was shown since the match began."""
        return (
            self.describe()
            | dict(self.counts)
            | {
                "things": {
                    kinds.weapon_name(k) if p == 1 else f"item {k:#x}": n
                    for (p, k), n in self.kinds.items()
                }
            }
        )


class Marth:
    """One recurrent player per game. Call act_enriched on every frame."""

    def __init__(self, port=0, seed=120001):
        if port not in (0, 1):
            raise ValueError("Use port 0 or 1")
        configure_torch()
        folder = Path(__file__).resolve().parent
        data = json.loads((folder / "config.json").read_text())
        self.port, self.seed = port, int(seed)
        self.model = Policy().eval()
        self.model.load_state_dict(
            load_file(folder / "marth.safetensors", device="cpu")
        )
        self.delay = 0
        self.id, self.inputs, self.circle, self.dpad, self.every = (
            data[k] for k in ("policy_id", "inputs", "circle", "dpad", "every")
        )
        self.vocab = Vocabulary.from_json(data["vocab"])
        self.sight = Sight(self.vocab, self.inputs)
        self.rng = torch.Generator()
        self.reset()

    def describe(self) -> dict:
        return dict(
            policy=self.id,
            weights=self.model.project[0].in_features,
            every=self.every,
            inputs=self.inputs,
            circle=self.circle,
            dpad=self.dpad,
            **self.sight.describe(),
        )

    def report(self) -> dict:
        return dict(policy=self.id, **self.sight.report())

    def reset(self) -> None:
        self.rng.manual_seed(self.seed)
        self.h, self.step_idx, self.issued, self.gyro = (
            torch.zeros(1, 1, HIDDEN),
            0,
            None,
            None,
        )
        self.underway = Underway(self.delay)
        self.sight.reset()

    @torch.inference_mode()
    def answer(self, state: dict, objects):
        """The pad that the game has to read now: with a delay, one that was chosen so many frames ago."""
        self.x = self.sight.see(state, objects, self.issued, self.underway.earlier)
        if self.step_idx % self.every == 0:
            self.logits, _, self.h = self.model(
                torch.from_numpy(self.x)[None, None], self.h
            )
            self.issued = let_through(
                tuple(sample(self.logits, self.rng, self.model.law).view(-1).tolist()),
                self.circle,
                self.dpad,
            )
        self.step_idx += 1
        return self.underway.send(self.issued)

    def act_enriched(self, state, objects):
        if state["side"] != self.port:
            raise ValueError("Use Marth's perspective and zero-based port")
        return to_gym(self.answer(state, objects))
