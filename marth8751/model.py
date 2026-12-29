"""Time-major recurrent actor-critic and its joint action distribution."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .env.actions import _stick_in_circle
from .env.features import (
    ALL_INPUTS,
    CONTEXT,
    FIGHTER,
    HISTORY,
    MAX_DELAY,
    PAD,
    SECOND,
    TOLD_SLOT,
    WIDTH,
    input_slots,
)
from .env.projectiles import THINGS

HIDDEN = 256
LEAN = (
    "hold",
    "stay",
    "start",
)  # the buffers of `Policy.calm`; a policy from before them has zeros
# The calm start, a tick: any button pressed, a held one let go; then per axis (stick x, y, C-stick x, y) the chance of a
# new draw from the centre and from anywhere else. Measured with untrained policies, see README.md.
CALM = dict(
    press=0.05,
    release=0.20,
    leave=((0.10, 0.10), (0.10, 0.10), (0.05, 0.30), (0.05, 0.30)),
)

# Compact autoregressive Smash controller (--compact-pad): 12 clean button/C-stick actions x 25 main-stick positions
# conditioned on the button choice. Every pair maps invertibly to a legal 13-byte Switch pad (zero macros, zero taunts).
COMPACT_BTNS = 12
COMPACT_STICKS = 25
COMPACT_DIM = 64
COMPACT_BTN_TABLE = (
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 128),  # 0: NONE
    (1, 0, 0, 0, 0, 0, 0, 0, 0, 128, 128),  # 1: A (jab/tilt/smash/aerial)
    (0, 1, 0, 0, 0, 0, 0, 0, 0, 128, 128),  # 2: B (specials / Up-B recovery)
    (
        0,
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        128,
        128,
    ),  # 3: JUMP (X; 1 tick@2f = short-hop, 2+ = full-hop)
    (
        0,
        0,
        0,
        0,
        0,
        1,
        0,
        0,
        0,
        128,
        128,
    ),  # 4: SHIELD (R; shield/roll/spotdodge/airdodge/tech)
    (0, 0, 0, 0, 0, 0, 1, 0, 0, 128, 128),  # 5: GRAB (ZR)
    (
        1,
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        128,
        128,
    ),  # 6: JUMP+A (instant rising short-hop aerial)
    (
        0,
        0,
        1,
        0,
        0,
        1,
        0,
        0,
        0,
        128,
        128,
    ),  # 7: SHIELD+JUMP (frame-1 Jump Out-of-Shield)
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128),  # 8: C_LEFT
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 128),  # 9: C_RIGHT
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 255),  # 10: C_UP
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 0),  # 11: C_DOWN
)


def _build_compact_sticks() -> tuple[tuple[int, int], ...]:
    pts = [(128, 128)]  # 0: neutral
    for k in range(
        8
    ):  # 1..8: 8 tilt-ring directions at radius 0.55 (tilts/walks without dash/smash)
        a = k * math.pi / 4
        x = max(0, min(255, round(128 + 127 * 0.55 * math.cos(a))))
        y = max(0, min(255, round(128 + 127 * 0.55 * math.sin(a))))
        pts.append(_stick_in_circle(x, y))
    for k in range(
        16
    ):  # 9..24: 16 full-ring directions every 22.5 deg (dash/smash/DI/Up-B angles)
        a = k * math.pi / 8
        x = max(0, min(255, round(128 + 128 * math.cos(a))))
        y = max(0, min(255, round(128 + 128 * math.sin(a))))
        pts.append(_stick_in_circle(x, y))
    return tuple(pts)


COMPACT_STICK_TABLE = _build_compact_sticks()
_COMPACT_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _compact_tables(device: torch.device):
    t = _COMPACT_CACHE.get(device)
    if t is None:
        btn = torch.tensor(COMPACT_BTN_TABLE, dtype=torch.uint8, device=device)
        sig = btn[
            :, [0, 1, 2, 5, 6, 9, 10]
        ]  # unique 7-column signature for all 12 rows
        stk = torch.tensor(COMPACT_STICK_TABLE, dtype=torch.uint8, device=device)
        t = _COMPACT_CACHE[device] = (btn, sig, stk)
    return t


def compact_to_pad(btn: torch.Tensor, stick: torch.Tensor) -> torch.Tensor:
    """Convert compact indices (btn: 0..11, stick: 0..24) into exact uint8[13] Switch pads."""
    b_tab, _, s_tab = _compact_tables(btn.device)
    b = b_tab[btn]
    s = s_tab[stick]
    return torch.cat((b[..., :9], s, b[..., 9:]), dim=-1)


def pad_to_compact(action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Invertible recovery of compact indices (btn, stick) from uint8[13] pads emitted by `compact_to_pad`."""
    _, sig_tab, s_tab = _compact_tables(action.device)
    a = action.to(torch.uint8)
    sig = torch.stack(
        (a[..., 0], a[..., 1], a[..., 2], a[..., 5], a[..., 6], a[..., 11], a[..., 12]),
        dim=-1,
    )
    btn = (sig.unsqueeze(-2) == sig_tab).all(-1).long().argmax(-1)
    stk = (a[..., 9:11].unsqueeze(-2) == s_tab).all(-1).long().argmax(-1)
    return btn, stk


class Compact(nn.Module):
    """Autoregressive 2-head Smash controller: 12 button/C-stick actions -> 25 main-stick positions conditioned on button."""

    def __init__(self, none_bias: float = 0.0):
        super().__init__()
        self.btn = nn.Linear(HIDDEN, COMPACT_BTNS)
        self.state = nn.Linear(HIDDEN, COMPACT_DIM)
        self.embed = nn.Embedding(COMPACT_BTNS, COMPACT_DIM)
        self.stick = nn.Linear(COMPACT_DIM, COMPACT_STICKS)
        nn.init.zeros_(self.btn.weight)
        nn.init.zeros_(self.btn.bias)
        nn.init.zeros_(self.stick.weight)
        nn.init.zeros_(self.stick.bias)
        with torch.no_grad():
            self.btn.bias[0] = float(
                none_bias
            )  # 0.0 -> 8.3% NONE (uniform); 2.0 -> 40.2% NONE
            self.stick.bias[0] = 0.5  # mild neutral stick prior


def compact_stick_logits(law, state: torch.Tensor, btn: torch.Tensor) -> torch.Tensor:
    """Stick logits (..., 25) given state (..., 64) and chosen btn (...,). Supports both single and stacked (P, M, ...) weights."""
    _, embed_w, stick_w, stick_b = law
    if embed_w.dim() == 3:
        p = embed_w.shape[0]
        row = torch.arange(p, device=state.device).view(p, *([1] * (btn.dim() - 1)))
        emb = embed_w[row, btn]
        h = F.silu(state + emb)
        return torch.baddbmm(
            stick_b.unsqueeze(1), h.reshape(p, -1, COMPACT_DIM), stick_w.transpose(1, 2)
        ).view(*state.shape[:-1], COMPACT_STICKS)
    return F.linear(F.silu(state + F.embedding(btn, embed_w)), stick_w, stick_b)


TABLES = (
    "kind",
    "status",
    "motion",
)  # the embeddings of a Policy and of a OneCritic, by the ids in an observation
OUTPUTS = 9 + 4 * 256
INTO = (
    2 * 64 + WIDTH - CONTEXT
)  # what `Policy.project` reads without the group "second" and earlier pads
# The linked pad: a tick's axes are drawn in this order (C-stick x and y, stick x and y; the numbers are the action's axes).
ORDER = (2, 3, 0, 1)
LINK = 64  # width of the layer that joins what the policy remembers with what it has just drawn
SEEN = (
    10,
    15,
    20,
    25,
)  # what each axis in this order sees: a constant, nine buttons, five values per axis before it


def configure_torch():
    torch.set_num_threads(1)
    # cuDNN defaults to TF32 for RNNs here. Match the fp32 CPU actor.


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.kind = nn.Embedding(3, 8, padding_idx=0)
        self.status = nn.Embedding(1024, 16, padding_idx=0)
        self.motion = nn.Embedding(4096, 24, padding_idx=0)
        self.fighter = nn.Sequential(
            nn.Linear(72, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU()
        )
        self.project = nn.Sequential(
            nn.Linear(INTO, HIDDEN), nn.LayerNorm(HIDDEN), nn.SiLU()
        )
        self.gru = nn.GRU(HIDDEN, HIDDEN)
        self.actor = nn.Linear(HIDDEN, 9 + 4 * 256)
        # Exact initial prior, full support. Hidden state can affect logits after one update.
        nn.init.zeros_(self.actor.weight)
        with torch.no_grad():
            self.actor.bias[:9].fill_(math.log(0.05 / 0.95))
            sticks = self.actor.bias[9:].view(4, 256)
            sticks.fill_(math.log(0.30 / 253))
            sticks[:, [0, 255]] = math.log(0.10)
            sticks[:, 128] = math.log(0.50)
        # Added to the actor's outputs by what the policy itself sent last (see `calm`), all zero without a calm start.
        self.register_buffer(
            "hold", torch.zeros(9, 2)
        )  # to a button that is up, to one that is held
        self.register_buffer(
            "stay", torch.zeros(4, 256)
        )  # to the place where the axis stands, by place
        self.register_buffer(
            "start", torch.zeros(OUTPUTS)
        )  # the actor's bias at the start, which the learner prices
        self.link = None  # see `linked`
        self.compact = None  # see `compacted`
        self.register_buffer("told", None)  # see `informed`

    def compacted(self, none_bias: float = 0.0):
        """Replaces the 1,033-logit raw pad head with the 12x25 autoregressive Compact Smash controller."""
        if self.compact is None:
            self.compact = Compact(none_bias=none_bias).to(self.actor.weight.device)
        return self

    def linked(self):
        """Lets each stick axis know what else this tick's pad holds: the buttons, and the axes drawn before it.

        Without it the 13 parts are drawn independently given the memory, so a policy that weighs "up and A" against
        "shield alone" must also try up with the shield. The pad stays the full one. The layer's output starts at zero, so
        nothing changes until training changes it. The buttons stay independent of each other.
        """
        if self.link is None:
            self.link = Link().to(self.actor.weight.device)
        return self

    def delayed(self, earlier: int):
        """Makes room for the `earlier` pads before the newest, which stand behind the WIDTH inputs of a player whose pads
        reach the game that many frames late: without them only the memory knows what is under way.

        The new weights start at zero, so nothing changes until training changes it. Replaces the first layer's weight, so
        call it before an optimizer is made. A policy that has more room than its delay reads zeros there.
        """
        if not self.earlier <= earlier <= MAX_DELAY:
            raise ValueError(
                f"room for {self.earlier} to {MAX_DELAY} earlier pads, not {earlier}"
            )
        if earlier == self.earlier:  # an optimizer may hold the weight
            return self
        return self._reads(self.second, earlier)

    def informed(self):
        """Tells the policy at every look how late its pads are (`env.features.tell_delay`), for matches with different delays. The
        weights of that input start at zero, so nothing changes until training changes it. The mark `told` is saved with the weights: code that
        does not know it cannot load them, and `forward` refuses an observation that does not say the delay."""
        if self.told is None:
            self.told = torch.ones(1, device=self.actor.weight.device)
            untold(self.project[0].weight.data)
        return self

    def seconded(self):
        """Makes room for the input group "second", what a R.O.B. sees of another R.O.B.'s things. As `delayed`: from zero, and
        before an optimizer is made. An observation without the group is read as one with zeros there."""
        return self if self.second else self._reads(True, self.earlier)

    def tracked(self):
        """Makes room for what `env.projectiles` tells of any fighter's projectiles, behind everything else. As `delayed`: from zero, and
        before an optimizer is made. A policy that has learned from them refuses an observation without them."""
        return self if self.things else self._reads(self.second, self.earlier, True)

    def _reads(self, second: bool, earlier: int, things: bool | None = None):
        first, things = self.project[0], self.things if things is None else things
        first.weight = nn.Parameter(
            fitted(
                first.weight.data,
                INTO + SECOND * second + PAD * earlier + THINGS * things,
            )
        )
        first.in_features = first.weight.shape[1]
        return self

    @property
    def earlier(self) -> int:
        return behind(self.project[0].in_features - INTO)[1]

    @property
    def second(self) -> bool:
        return behind(self.project[0].in_features - INTO)[0]

    @property
    def things(self) -> bool:
        return has_things(self.project[0].in_features - INTO)

    @torch.no_grad()
    def calm(self, press=CALM["press"], release=CALM["release"], leave=CALM["leave"]):
        """Turns a fresh policy into one that mostly keeps the pad it holds.

        Only the starting chances change. Each tick still draws nine free buttons and four free axes, every pad can follow
        every other, nothing is pressed or returned for the policy, and nothing but its own last pad (an input it has
        anyway) decides the offsets. The layers before add to them without a limit, so training can take them back.
        """
        if self.actor.weight.any():
            raise ValueError(
                "only a fresh policy can start calm: the offsets would change what a trained one plays"
            )
        up, held = (
            math.log(p / (1 - p)) for p in (1 - (1 - press) ** (1 / 9), 1 - release)
        )
        self.actor.bias[:9] = (up + held) / 2
        self.hold[:] = torch.tensor([up - held, held - up]) / 2
        # New place = the old one with chance 1 - c, else a draw from today's start, whose chance of the old place is p.
        p = self.actor.bias[9:].view(4, 256).softmax(-1)
        leave = torch.tensor(leave, device=p.device)
        c = leave[:, 1:].expand(4, 256).clone()
        c[:, 128] = leave[:, 0]
        self.stay[:] = torch.log1p((1 - c) / (c * p))
        self.start.copy_(self.actor.bias)
        return self

    def _load_from_state_dict(self, state, prefix, *rest):
        for k in LEAN:
            state.setdefault(prefix + k, torch.zeros_like(getattr(self, k)))
        if prefix + "compact.btn.weight" in state:
            self.compacted()
        if prefix + "link.out" in state:
            self.linked()
        elif (
            self.link is not None
        ):  # a policy without it: the same layer with nothing to say
            for k, v in self.link.state_dict().items():
                state[f"{prefix}link.{k}"] = torch.zeros_like(v) if k == "out" else v
        fit_tables(self, state, prefix)
        first = prefix + "project.0.weight"
        if prefix + "told" in state:
            self.informed()
        elif (
            self.told is not None
        ):  # one that was never told: that input was zero, so its weights there are only noise
            state[prefix + "told"] = torch.ones_like(self.told)
            state[first] = untold(torch.as_tensor(state[first]).clone())
        if first in state:
            second, earlier = behind(state[first].shape[1] - INTO)
            if second:
                self.seconded()
            self.delayed(max(self.earlier, earlier))
            if has_things(state[first].shape[1] - INTO):
                self.tracked()
            state[first] = fitted(state[first], self.project[0].in_features)
        super()._load_from_state_dict(state, prefix, *rest)

    def core(self, x, hidden=None):
        t, b, _ = x.shape
        fighters = x[..., :CONTEXT].reshape(t, b, 2, FIGHTER)
        kind, status, motion = fighters[..., 24:].long().unbind(-1)
        local = torch.cat(
            (
                fighters[..., :24],
                self.kind(kind),
                self.status(status),
                self.motion(motion),
            ),
            -1,
        )
        both = self.fighter(local).reshape(t, b, 128)
        rest = x[..., CONTEXT:]
        # A player with a shorter delay than this policy has room for, or one who sees no second R.O.B.
        rest = fitted(rest, self.project[0].in_features - 2 * 64, WIDTH - CONTEXT)
        projected = self.project(torch.cat((both, rest), -1))
        return self.gru(projected, hidden)

    def forward(self, x, hidden=None):
        if (
            self.told is not None
            and x.device.type == "cpu"
            and not (x[..., TOLD_SLOT + 1] == 1).all()
        ):
            raise ValueError(
                "this policy was trained with mixed delays and has to be told its delay (env.features.tell_delay)"
            )
        if (
            self.things
            and x.device.type == "cpu"
            and self.project[0].weight[:, -THINGS:].any()
            and not (has_things(x.shape[-1] - WIDTH) and (x[..., -THINGS] == 1).all())
        ):
            raise ValueError(
                "this policy was trained with every fighter's projectiles and has to be shown them (env.projectiles)"
            )
        y, h = self.core(x, hidden)
        if self.compact is not None:
            logits = torch.cat(
                (self.compact.btn(y).float(), self.compact.state(y).float()), -1
            )
            return logits, None, h
        buttons, place, stay = lean(x, self.hold, self.stay)
        logits = self.actor(y)
        logits = torch.cat(
            (
                logits[..., :9] + buttons,
                logits[..., 9:]
                .unflatten(-1, (4, 256))
                .scatter_add(-1, place, stay.to(logits.dtype))
                .flatten(-2),
            ),
            -1,
        )
        if self.link is not None:
            logits = torch.cat((logits, y @ self.link.state), -1)
        return logits, None, h

    @property
    def law(self):
        """What `sample` and `likelihood` need besides the outputs: None, compact tuple, or the linked pad's two tables."""
        if self.compact is not None:
            return (
                "compact",
                self.compact.embed.weight.float(),
                self.compact.stick.weight.float(),
                self.compact.stick.bias.float(),
            )
        return None if self.link is None else (self.link.seen, self.link.out)


def has_things(columns: int) -> bool:
    """Whether the last THINGS of these columns are `env.projectiles`': 57 and 57 + 22 leave other remainders by 13 than 0 and 22."""
    return columns % PAD in (THINGS % PAD, (THINGS + SECOND) % PAD)


def behind(columns: int) -> tuple[bool, int]:
    """What `columns` behind the WIDTH inputs hold: the group "second" or not (it stands first), and how many earlier pads.
    22 columns are never a number of pads of 13, so the width alone tells. What `has_things` tells of stands last and is not counted."""
    columns -= THINGS * has_things(columns)
    second = columns % PAD != 0
    earlier, rest = divmod(columns - SECOND * second, PAD)
    if rest or not 0 <= earlier <= MAX_DELAY:
        raise ValueError(
            f"{columns} columns behind the inputs are neither the second R.O.B.'s nor pads"
        )
    return second, earlier


def fitted(weight, columns: int, base: int = INTO):
    """The first layer's weight (its Adam moments, or an observation, by `base`: what stands before the group "second") with
    zeros for what it lacks of `columns`: the group's own places, which come before the earlier pads, the oldest pads, and the
    projectiles of `env.projectiles`, which stay last."""
    if weight.shape[-1] == columns:
        return weight
    shows, room = has_things(weight.shape[-1] - base), has_things(columns - base)
    if shows > room:
        raise ValueError(f"no room for {weight.shape[-1]} inputs in {columns}")
    if room:
        rest, things = (
            (weight[..., :-THINGS], weight[..., -THINGS:])
            if shows
            else (weight, weight.new_zeros(*weight.shape[:-1], THINGS))
        )
        return torch.cat((fitted(rest, columns - THINGS, base), things), -1)
    (has, pads), (wants, room) = behind(weight.shape[-1] - base), behind(columns - base)
    if has > wants or pads > room:
        raise ValueError(f"no room for {weight.shape[-1]} inputs in {columns}")
    if wants > has:
        weight = torch.cat(
            (
                weight[..., :base],
                weight.new_zeros(*weight.shape[:-1], SECOND),
                weight[..., base:],
            ),
            -1,
        )
    return F.pad(weight, (0, columns - weight.shape[-1]))


def roomier(table, rows: int):
    """An embedding table (or its Adam moments) with zeros below for ids that it does not have, up to `rows`. It never loses any:
    that takes somebody who knows which are in use (`bot.widen.into`)."""
    if table.shape[0] > rows:
        raise ValueError(f"no room for {table.shape[0]} rows of a table in {rows}")
    return (
        table
        if table.shape[0] == rows
        else F.pad(table, (0, 0, 0, rows - table.shape[0]))
    )


def grow_tables(module, rows):
    """Gives a Policy's or a OneCritic's tables room for `rows` (kinds, statuses, motions) ids. The ids it knows keep their rows, so it plays and
    judges to the bit as before; the new rows are zero until `bot.widen` fills them. Before an optimizer is made."""
    for name, n in zip(TABLES, rows, strict=True):
        table = getattr(module, name)
        if n < table.num_embeddings:
            raise ValueError(
                f"no room for {table.num_embeddings} rows of {name!r} in {n}"
            )
        if n > table.num_embeddings:
            table.weight, table.num_embeddings = (
                nn.Parameter(roomier(table.weight.data, n), table.weight.requires_grad),
                n,
            )
    return module


def fit_tables(module, state: dict, prefix: str = "") -> None:
    """For loading: smaller tables in `state` get zeros below, for larger ones the module grows."""
    keys = [f"{prefix}{name}.weight" for name in TABLES]
    if not all(k in state for k in keys):
        return
    rows = [
        max(state[k].shape[0], getattr(module, name).num_embeddings)
        for k, name in zip(keys, TABLES)
    ]
    grow_tables(module, rows)
    for k, n in zip(keys, rows):
        if state[k].shape[0] < n:
            state[k] = roomier(torch.as_tensor(state[k]), n)


def untold(weight):
    """Sets the columns of a first layer's weight that read `tell_delay`'s two inputs to zero, in place."""
    weight[:, 2 * 64 + TOLD_SLOT - CONTEXT :][:, :2] = 0
    return weight


def widened(weight, columns: int):
    """A first layer's weight with zeros behind it for the inputs it does not read, up to `columns`."""
    return (
        weight
        if weight.shape[-1] == columns
        else F.pad(weight, (0, columns - weight.shape[-1]))
    )


class Link(nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(
            1
        )  # its own numbers: a run draws the same others with and without it
        self.state = nn.Parameter(
            torch.randn(HIDDEN, LINK, generator=g) / math.sqrt(HIDDEN)
        )
        self.seen = nn.Parameter(torch.randn(4, SEEN[-1], LINK, generator=g) / 2)
        self.out = nn.Parameter(torch.zeros(4, LINK, 256))


def tents(places):
    """An axis' place (0 to 255) as five values: how near it is to the left end, half left, the centre, half right, the end."""
    v = ((places.float() - 128) / 127).clamp(min=-1).unsqueeze(-1)
    return (1 - 2 * (v - torch.linspace(-1, 1, 5, device=v.device)).abs()).clamp(min=0)


def link_shift(law, k: int, state, seen):
    """What is added to the outputs of the `k`-th axis in ORDER. `seen` lists what is drawn already: buttons, then tents.
    The tables may have one more dimension in front, the policies, which is then the first one of `state`."""
    into, out = law
    f = torch.cat((torch.ones_like(seen[0][..., :1]), *seen), -1)
    return F.silu(state + f @ into[..., k, : SEEN[k], :]) @ out[..., k, :, :]


def link_shifts(law, state, actions):
    """The same for all four axes of known actions, in the action's order (..., 4, 256)."""
    seen, shifts = [actions[..., :9].float()], [None] * 4
    for k, axis in enumerate(ORDER):
        shifts[axis] = link_shift(law, k, state, seen)
        seen.append(tents(actions[..., 9 + axis]))
    return torch.stack(shifts, -2)


def last_pad(x):
    """The buttons (0 or 1) and places (0 to 255) of the policy's own last pad, from its features. Before a game's first
    pad they are zero, which reads as the untouched pad."""
    grid = x[..., HISTORY + 9 : HISTORY + 13]
    return x[..., HISTORY : HISTORY + 9], (
        grid * torch.where(grid < 0, 128, 127)
    ).round().long().clamp(-128, 127) + 128


def lean(x, hold, stay):
    """What `Policy.calm` adds: per button, and per axis the place (..., 4, 1) and the amount there (..., 4, 1).

    `hold` and `stay` may have one more dimension in front, the policies, which is then the first one of `x`.
    """
    held, place = last_pad(x)
    if hold.dim() == 3:
        hold = hold.unsqueeze(1)
        amount = stay.gather(-1, place.transpose(1, 2)).transpose(1, 2)
    else:
        amount = stay[torch.arange(4, device=x.device), place]
    return (
        hold[..., 0] + held * (hold[..., 1] - hold[..., 0]),
        place.unsqueeze(-1),
        amount.unsqueeze(-1),
    )


def without_inputs(tensor, mask: int):
    """Sets the columns of `Policy.project.0.weight` (or of its Adam moments) that read the input groups in `mask` to
    zero, in place: the policy then plays as if those inputs were zero, whatever they are. A weight without the group "second"
    has earlier pads, or nothing, in its place: that group is left out then."""
    slots = [
        s for s in input_slots(mask) if s < WIDTH or behind(tensor.shape[1] - INTO)[0]
    ]
    if slots:
        tensor[:, [2 * 64 + s - CONTEXT for s in slots]] = 0
    return tensor


def only_trained_inputs(weights: dict, trained: int) -> dict:
    """The same for the groups a policy was not trained with. A policy from before a group existed has its random starting
    weights in those columns: a zero input neither used nor trained them."""
    without_inputs(weights["project.0.weight"], ALL_INPUTS & ~int(trained))
    return weights


def split(logits):
    if logits.shape[-1] != OUTPUTS:
        raise ValueError("a linked policy's outputs need its law (Policy.law)")
    return logits[..., :9], logits[..., 9:].unflatten(-1, (4, 256))


def sample(logits, generator=None, law=None):
    if law is not None and len(law) == 4 and law[0] == "compact":
        btn_l, state = (
            logits[..., :COMPACT_BTNS].float(),
            logits[..., COMPACT_BTNS:].float(),
        )
        btn = torch.multinomial(
            btn_l.flatten(0, -2).softmax(-1), 1, generator=generator
        ).view(btn_l.shape[:-1])
        stk_l = compact_stick_logits(law, state, btn)
        stk = torch.multinomial(
            stk_l.flatten(0, -2).softmax(-1), 1, generator=generator
        ).view(stk_l.shape[:-1])
        return compact_to_pad(btn, stk).long()
    state, (buttons, axes) = (
        logits[..., OUTPUTS:],
        split(logits if law is None else logits[..., :OUTPUTS]),
    )
    bits = torch.bernoulli(buttons.sigmoid(), generator=generator).long()
    if law is not None:
        seen, bins = [bits.float()], [None] * 4
        for k, axis in enumerate(ORDER):
            z = axes[..., axis, :] + link_shift(law, k, state, seen)
            bins[axis] = torch.multinomial(
                z.flatten(0, -2).softmax(-1), 1, generator=generator
            ).view(z.shape[:-1])
            seen.append(tents(bins[axis]))
        return torch.cat((bits, torch.stack(bins, -1)), -1)
    bins = torch.multinomial(axes.flatten(0, -2).softmax(-1), 1, generator=generator)
    return torch.cat((bits, bins.reshape(axes.shape[:-1])), dim=-1)
