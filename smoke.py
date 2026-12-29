from ssbu_gym import kinds
from ssbu_gym.objects import GameObject

MARIO, MARTH = kinds.fighter_kind("mario"), kinds.fighter_kind("marth")
BALL = 0x15


def fighter(kind, x, y=0.0, status=0, motion="wait", entry=0):
    return dict(
        entry_id=entry,
        kind=kind,
        x=x,
        y=y,
        facing=1.0,
        damage=20.0,
        action_state=status,
        action_frame=3.0,
        on_ground=1,
        jumps_left=2,
        stocks_left=3,
        is_on_rebirth=0,
        motion=motion,
        raw_flags=(1 << 31) - 1,
        shield_hp=50.0,
        hitstun_frames=0.0,
        hitlag=0,
        hit_status=0,
        ledge_grabs=0,
        air_dodge_used=0,
        dodge_wear=0.0,
        ledge_intangible=0,
        resources={},
    )


def state(frame, me=(0.0, 0.0), his=(60.0, 0.0), status=0, motion="wait", kind=MARIO):
    return dict(
        self=fighter(MARTH, *me),
        opponent=fighter(kind, *his, status, motion, 1),
        frame=frame,
        side=0,
        time_left=9000 - frame,
        gyro=None,
        projectiles=[],
    )


def thing(x, y, kind=BALL, id=0x10010000, owner=1, pool=1):
    return GameObject(pool, id, kind, owner, x, y, 0, 4)


def test(agent):
    results = []
    for i in range(120):
        obs = state(i, his=(60 - i * 0.3, 0.0))
        objs = [thing(55 - i * 0.5, 7.0)] if i < 80 else []
        results.append(agent.answer(obs, objs))
    assert agent.sight.counts["fireball shown"] > 0
    assert all(a == b for a, b in zip(results[::2], results[1::2]))
    return results


if __name__ == "__main__":
    from marth8751 import Marth

    agent = Marth()
    pads = test(agent)
    agent.reset()
    assert test(agent) == pads
    print(
        "PASS: 120 frames, projectile tracking, two-frame holds, seeded reset",
        agent.describe(),
    )
    agent.reset()
    pad = agent.act_enriched(state(0), [thing(55, 7)])
    assert len(pad["buttons"]) == 12 and len(pad["stick"]) == len(pad["cstick"]) == 2
