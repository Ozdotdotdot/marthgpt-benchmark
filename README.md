# MarthGPT Benchmark

A frozen Marth opponent for comparing Super Smash Bros. Ultimate agents. This is the self-play reinforcement learning policy that went **91–9 against [Matt Steele’s Counterplay Mario](https://x.com/mattsteele)** in our setup. Matt’s work inspired me to start building MarthGPT.

The release includes the recurrent policy, SafeTensors weights, observation encoder and controller mapping. You can test inference without a game. To play matches, supply your own environment and state adapter. The private Rust simulator, game files, memory reader and training pipeline are outside this release.

## Try it

Use Python 3.12+ and Git in a fresh environment. CPU inference is sufficient.

```sh
git clone https://github.com/Ozdotdotdot/marthgpt-benchmark.git
cd marthgpt-benchmark
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke.py
```

On Windows PowerShell use `.venv\Scripts\Activate.ps1` for activation. The smoke test checks synthetic observations, tracking a fireball, two-frame action holds and a seeded reset. To check file integrity on Linux, run `sha256sum -c SHA256SUMS`.

## Connect your own harness

```python
from marth8751 import Marth
from smoke import state, thing

marth = Marth(port=0, seed=120001)
# Replace these example inputs with fresh observations each game frame.
pad = marth.act_enriched(state(0), [thing(55, 7)])
print(pad["buttons"], pad["stick"], pad["cstick"])
```

- Create one player per match. Call once **every frame** in order, even when the pad is held. The GRU makes a new decision every two frames (30 decisions per game second), with zero added delay. Calling only on alternate frames halves the decision rate again.
- Follow [smoke.py](smoke.py) for the complete input example. Use Marth as `self`, the other player as `opponent`, and a zero-based `side` matching the port. Provide new dictionaries each frame. Positions are absolute game coordinates, time remaining is in frames, and raw_flags describes valid fields per ssbu-gym.
- Supply current weapon and item GameObjects with stable IDs, ownership and positions. Pass an empty list if none exist. The opponent identity is masked as UNKNOWN while shared actions, movement and projectiles remain visible.
- Output uses the ssbu-gym 12-button layout and two normalized two-axis sticks. See [actions.py](marth8751/env/actions.py). Preserve the controller mapping when comparing runs.
- The reference game version is **13.0.5**. For Eden 1.0.0, translate statuses, motions and resources by meaning before calling the policy. This adapter has not been tested in a live Eden match.

## Reference result and limits

Battlefield, three stocks, seven minutes, no hazards or items. Marth sampled at temperature 1. We used Counterplay Mario with a FLUDD compatibility fix for 13.0.5. Mario was an evaluation opponent and was not used to train this policy.

The 91 wins combine an 18–2 corrected rematch and a 73–7 fresh series. The first 20 seeds were reused from an earlier compatibility test, which is excluded. The fresh series was shortened from 100 to 80 after seeing 46–4. The combined set has 100 distinct seeds and 50 games on each port. This measures one matchup under those settings. It does not establish performance against humans or other versions of Mario.

For comparisons, freeze both policies, record seeds and game versions, balance ports, set the game count in advance and report timeouts separately. A fixed seed alone does not guarantee identical matches across runtimes.

## Checkpoint

`blind8751_3p0b` · `marth-main-f3001024512` · [weights](marth8751/marth.safetensors) · [numeric vocabulary and configuration](marth8751/config.json)

The actor weights are unchanged. The training critics were removed. Export validation matched logits, recurrent state and sampled actions against the original over 480 synthetic frames across two ports and two seeds. This is an inference check, not a rerun of the 100 matches.

## License

The included code and weights are released under the [MIT license](LICENSE). Third-party dependencies retain their own licenses. This independent project is unaffiliated with Nintendo.
