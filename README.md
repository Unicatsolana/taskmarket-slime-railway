# Beat the slime mould — entry

Practice score: 72.1 (real railway beaten in 5 of 5 practice cities).
How the recipe works: population-weighted k-means centres plus the peaks form candidate nodes; a greedy set-cover picks segments by newly covered people per km, then chords are added by bridge-km eliminated and detour gained per km, and redundant segments are pruned while internal people/detour/cut-off targets hold. Several centre counts and seeds are tried per city and the shortest network meeting the targets is kept, with targets adapted to total population and to how concentrated people are around the centre.
The change that saved the most track: chord augmentation scored by stranded bridge-km eliminated per km of chord, which fixes cut-off and detour for a fraction of the cost of densifying the whole mesh. The latest change sets a lower bar in small, spread-out cities, where the real network covers far fewer people and strands far more when cut, so the old bar only bought track the score does not reward; achieved metrics still overshoot the lower bar.
Where it will probably fail: a small, spread-out city with a dense, mature metro (real people-near high and cut-off low despite the spread) — the adapted targets would be set too low there; also cities split by a wide river or bay, where straight segments waste coverage over water.

Run: `python entry.py city.json network.json` (numpy/scipy only, deterministic seeds, ~50-115 s per practice city).
