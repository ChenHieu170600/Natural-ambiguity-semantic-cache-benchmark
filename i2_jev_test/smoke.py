"""Smoke test: run an arm's checker on 3 facet pairs and 3 paraphrases (no outputs written)."""
import sys
arm = sys.argv[1]
src = open("./i2_jev_test/run_checkers.py").read().split("rng = random.Random(0)")[0]
sys.argv = ["x", arm]
exec(src)
print(arm, "facet p:", fn(items[:3]), "para p:", fn(items[-3:]))
