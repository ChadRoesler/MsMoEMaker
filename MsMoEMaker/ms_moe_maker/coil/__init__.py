"""The coiler - the closed search loop that tightens a MsMoE build.

`ms-moe-maker coil recipe.yaml` winds the screw: build, measure, judge,
nudge, repeat - each turn a new stamped recipe under coils/, each decision
written into coils/coil.json. Quality mode climbs router steps then the mix
toward a target enrichment; size mode walks expert_ffn_width down while
routing holds the floor.
"""

from .engine import (COIL_SCHEMA, LADDER, decide, judge, next_nudge,
                     run_coil)

__all__ = ["COIL_SCHEMA", "LADDER", "decide", "judge", "next_nudge",
           "run_coil"]
