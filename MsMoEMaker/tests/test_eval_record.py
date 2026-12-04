"""The sidecar's verdict vocabulary, and the typo guard on it.

A verdict outside the vocabulary used to be counted into a brand-new bucket
that the MEASURED denominator never sees - so a misspelled `unmeasurable`
quietly vanished from the score. The C# 0/10 incident is the family history:
a number that looks measured while the denominator silently narrowed.
"""
from pathlib import Path

import pytest

from ms_moe_maker.eval import record as rec


class TestTheVerdictVocabulary:

    def test_an_unknown_verdict_is_refused_not_bucketed(self, tmp_path):
        sc = rec.EvalSidecar(Path(tmp_path), "x")
        with pytest.raises(ValueError, match="not in the sidecar vocabulary"):
            sc.record(item_id="a", verdict="unmeasureable")
        assert not (Path(tmp_path) / "eval-x.jsonl").exists(), (
            "a refused record must leave nothing behind - the file would "
            "hold a header with no records and read as an eval that ran")

    def test_every_published_verdict_is_accepted(self, tmp_path):
        sc = rec.EvalSidecar(Path(tmp_path), "x")
        with sc:
            for v in rec.VERDICTS:
                sc.record(item_id=v, verdict=v)
        assert sum(sc.counts.values()) == len(rec.VERDICTS)
        assert sc.counts[rec.UNMEASURABLE] == 1

    def test_the_score_denominator_stays_measured(self, tmp_path):
        sc = rec.EvalSidecar(Path(tmp_path), "x")
        with sc:
            sc.record(item_id="ok", verdict=rec.PASS)
            sc.record(item_id="bad", verdict=rec.FAIL)
            sc.record(item_id="?", verdict=rec.UNMEASURABLE)
        assert rec.score(sc.counts) == 0.5, (
            "unmeasurable must not count against the model - that is the "
            "C# 0/10 lesson, restated as arithmetic")

        sc2 = rec.EvalSidecar(Path(tmp_path), "y")
        with sc2:
            sc2.record(item_id="?", verdict=rec.UNMEASURABLE)
        assert rec.score(sc2.counts) is None, (
            "nothing measured is not a zero - it is no score at all")
