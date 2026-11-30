import unittest

from repetition_phase_trace import first_long_cycle
from repetition_phase_rewind import ledger
from repetition_late_replay import cycle_landmarks


class RewindLandmarkTests(unittest.TestCase):
    def test_one_cycle_and_onset_preserve_the_phase_of_first_confirmation(self):
        motif = list(range(20, 33))
        prefix = [101, 102, 103, 104]
        trace = prefix + motif * 12
        end = first_long_cycle(trace)
        annotation = cycle_landmarks(trace, end)
        frozen = trace[:end]
        item = {"completion_prefix": frozen, "prefix_tokens": end, "motif": annotation["motif"]}
        cuts = ledger(item)
        span = frozen[cuts["aligned"]:]
        self.assertGreater(cuts["aligned"], len(prefix))
        self.assertEqual(cuts["one_cycle"], end - len(motif))
        self.assertEqual(span, item["motif"] * (len(span) // len(motif)))
        self.assertEqual(frozen[cuts["one_cycle"]:], item["motif"])

    def test_a_nonconfirming_prefix_cannot_be_a_donor(self):
        trace = list(range(16)) * 4
        with self.assertRaises(ValueError):
            ledger({"completion_prefix": trace, "prefix_tokens": len(trace), "motif": trace[:16]})
