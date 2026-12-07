from datetime import UTC, datetime, timedelta
import unittest

from src.research.p62.catalyst_timing import Journal, Revision


class ForwardClockTests(unittest.TestCase):
    base = datetime(2027, 1, 1, tzinfo=UTC)

    def t(self, minute):
        return self.base + timedelta(minutes=minute)

    def setUp(self):
        self.j = Journal(timedelta(minutes=10))

    def poll(self, source, received, rows):
        return self.j.poll(
            source, received, rows, scope="synthetic complete scope", scope_complete=rows is not None
        )

    def row(self, revision="1", state="planned", digest="a", **kw):
        return Revision("event-A", revision, state, digest * 64, **kw)

    def test_publication_is_not_receipt(self):
        row = self.row(publication=self.t(1))
        self.poll("a", self.t(2), ())
        self.poll("a", self.t(5), (row,))
        self.assertEqual(self.j.as_of(self.t(4)), ())
        obs, = self.j.as_of(self.t(5))
        self.assertEqual(obs.first_receipt, self.t(5))
        self.assertEqual(obs.row.publication, self.t(1))
        self.assertEqual(obs.prior_revision_absence_receipt, self.t(2))
        self.assertFalse(obs.onset_uncertain)

    def test_outage_does_not_count_as_successful_absence(self):
        self.poll("a", self.t(2), ())
        self.poll("a", self.t(3), None)
        self.poll("a", self.t(4), (self.row(),))
        obs, = self.j.as_of(self.t(4))
        self.assertEqual(obs.prior_revision_absence_receipt, self.t(2))
        self.assertTrue(obs.onset_uncertain)

    def test_missed_polls_widen_uncertainty(self):
        self.poll("a", self.t(2), ())
        self.poll("a", self.t(13), (self.row(),))
        self.assertTrue(self.j.as_of(self.t(13))[0].onset_uncertain)

    def test_repeat_is_idempotent(self):
        row = self.row()
        self.poll("a", self.t(1), (row,))
        self.poll("a", self.t(2), (row, row))
        obs, = self.j.as_of(self.t(2))
        self.assertEqual(obs.first_receipt, self.t(1))
        self.assertEqual(len(self.j.repeats), 1)
        self.assertIsNone(obs.prior_revision_absence_receipt)
        self.assertTrue(obs.onset_uncertain)

    def test_confirmed_amendment_keeps_identity_without_leakage(self):
        self.poll("a", self.t(1), (self.row(),))
        self.poll("a", self.t(2), (self.row("2", "confirmed", "b"),))
        self.assertEqual([x.row.state for x in self.j.as_of(self.t(1))], ["planned"])
        past, new = self.j.as_of(self.t(2))
        self.assertEqual(new.row.state, "confirmed")
        self.assertEqual(past.group, new.group)
        self.assertEqual(new.prior_revision_absence_receipt, self.t(1))
        self.assertEqual(past.first_receipt, self.t(1))

    def test_cross_source_requires_reviewed_link(self):
        with self.assertRaises(ValueError):
            self.row(common_event="same")
        self.poll("a", self.t(1), (self.row(),))
        self.poll("b", self.t(2), (self.row(),))
        self.assertEqual(len({x.group for x in self.j.as_of(self.t(2))}), 2)
        vetted = self.row("2", "confirmed", "b", common_event="same", linkage_evidence="fixture ID")
        self.poll("a", self.t(3), (vetted,))
        self.poll("b", self.t(4), (vetted,))
        self.assertEqual(len({x.group for x in self.j.as_of(self.t(4))
                              if x.row.revision == "2"}), 1)

    def test_clock_regression_and_naive_rejected(self):
        self.poll("a", self.t(5), ())
        with self.assertRaises(ValueError):
            self.poll("a", self.t(4), ())
        with self.assertRaises(ValueError):
            self.poll("a", self.t(6).replace(tzinfo=None), ())
        self.assertEqual(self.j.last_receipt, self.t(5))

    def test_same_revision_changed_payload_quarantines_as_of(self):
        self.poll("a", self.t(2), (self.row(),))
        self.assertFalse(self.poll("a", self.t(3), (self.row(digest="b"),)))
        self.assertEqual(len(self.j.as_of(self.t(2))), 1)
        self.assertFalse(self.j.as_of(self.t(3)))
        self.assertFalse(self.poll("a", self.t(4), (self.row(),)))
        self.assertFalse(self.j.as_of(self.t(4)))

    def test_conflict_in_first_snapshot_is_not_counted(self):
        self.assertFalse(self.poll("a", self.t(2), (self.row(), self.row(digest="b"))))
        self.assertFalse(self.j.as_of(self.t(2)))
        self.assertFalse(self.j.success)


    def test_rolling_empty_snapshot_is_not_an_absence_witness(self):
        self.j.poll("a", self.t(1), (), scope="synthetic rolling feed")
        self.j.poll("a", self.t(2), (self.row(),), scope="synthetic rolling feed")
        obs, = self.j.as_of(self.t(2))
        self.assertEqual(obs.first_receipt, self.t(2))
        self.assertIsNone(obs.prior_revision_absence_receipt)
        self.assertTrue(obs.onset_uncertain)

    def test_completeness_does_not_transfer_between_scopes(self):
        self.j.poll("a", self.t(1), (), scope="A", scope_complete=True)
        self.j.poll("a", self.t(2), (self.row(),), scope="B", scope_complete=True)
        obs, = self.j.as_of(self.t(2))
        self.assertEqual(obs.scope, "B")
        self.assertIsNone(obs.prior_revision_absence_receipt)
        self.assertTrue(obs.onset_uncertain)

    def test_partial_response_preserves_old_witness_but_adds_uncertainty(self):
        self.poll("a", self.t(1), ())
        self.j.poll("a", self.t(2), (), scope="synthetic complete scope")
        self.poll("a", self.t(3), (self.row(),))
        obs, = self.j.as_of(self.t(3))
        self.assertEqual(obs.prior_revision_absence_receipt, self.t(1))
        self.assertTrue(obs.onset_uncertain)

    def test_partial_first_sighting_records_receipt_with_uncertain_onset(self):
        self.poll("a", self.t(1), ())
        self.j.poll("a", self.t(2), (self.row(),), scope="synthetic complete scope")
        self.poll("a", self.t(3), (self.row(),))
        obs, = self.j.as_of(self.t(3))
        self.assertEqual(obs.first_receipt, self.t(2))
        self.assertEqual(obs.prior_revision_absence_receipt, self.t(1))
        self.assertTrue(obs.onset_uncertain)

    def test_outage_cannot_claim_completeness(self):
        with self.assertRaises(ValueError):
            self.j.poll("a", self.t(1), None, scope="A", scope_complete=True)
        self.assertIsNone(self.j.last_receipt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
