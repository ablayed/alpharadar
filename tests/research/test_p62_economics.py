"""Paper cost attribution regression tests."""
from decimal import Decimal
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.research.p61.ledger import Balance
from src.research.p62.economics import economic_report

D = Decimal
Q = D("0.001")
BUY = ("buy", Q, D("1000.5"), D("0.0010005"), D("998"), D("1000"))
SELL = ("sell", Q, D("1099.45"), D("0.00109945"), D("1100"), D("1102"))


class EconomicsTests(unittest.TestCase):
    def test_open_mark_and_closed_fifo_reconcile_exactly(self):
        with patch("src.research.p62.economics._journal_fills", return_value=[BUY]):
            account = {"balance": Balance(D("998.9984995"), Q)}
            mark = SimpleNamespace(bid=D("1100"))
            report = economic_report(None, account, mark)
            self.assertEqual(report["realised_pnl_net"], D(0))
            self.assertEqual(report["unrealised_pnl_after_modeled_exit"], D("0.09685005"))
            self.assertEqual(report["net_liquidation_equity"], D("1000.09685005"))
            self.assertEqual(report["observed_half_spread_cost"], D("0.001"))
            self.assertEqual(report["modeled_slippage_and_rounding"], D("0.0005"))
            self.assertIsNone(economic_report(None, account, None)["net_liquidation_equity"])
        with patch("src.research.p62.economics._journal_fills", return_value=[BUY, SELL]):
            account = {"balance": Balance(D("1000.09685005"))}
            report = economic_report(None, account, mark)
            self.assertEqual(report["realised_pnl_net"], D("0.09685005"))
            self.assertEqual(report["unrealised_pnl_after_modeled_exit"], D(0))
            self.assertIsNone(report["abstention_opportunity_cost"])

    def test_different_ledger_balance_fails_closed(self):
        with patch("src.research.p62.economics._journal_fills", return_value=[BUY]):
            with self.assertRaisesRegex(ValueError, "cash and position"):
                economic_report(None, {"balance": Balance(D("1000"), Q)}, None)
