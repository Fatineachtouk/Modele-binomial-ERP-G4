from odoo.tests.common import TransactionCase, tagged
from odoo.exceptions import UserError

from unittest.mock import patch

from ..models import ia_inference, pricing_pure


@tagged("post_install", "-at_install")
class TestS6Yasmine(TransactionCase):

    def setUp(self):

        super().setUp()

        self.option = self.env["cours.option"].create({
            "name": "Test S6",
            "option_type": "put",
            "style_option": "americaine",
            "S0": 100,
            "K": 100,
            "T": 1,
            "r": 0.05,
            "sigma": 0.2,
            "nb_pas": 500,
        })

    def test_prefill_sweep(self):

        action = self.option.action_open_sweep()

        wizard = self.env[
            "cours.option.sweep.wizard"
        ].with_context(action["context"]).create({})

        self.assertEqual(wizard.spot, 100)
        self.assertEqual(wizard.strike, 100)
        self.assertTrue(wizard.american)

    def test_prefill_ia(self):

        action = self.option.action_open_ia()

        wizard = self.env[
            "cours.option.ia.wizard"
        ].with_context(action["context"]).create({})

        self.assertEqual(wizard.n_steps, 500)

    def test_api_depends(self):

        old = self.option.prix_binomial

        self.option.write({"sigma": 0.4})

        self.assertNotEqual(old, self.option.prix_binomial)

        expected = pricing_pure.black_scholes(
            100, 100, 1, 0.05, 0.4, "put"
        )

        self.assertAlmostEqual(
            self.option.prix_bs,
            expected,
            places=4
        )

    def test_sweep(self):

        wizard = self.env["cours.option.sweep.wizard"].create({
            "n_list": "10,50,100"
        })

        wizard.action_sweep()

        self.assertEqual(len(wizard.line_ids), 3)

        self.assertEqual(
            wizard.action_show_graph()["view_mode"],
            "graph,tree"
        )

        wizard.action_reset()

        self.assertFalse(wizard.line_ids)

    def test_invalid_n(self):

        wizard = self.env["cours.option.sweep.wizard"].create({
            "n_list": "0,10"
        })

        with self.assertRaises(UserError):

            wizard.action_sweep()

    def test_ia_prediction(self):

        wizard = self.env["cours.option.ia.wizard"].create({
            "n_steps": 100
        })

        with patch.object(
            ia_inference,
            "predict_price",
            return_value=6.2
        ):

            wizard.action_compute_ia()

        self.assertTrue(wizard.ia_available)

        self.assertAlmostEqual(
            wizard.price_ia,
            6.2,
            places=4
        )

        wizard.action_reset()

        self.assertFalse(wizard.ia_available)
        self.assertEqual(wizard.price_tree, 0)

    def test_missing_model(self):

        wizard = self.env["cours.option.ia.wizard"].create({
            "n_steps": 20
        })

        with patch.object(
            ia_inference,
            "predict_price",
            side_effect=FileNotFoundError
        ):

            wizard.action_compute_ia()

        self.assertFalse(wizard.ia_available)
        self.assertGreater(wizard.price_tree, 0)
        self.assertGreater(wizard.price_bs, 0)
