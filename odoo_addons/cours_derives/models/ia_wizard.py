import time

from odoo import fields, models
from odoo.exceptions import UserError

from . import ia_inference, pricing_pure


class CoursOptionIAWizard(models.TransientModel):
    _name = "cours.option.ia.wizard"
    _description = "Prix d'une option : CRR, Black-Scholes et IA"

    option_type = fields.Selection(
        [("call", "Call"), ("put", "Put")],
        string="Type", default="put", required=True
    )

    spot = fields.Float("Prix du sous-jacent S0", default=100.0)
    strike = fields.Float("Strike K", default=100.0)
    maturity = fields.Float("Maturite T", default=1.0)
    rate = fields.Float("Taux sans risque r", default=0.05, digits=(16, 4))
    volatility = fields.Float("Volatilite sigma", default=0.2, digits=(16, 4))
    n_steps = fields.Integer("Nombre de pas N", default=300)

    price_tree = fields.Float("Prix CRR americain", digits=(16, 4), readonly=True)
    price_bs = fields.Float("Prix Black-Scholes", digits=(16, 4), readonly=True)
    price_ia = fields.Float("Prix IA", digits=(16, 4), readonly=True)
    gap_ia = fields.Float("Ecart IA - arbre", digits=(16, 4), readonly=True)
    time_tree_ms = fields.Float("Temps arbre (ms)", digits=(16, 3), readonly=True)
    time_ia_ms = fields.Float("Temps IA (ms)", digits=(16, 3), readonly=True)
    ia_available = fields.Boolean("Prediction IA disponible", readonly=True)
    message = fields.Text("Remarque", readonly=True)

    def action_compute_ia(self):
        self.ensure_one()

        if min(self.spot, self.strike, self.maturity, self.volatility) <= 0:
            raise UserError("S0, K, T et sigma doivent etre positifs.")

        if not 1 <= self.n_steps <= 1000:
            raise UserError("N doit etre compris entre 1 et 1000.")

        args = (
            self.spot, self.strike, self.maturity,
            self.rate, self.volatility
        )

        try:
            t0 = time.perf_counter()
            tree = pricing_pure.crr_tree(
                *args, self.n_steps, self.option_type, True
            )
            t1 = time.perf_counter()

            bs = pricing_pure.black_scholes(
                *args, self.option_type
            )

        except ValueError as exc:
            raise UserError(str(exc))

        values = {
            "price_tree": tree,
            "price_bs": bs,
            "time_tree_ms": (t1 - t0) * 1000,
            "price_ia": False,
            "gap_ia": False,
            "time_ia_ms": False,
            "ia_available": False
        }

        warnings = ia_inference.domain_warnings(*args)

        try:
            t2 = time.perf_counter()
            ia = ia_inference.predict_price(*args, self.option_type)
            t3 = time.perf_counter()

            values.update({
                "price_ia": ia,
                "gap_ia": ia - tree,
                "time_ia_ms": (t3 - t2) * 1000,
                "ia_available": True
            })

        except FileNotFoundError:
            warnings.append(
                "Modele IA indisponible. Integration du MLP en attente."
            )

        except (ValueError, OSError, KeyError, TypeError) as exc:
            raise UserError(str(exc))

        values["message"] = (
            "\n".join(warnings)
            if warnings
            else "Calcul termine avec succes."
        )

        self.write(values)

        return {
            "type": "ir.actions.act_window",
            "res_model": self._name,
            "res_id": self.id,
            "view_mode": "form",
            "target": "new"
        }
