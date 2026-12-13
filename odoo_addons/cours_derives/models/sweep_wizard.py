from odoo import fields, models
from odoo.exceptions import UserError

from . import pricing_pure


class CoursOptionSweepLine(models.TransientModel):
    _name = "cours.option.sweep.line"
    _description = "Ligne de balayage de N"
    _order = "n_steps"

    wizard_id = fields.Many2one("cours.option.sweep.wizard", ondelete="cascade")
    n_steps = fields.Integer("N")
    price = fields.Float("Prix arbre CRR", digits=(16, 5))
    error = fields.Float("Ecart avec Black-Scholes", digits=(16, 5))


class CoursOptionSweepWizard(models.TransientModel):
    _name = "cours.option.sweep.wizard"
    _description = "Balayage du nombre de pas N de l'arbre CRR"

    option_type = fields.Selection([("call", "Call"), ("put", "Put")], string="Type", default="put", required=True)
    american = fields.Boolean("Option americaine", default=False)
    spot = fields.Float("Prix du sous-jacent S0", default=100.0)
    strike = fields.Float("Strike K", default=100.0)
    maturity = fields.Float("Maturite T (annees)", default=1.0)
    rate = fields.Float("Taux sans risque r", default=0.05, digits=(16, 4))
    volatility = fields.Float("Volatilite sigma", default=0.2, digits=(16, 4))
    n_list = fields.Char("Liste de N (separes par des virgules)", default="10, 20, 50, 100, 200, 500")
    price_bs = fields.Float("Prix Black-Scholes europeen", digits=(16, 5), readonly=True)
    line_ids = fields.One2many("cours.option.sweep.line", "wizard_id", string="Convergence")

    def action_sweep(self):
        """Bouton : calcule le prix de l'arbre pour chaque N de la liste."""
        self.ensure_one()
        if self.spot <= 0 or self.strike <= 0 or self.maturity <= 0 or self.volatility <= 0:
            raise UserError("S0, K, T et sigma doivent etre strictement positifs.")
        try:
            ns = pricing_pure.parse_n_list(self.n_list)
            if max(ns) > 1000 or len(ns) > 20:
                raise ValueError("Au maximum 20 valeurs de N, chacune inferieure ou egale a 1000.")
            args = (self.spot, self.strike, self.maturity, self.rate, self.volatility)
            rows = pricing_pure.sweep_n(*args, self.option_type, self.american, ns)
            bs = pricing_pure.black_scholes(*args, self.option_type)
        except ValueError as exc:
            raise UserError(str(exc))
        self.line_ids.unlink()
        self.write({"price_bs": bs, "line_ids": [(0, 0, row) for row in rows]})
        return {
            "type": "ir.actions.act_window",
            "res_model": self._name,
            "res_id": self.id,
            "view_mode": "form",
            "target": "new",
        }
