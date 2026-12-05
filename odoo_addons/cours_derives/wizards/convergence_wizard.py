from odoo import fields, models
from odoo.exceptions import UserError

class ConvergenceWizard(models.TransientModel):
    _name = "cours.option.convergence.wizard"
    _description = "Assistant de convergence CRR"

    option_id = fields.Many2one("cours.option", required=True)
    n_liste = fields.Char(
        string="Valeurs de N (séparées par des virgules)",
        default="1,2,5,10,50,100,200,500",
        required=True
    )

    def action_calculer(self):
        self.ensure_one()
        opt = self.option_id

        try:
            n_list = sorted({int(x) for x in self.n_liste.split(",") if x.strip()})
        except ValueError:
            raise UserError("La liste de N doit contenir seulement des entiers.")

        if not n_list or n_list[0] < 1 or n_list[-1] > 2000:
            raise UserError("Chaque N doit être compris entre 1 et 2000.")

        if opt.S0 <= 0 or opt.K <= 0 or opt.T <= 0 or opt.sigma <= 0:
            raise UserError("Paramètres invalides (S0, K, T, sigma doivent être > 0).")

        # Effacer les anciennes lignes pour recalculer
        opt.convergence_ids.unlink()

        is_am = (opt.style_option == "americaine")
        bs = opt._bs_price(opt.S0, opt.K, opt.T, opt.r, opt.sigma, opt.option_type)

        lignes = []
        for n in n_list:
            prix_bin = opt._crr_price(opt.S0, opt.K, opt.T, opt.r, opt.sigma, n, opt.option_type, is_am)
            lignes.append({
                "option_id": opt.id,
                "n_pas": n,
                "prix_binomial": prix_bin,
                "prix_bs": bs,
                "erreur": prix_bin - bs,
            })

        self.env["cours.option.convergence"].create(lignes)
        return {"type": "ir.actions.act_window_close"}