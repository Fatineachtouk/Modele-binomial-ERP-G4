from odoo.tests.common import TransactionCase, tagged
from odoo.exceptions import ValidationError, UserError

@tagged('post_install', '-at_install')
class TestOptionBinomial(TransactionCase):

    def setUp(self):
        super().setUp()
        self.Option = self.env['cours.option']

    def test_01_call_europeen_convergence(self):
        """Vérifie que pour N=100 le Call européen est très proche de Black-Scholes"""
        opt = self.Option.create({
            'name': 'TEST-CALL-S4',
            'option_type': 'call',
            'style_option': 'europeenne',
            'S0': 100.0,
            'K': 100.0,
            'T': 1.0,
            'r': 0.05,
            'sigma': 0.20,
            'nb_pas': 100,
        })
        # Prix théorique BS = 10.4506, CRR N=100 = 10.4306
        self.assertAlmostEqual(opt.prix_bs, 10.45, places=2)
        self.assertAlmostEqual(opt.prix_binomial, 10.43, places=2)
        self.assertLessEqual(opt.ecart, 0.05)

    def test_02_put_americain_superieur_ou_egal_europeen(self):
        """Vérifie la propriété financière : Put Américain >= Put Européen"""
        opt_eur = self.Option.create({
            'name': 'PUT-EUR',
            'option_type': 'put',
            'style_option': 'europeenne',
            'S0': 100.0,
            'K': 100.0,
            'T': 1.0,
            'r': 0.05,
            'sigma': 0.20,
            'nb_pas': 100,
        })
        opt_am = self.Option.create({
            'name': 'PUT-AM',
            'option_type': 'put',
            'style_option': 'americaine',
            'S0': 100.0,
            'K': 100.0,
            'T': 1.0,
            'r': 0.05,
            'sigma': 0.20,
            'nb_pas': 100,
        })
        self.assertGreaterEqual(opt_am.prix_binomial, opt_eur.prix_binomial)

    def test_03_recalcul_automatique_changement_n(self):
        """Vérifie que @api.depends recalcule bien quand on modifie N"""
        opt = self.Option.create({
            'name': 'TEST-RECALCUL',
            'option_type': 'call',
            'style_option': 'europeenne',
            'S0': 100.0,
            'K': 100.0,
            'T': 1.0,
            'r': 0.05,
            'sigma': 0.20,
            'nb_pas': 10,
        })
        prix_n10 = opt.prix_binomial
        opt.write({'nb_pas': 500})
        self.assertNotEqual(opt.prix_binomial, prix_n10)

    def test_04_wizard_generation_lignes(self):
        """Vérifie que le Wizard crée bien les lignes de convergence"""
        opt = self.Option.create({
            'name': 'TEST-WIZARD',
            'option_type': 'call',
            'style_option': 'europeenne',
            'S0': 100.0,
            'K': 100.0,
            'T': 1.0,
            'r': 0.05,
            'sigma': 0.20,
            'nb_pas': 100,
        })
        wiz = self.env['cours.option.convergence.wizard'].create({
            'option_id': opt.id,
            'n_liste': '10,50,100',
        })
        wiz.action_calculer()
        self.assertEqual(len(opt.convergence_ids), 3)