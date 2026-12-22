import random
import time
import unittest

import entrenado as T
import predicciones as PR
from test_pred_ia import CFG, OPS, libro, lista, opinar_fijo

H = 3_600_000
DIA = 24 * H


def velas_15m(n_dias=7, ahora=None, drift=0.0, vol=0.004, semilla=3, precio=100.0):
    r = random.Random(semilla)
    ahora = ahora or int(time.time() * 1000)
    t0 = ahora - n_dias * DIA
    out, p = [], precio
    for i in range(n_dias * 96):
        p *= 1 + drift + r.gauss(0, vol)
        out.append({"t": t0 + i * 15 * 60_000, "c": p})
    return out


class Simulacion(unittest.TestCase):
    def test_precio_muy_por_encima_del_objetivo_da_casi_1(self):
        ahora = 10 * DIA
        v = velas_15m(7, ahora, precio=100.0)
        mk = {"tipo": "sobre", "K": 50.0, "vence": ahora + 6 * H, "sub": "BTC"}
        self.assertGreater(T.prob_empirica(mk, v, ahora), 0.99)

    def test_objetivo_arriba_da_casi_0(self):
        ahora = 10 * DIA
        v = velas_15m(7, ahora, precio=100.0)
        mk = {"tipo": "sobre", "K": 500.0, "vence": ahora + 6 * H, "sub": "BTC"}
        self.assertLess(T.prob_empirica(mk, v, ahora), 0.01)

    def test_sin_historia_suficiente_no_simula(self):
        self.assertIsNone(T.prob_empirica({"tipo": "sobre", "K": 1.0, "vence": 10 * DIA + H, "sub": "X"}, [], 10 * DIA))
        self.assertIsNone(T.simular_finales(100.0, [0.01] * 10, 5.0))

    def test_horizonte_largo_no_simula(self):
        self.assertIsNone(T.simular_finales(100.0, [0.01, -0.01] * 40, 60.0))

    def test_pm_para_modelo_respeta_la_fuente(self):
        self.assertEqual(T.pm_para_modelo({"fuente": "lognormal"}, 0.4, 0.6), 0.4)
        self.assertEqual(T.pm_para_modelo({"fuente": "simulacion"}, 0.4, 0.6), 0.6)
        self.assertIsNone(T.pm_para_modelo({"fuente": "simulacion"}, 0.4, None))

    def test_entrenar_elige_simulacion_si_acierta_mas(self):
        datos = []
        for i in range(120):
            verdad = 0.2 + 0.6 * ((i * 37) % 100) / 100
            y = 1.0 if (i * 7) % 10 < verdad * 10 else 0.0
            datos.append({"p": 0.5, "pm": 0.5, "pb": verdad, "h": 5.0, "y": y, "t": i * H, "o": "tuyo"})
        m = T.entrenar(datos)
        self.assertEqual(m["fuente"], "simulacion")
        self.assertLess(m["tm_brier_simulacion"], m["tm_brier_lognormal"])


class Riesgo(unittest.TestCase):
    def test_tope_de_compras_diarias_frena_la_ia(self):
        hoy = int(time.time() * 1000)
        decs = [{"accion": "comprar", "ts": hoy, "y": None} for _ in range(6)]
        nuevas, notas, _ = PR.proponer(CFG, lista(), [], [], 50, opinar_fijo(OPS), libro(0.42), aprender={"reg": {"decisiones": decs}})
        self.assertEqual(nuevas, [])
        self.assertTrue(any("compras hoy" in n for n in notas))

    def test_perdida_del_dia_frena_la_ia(self):
        hoy = int(time.time() * 1000)
        decs = [{"accion": "comprar", "ts": hoy, "y": 0.0} for _ in range(2)]
        nuevas, notas, _ = PR.proponer(CFG, lista(), [], [], 50, opinar_fijo(OPS), libro(0.42), aprender={"reg": {"decisiones": decs}})
        self.assertEqual(nuevas, [])
        self.assertTrue(any("perdidos hoy" in n for n in notas))


class Comision(unittest.TestCase):
    def test_entre_dos_mercados_buenos_gana_el_que_no_cobra_comision(self):
        base = lista()
        cero = [dict(m, comision_doble=False) for m in base]
        cobra = [dict(m, comision_doble=True) for m in base]
        # Mismo mercado con comisión: pide más ventaja, así que no debe ser la única opción aceptada.
        nuevas_cero, _, _ = PR.proponer(CFG, cero, [], [], 50, opinar_fijo(OPS), libro(0.42), aprender=None)
        nuevas_cobra, _, _ = PR.proponer(CFG, cobra, [], [], 50, opinar_fijo(OPS), libro(0.42), aprender=None)
        self.assertGreaterEqual(len(nuevas_cero), len(nuevas_cobra))


class SaldoAdaptado(unittest.TestCase):
    def test_monto_es_el_porcentaje_del_libre(self):
        nuevas, _, _ = PR.proponer(dict(CFG, pred_pct_libre=20, pred_monto=11), lista(), [], [], 50, opinar_fijo(OPS), libro(0.42), aprender=None)
        self.assertEqual(nuevas[0]["unidades"], 24)   # 10 USDC / 0.42

    def test_con_poco_saldo_compra_menos(self):
        nuevas, _, _ = PR.proponer(dict(CFG, pred_pct_libre=20, pred_monto=11), lista(), [], [], 10, opinar_fijo(OPS), libro(0.42), aprender=None)
        self.assertEqual(nuevas[0]["unidades"], 5)    # 2 USDC / 0.42, redondeado a unidades enteras

    def test_menos_de_1_usdc_no_compra(self):
        nuevas, notas, _ = PR.proponer(dict(CFG, pred_pct_libre=20), lista(), [], [], 0.8, opinar_fijo(OPS), libro(0.42), aprender=None)
        self.assertEqual(nuevas, [])
        self.assertTrue(any("mínimo ~1 USDC" in n for n in notas))


if __name__ == "__main__":
    unittest.main()
