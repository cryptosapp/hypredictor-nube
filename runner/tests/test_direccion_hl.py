"""Una dirección mal formada no debe tumbar el ciclo: se busca la cuenta con la clave de la API wallet."""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import exchanges as E

BUENA = "0x" + "a" * 40


class Direccion(unittest.TestCase):
    def cuenta(self, pegada, rol_firmante):
        x = E.CcxtExchange("hyperliquid", "USDC", pegada, "0x" + "1" * 64)
        pedidas = []

        def info(c):
            pedidas.append(c["user"])
            return rol_firmante
        with mock.patch.object(x, "_info_hl", info), mock.patch.object(x.ex, "eth_get_address_from_private_key", lambda k: "0x" + "b" * 40):
            x.cuenta()
        return x, pedidas

    def test_mal_formada_usa_la_cuenta_de_la_api_wallet(self):
        x, pedidas = self.cuenta("0x1234", {"role": "agent", "data": {"user": BUENA}})
        self.assertEqual(x.ex.walletAddress, BUENA)
        self.assertNotIn("0x1234", pedidas)
        self.assertIn("no es válida", x.aviso_cuenta)

    def test_mal_formada_sin_cuenta_lo_explica(self):
        x, _ = self.cuenta("0x1234", {"role": "missing"})
        self.assertIn("Cambiar claves", x.aviso_cuenta)
        with self.assertRaises(E.ErrorExchange) as c:
            x.saldos()
        self.assertIn("no es válida", str(c.exception))

    def test_claves_al_reves_o_con_comillas(self):
        clave = "0x" + "1" * 64
        self.assertEqual(E._ordenar_claves(clave, BUENA), (BUENA, clave))
        self.assertEqual(E._ordenar_claves(f' "{BUENA[2:]}" ', clave + "\n"), (BUENA, clave))
        self.assertEqual(E._ordenar_claves(BUENA, clave), (BUENA, clave))

    def test_clave_rota_se_explica_sin_revelarla(self):
        x = E.CcxtExchange("hyperliquid", "USDC", "0x1234", "secreto-raro")
        x.cuenta()
        self.assertIn("12 caracteres y algunos no son válidos", x.aviso_cuenta)
        self.assertNotIn("secreto", x.aviso_cuenta)

    def test_valida_no_se_toca(self):
        x, _ = self.cuenta(BUENA, {"role": "user"})
        self.assertEqual(x.ex.walletAddress, BUENA)


if __name__ == "__main__":
    unittest.main()
