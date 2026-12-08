import asyncio
import io
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import typer

import hummingbot.cli.password as pw
from hummingbot.cli.password import resolve_password


class PasswordResolveTest(unittest.TestCase):
    def test_env_var(self):
        with patch.dict("os.environ", {"HBOT_PASSWORD": "secret"}, clear=True):
            self.assertEqual(resolve_password(password_stdin=False), "secret")

    def test_config_password_fallback(self):
        with patch.dict("os.environ", {"CONFIG_PASSWORD": "legacy"}, clear=True):
            self.assertEqual(resolve_password(password_stdin=False), "legacy")

    def test_stdin(self):
        with patch.dict("os.environ", {}, clear=True), \
                patch.object(sys, "stdin", io.StringIO("frompipe\n")):
            self.assertEqual(resolve_password(password_stdin=True), "frompipe")

    def test_stdin_empty_fails(self):
        with patch.dict("os.environ", {}, clear=True), \
                patch.object(sys, "stdin", io.StringIO("\n")):
            with self.assertRaises(typer.Exit):
                resolve_password(password_stdin=True)

    def test_no_source_non_tty_fails(self):
        # StringIO.isatty() is False, so with no stdin flag and no env we must fail (not hang).
        with patch.dict("os.environ", {}, clear=True), \
                patch.object(sys, "stdin", io.StringIO("")):
            with self.assertRaises(typer.Exit):
                resolve_password(password_stdin=False)

    def test_hidden_prompt_used_for_tty(self):
        with patch.dict("os.environ", {}, clear=True), \
                patch.object(sys.stdin, "isatty", return_value=True), \
                patch("hummingbot.cli.password.getpass.getpass", return_value="typed"):
            self.assertEqual(resolve_password(password_stdin=False), "typed")

    def test_empty_prompted_password_fails(self):
        with patch.dict("os.environ", {}, clear=True), \
                patch.object(sys.stdin, "isatty", return_value=True), \
                patch("hummingbot.cli.password.getpass.getpass", return_value=""):
            with self.assertRaises(typer.Exit) as ctx:
                resolve_password(password_stdin=False)
        self.assertEqual(ctx.exception.exit_code, 4)  # CONFIG_ERROR

    def test_confirm_mismatch_fails(self):
        with patch.dict("os.environ", {}, clear=True), \
                patch.object(sys.stdin, "isatty", return_value=True), \
                patch("hummingbot.cli.password.getpass.getpass", side_effect=["first", "second"]):
            with self.assertRaises(typer.Exit) as ctx:
                resolve_password(password_stdin=False, confirm=True)
        self.assertEqual(ctx.exception.exit_code, 4)  # CONFIG_ERROR

    def test_confirm_match_succeeds(self):
        with patch.dict("os.environ", {}, clear=True), \
                patch.object(sys.stdin, "isatty", return_value=True), \
                patch("hummingbot.cli.password.getpass.getpass", side_effect=["same", "same"]):
            self.assertEqual(resolve_password(password_stdin=False, confirm=True), "same")


class LoginFirstRunTest(unittest.TestCase):
    """`login` must initialize the keystore on a brand-new install (the first password provided becomes
    the keystore password) instead of tripping over the missing .password_verification file."""

    def _run_login(self, new_password_required: bool):
        with patch.object(pw, "resolve_password", return_value="pw"), \
                patch("hummingbot.client.config.config_helpers.load_client_config_map_from_file", return_value={}), \
                patch("hummingbot.client.config.config_crypt.ETHKeyFileSecretManger", return_value=MagicMock()), \
                patch("hummingbot.client.config.config_crypt.store_password_verification") as store, \
                patch("hummingbot.client.config.security.Security") as security:
            security.new_password_required.return_value = new_password_required
            security.login.return_value = True
            pw.login()
            return store, security

    def test_first_run_initializes_keystore(self):
        store, security = self._run_login(new_password_required=True)
        store.assert_called_once()       # the keystore is created from the first password
        security.login.assert_called_once()

    def test_existing_keystore_not_reinitialized(self):
        store, security = self._run_login(new_password_required=False)
        store.assert_not_called()        # an existing keystore is never overwritten
        security.login.assert_called_once()

    def test_unlock_keystore_bad_password_fails_config_error(self):
        with patch("hummingbot.client.config.config_crypt.ETHKeyFileSecretManger", return_value=MagicMock()), \
                patch("hummingbot.client.config.config_crypt.store_password_verification") as store, \
                patch("hummingbot.client.config.security.Security") as security:
            security.new_password_required.return_value = False
            security.login.return_value = False
            with self.assertRaises(typer.Exit) as ctx:
                pw.unlock_keystore("wrong")
            store.assert_not_called()
        self.assertEqual(ctx.exception.exit_code, 4)  # CONFIG_ERROR

    def test_unlock_keystore_first_run(self):
        # unlock_keystore() is the first-run-safe path login() delegates to; verify it inits the keystore.
        with patch("hummingbot.client.config.config_crypt.ETHKeyFileSecretManger", return_value=MagicMock()), \
                patch("hummingbot.client.config.config_crypt.store_password_verification") as store, \
                patch("hummingbot.client.config.security.Security") as security:
            security.new_password_required.return_value = True
            security.login.return_value = True
            pw.unlock_keystore("pw")
            store.assert_called_once()
            security.login.assert_called_once()


class SecurityDecryptUnknownConnectorTest(unittest.TestCase):
    """Pruned connector configs (e.g. legacy okx.yml) must be skipped instead of crashing login."""

    def setUp(self) -> None:
        from hummingbot.client.config import config_crypt, config_helpers, security

        self._tmpdir = TemporaryDirectory()
        self._orig_pw_path = config_crypt.PASSWORD_VERIFICATION_PATH
        self._orig_sec_pw_path = security.PASSWORD_VERIFICATION_PATH
        self._orig_conn_dir = config_helpers.CONNECTORS_CONF_DIR_PATH

        conf_dir = Path(self._tmpdir.name) / "conf"
        conn_dir = conf_dir / "connectors"
        conn_dir.mkdir(parents=True, exist_ok=True)
        config_crypt.PASSWORD_VERIFICATION_PATH = conf_dir / ".password_verification"
        security.PASSWORD_VERIFICATION_PATH = config_crypt.PASSWORD_VERIFICATION_PATH
        config_helpers.CONNECTORS_CONF_DIR_PATH = conn_dir
        self._conn_dir = conn_dir

    def tearDown(self) -> None:
        from hummingbot.client.config import config_crypt, config_helpers, security
        from hummingbot.client.config.security import Security
        from hummingbot.client.settings import AllConnectorSettings

        config_crypt.PASSWORD_VERIFICATION_PATH = self._orig_pw_path
        security.PASSWORD_VERIFICATION_PATH = self._orig_sec_pw_path
        config_helpers.CONNECTORS_CONF_DIR_PATH = self._orig_conn_dir
        Security.secrets_manager = None
        Security._secure_configs = {}
        Security._decryption_done = asyncio.Event()
        AllConnectorSettings.reset_connector_config_keys("okx_perpetual")
        self._tmpdir.cleanup()

    def test_login_skips_unknown_connector_yml(self):
        from hummingbot.client.config.config_crypt import ETHKeyFileSecretManger, store_password_verification
        from hummingbot.client.config.config_helpers import (
            ClientConfigAdapter,
            get_connector_config_yml_path,
            save_to_yml,
        )
        from hummingbot.client.config.security import Security
        from hummingbot.client.settings import AllConnectorSettings

        secrets_manager = ETHKeyFileSecretManger("test-pw")
        store_password_verification(secrets_manager)
        Security.secrets_manager = secrets_manager

        # Valid connector config alongside a legacy/pruned connector config (e.g., okx.yml).
        AllConnectorSettings.reset_connector_config_keys("okx_perpetual")
        okx_perp_cfg = ClientConfigAdapter(AllConnectorSettings.get_connector_config_keys("okx_perpetual"))
        okx_perp_cfg.okx_perpetual_api_key = "k1"
        okx_perp_cfg.okx_perpetual_secret_key = "s1"
        okx_perp_cfg.okx_perpetual_passphrase = "p1"
        save_to_yml(get_connector_config_yml_path("okx_perpetual"), okx_perp_cfg)

        (self._conn_dir / "okx.yml").write_text("connector: okx\n", encoding="utf-8")

        Security.secrets_manager = None
        self.assertTrue(Security.login(secrets_manager))
        self.assertTrue(Security.is_decryption_done())
        self.assertIsNone(Security.decrypted_value("okx"))
        self.assertEqual(Security.api_keys("okx_perpetual")["okx_perpetual_api_key"], "k1")


if __name__ == "__main__":
    unittest.main()
