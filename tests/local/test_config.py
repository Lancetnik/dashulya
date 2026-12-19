import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from dashulya.main.config import Settings, load_settings

BOT_TOKEN = "123456789:TEST_ONLY_NOT_A_REAL_BOT_TOKEN"


class TestSettings:
    @patch("dashulya.main.config.load_dotenv")
    def test_explicit_owner_author_ids_do_not_change_access_identity(
        self, mock_load_dotenv: MagicMock, subtests: pytest.Subtests
    ) -> None:
        env = {
            "BOT_TOKEN": BOT_TOKEN,
            "OPENAI_API_KEY": "test-key",  # pragma: allowlist secret -- Synthetic key.
            "OWNER_USER_ID": "42",
            "DATABASE_URL": "postgresql://localhost/dashulya",
        }
        with patch.dict(os.environ, env, clear=True):
            assert load_settings().owner_author_ids == ()
            os.environ["OWNER_AUTHOR_IDS"] = " -100200, 200, -100200 "
            settings = load_settings()
            assert settings.owner_author_ids == (-100200, 200)
            assert settings.owner_user_id == 42
            for invalid in ("@channel", "0", "200,invalid", "1.5"):
                os.environ["OWNER_AUTHOR_IDS"] = invalid
                with (
                    subtests.test(invalid=invalid),
                    pytest.raises(ValueError, match="OWNER_AUTHOR_IDS"),
                ):
                    load_settings()

    @patch("dashulya.main.config.load_dotenv")
    def test_database_configuration_and_secret_redaction(
        self, mock_load_dotenv: MagicMock
    ) -> None:
        env = {
            "BOT_TOKEN": BOT_TOKEN,
            "OPENAI_API_KEY": "test-key",  # pragma: allowlist secret -- Synthetic key.
            "OWNER_USER_ID": "42",
            "DATABASE_URL": "postgresql://test:test-only@localhost/dashulya",  # pragma: allowlist secret -- Synthetic database.
        }
        with patch.dict(os.environ, env, clear=True):
            settings = load_settings()
            assert settings.database_url == env["DATABASE_URL"]
            assert "test-only" not in repr(settings)
            for invalid in ("", "mysql://host/old", "not-a-url", "postgresql://host"):
                os.environ["DATABASE_URL"] = invalid
                with pytest.raises(ValueError, match="DATABASE_URL"):
                    load_settings()

    @patch("dashulya.main.config.load_dotenv")
    def test_missing_openai_key_has_actionable_error(
        self, mock_load_dotenv: MagicMock
    ) -> None:
        with (
            patch.dict(os.environ, {"BOT_TOKEN": BOT_TOKEN}, clear=True),
            pytest.raises(ValueError, match="Set OPENAI_API_KEY"),
        ):
            load_settings()

    @patch("dashulya.main.config.load_dotenv")
    def test_model_defaults_to_luna_and_can_be_overridden(
        self, mock_load_dotenv: MagicMock
    ) -> None:
        env = {
            "BOT_TOKEN": BOT_TOKEN,
            "OPENAI_API_KEY": " test-key ",
            "OWNER_USER_ID": "42",
            "DATABASE_URL": "postgresql://localhost/dashulya",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = load_settings()
            assert settings.openai_model == "gpt-6-luna"
            assert settings.openai_api_key == "test-key"  # pragma: allowlist secret
            assert settings.log_path == Path("var/logs/dashulya.log")
            os.environ["LOG_PATH"] = "custom/bot.log"
            assert load_settings().log_path == Path("custom/bot.log")
            os.environ["OPENAI_MODEL"] = "custom-model"
            assert load_settings().openai_model == "custom-model"
            os.environ["OPENAI_MODEL"] = " "
            assert load_settings().openai_model == "gpt-6-luna"
            assert settings.openai_decision_model == "gpt-6-luna"
            os.environ["OPENAI_DECISION_MODEL"] = " decision-model "
            assert load_settings().openai_decision_model == "decision-model"
            os.environ["OPENAI_DECISION_MODEL"] = " "
            assert load_settings().openai_decision_model == "gpt-6-luna"

    def test_settings_repr_hides_both_credentials(self) -> None:
        settings = Settings(
            bot_token=BOT_TOKEN,
            openai_api_key="test-secret",  # pragma: allowlist secret -- Fake credential.
            owner_user_id=42,
        )
        assert BOT_TOKEN not in repr(settings)
        assert "test-secret" not in repr(settings)

    @patch("dashulya.main.config.load_dotenv")
    def test_local_timezone_defaults_and_validation(
        self, mock_load_dotenv: MagicMock, subtests: pytest.Subtests
    ) -> None:
        env = {
            "BOT_TOKEN": BOT_TOKEN,
            "OPENAI_API_KEY": "test-key",  # pragma: allowlist secret -- Synthetic key.  # pragma: allowlist secret -- Fake credential.  # pragma: allowlist secret -- Fake credential.
            "OWNER_USER_ID": "42",
            "DATABASE_URL": "postgresql://localhost/dashulya",
        }
        with patch.dict(os.environ, env, clear=True):
            assert load_settings().bot_timezone == "Europe/Moscow"
            os.environ["BOT_TIMEZONE"] = " America/New_York "
            assert load_settings().bot_timezone == "America/New_York"
            os.environ["BOT_TIMEZONE"] = " "
            assert load_settings().bot_timezone == "Europe/Moscow"
            for value in ("Not/A_Timezone", "/Europe/Moscow"):
                with subtests.test(value=value):
                    os.environ["BOT_TIMEZONE"] = value
                    with pytest.raises(ValueError, match="BOT_TIMEZONE"):
                        load_settings()

    @patch("dashulya.main.config.load_dotenv")
    def test_owner_id_is_required_and_must_be_positive(
        self, mock_load_dotenv: MagicMock, subtests: pytest.Subtests
    ) -> None:
        env = {
            "BOT_TOKEN": BOT_TOKEN,
            "OPENAI_API_KEY": "test-key",  # pragma: allowlist secret -- Synthetic key.  # pragma: allowlist secret -- Fake credential.  # pragma: allowlist secret -- Fake credential.
        }
        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(ValueError, match="Set OWNER_USER_ID"):
                load_settings()
            for value in ("", " ", "0", "-42", "@owner", "42.0", "invalid"):
                with subtests.test(value=value):
                    os.environ["OWNER_USER_ID"] = value
                    with pytest.raises(ValueError, match="OWNER_USER_ID"):
                        load_settings()
            os.environ["DATABASE_URL"] = "postgresql://localhost/dashulya"
            os.environ["OWNER_USER_ID"] = " 1234567890123 "
            assert load_settings().owner_user_id == 1234567890123

    @patch("dashulya.main.config.load_dotenv")
    def test_keenable_key_is_optional_trimmed_and_hidden(
        self, mock_load_dotenv: MagicMock
    ) -> None:
        env = {
            "BOT_TOKEN": BOT_TOKEN,
            "OPENAI_API_KEY": "test-key",  # pragma: allowlist secret -- Synthetic key.
            "OWNER_USER_ID": "42",
            "DATABASE_URL": "postgresql://localhost/dashulya",
        }
        with patch.dict(os.environ, env, clear=True):
            assert load_settings().keenable_api_key == ""
            os.environ["KEENABLE_API_KEY"] = " keen-test "
            settings = load_settings()
            assert settings.keenable_api_key == "keen-test"  # pragma: allowlist secret
            assert "keen-test" not in repr(settings)
            os.environ["KEENABLE_API_KEY"] = " "
            assert load_settings().keenable_api_key == ""

    @patch("dashulya.main.config.load_dotenv")
    def test_image_generation_settings_default_to_disabled_and_validate_limits(
        self, mock_load_dotenv: MagicMock, subtests: pytest.Subtests
    ) -> None:
        env = {
            "BOT_TOKEN": BOT_TOKEN,
            "OPENAI_API_KEY": "test-key",  # pragma: allowlist secret -- Synthetic key.
            "OWNER_USER_ID": "42",
            "DATABASE_URL": "postgresql://localhost/dashulya",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = load_settings()
            assert settings.image_provider == "openai"
            assert settings.image_model == ""
            assert not settings.image_generation_enabled
            assert settings.image_user_daily_limit == 2
            assert settings.image_chat_daily_limit == 20
            os.environ["IMAGE_PROVIDER"] = " OpenAI "
            settings = load_settings()
            assert settings.image_provider == "openai"
            assert not settings.image_generation_enabled
            with (
                patch.dict(os.environ, {"IMAGE_PROVIDER": "unknown"}),
                pytest.raises(ValueError, match="IMAGE_PROVIDER"),
            ):
                load_settings()
            os.environ["IMAGE_MODEL"] = " gpt-image-2.6-flare "
            os.environ["IMAGE_USER_DAILY_LIMIT"] = " 3 "
            os.environ["IMAGE_CHAT_DAILY_LIMIT"] = "25"
            settings = load_settings()
            assert settings.image_model == "gpt-image-2.6-flare"
            assert settings.image_generation_enabled
            assert settings.image_user_daily_limit == 3
            assert settings.image_chat_daily_limit == 25
            for name in ("IMAGE_USER_DAILY_LIMIT", "IMAGE_CHAT_DAILY_LIMIT"):
                for value in ("0", "-1", "abc", "1.5"):
                    with (
                        subtests.test(name=name, value=value),
                        patch.dict(os.environ, {name: value}),
                        pytest.raises(ValueError, match=name),
                    ):
                        load_settings()
                with patch.dict(os.environ, {name: "1"}):
                    settings = load_settings()
                    limit = (
                        settings.image_user_daily_limit
                        if name == "IMAGE_USER_DAILY_LIMIT"
                        else settings.image_chat_daily_limit
                    )
                    assert limit == 1

    @patch("dashulya.main.config.load_dotenv")
    def test_compatible_provider_settings(self, mock_load_dotenv: MagicMock) -> None:
        env = {
            "BOT_TOKEN": BOT_TOKEN,
            "OPENAI_API_KEY": "test-key",  # pragma: allowlist secret -- Synthetic key.
            "OWNER_USER_ID": "42",
            "DATABASE_URL": "postgresql://localhost/dashulya",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = load_settings()
            assert settings.model_provider == "openai"
            assert settings.compatible_api_key == ""
            assert settings.compatible_base_url == ""
            for name, value in (
                ("MODEL_PROVIDER", " Compatible "),
                ("IMAGE_PROVIDER", "compatible"),
            ):
                with (
                    patch.dict(os.environ, {name: value}),
                    pytest.raises(ValueError, match="COMPATIBLE_API_KEY"),
                ):
                    load_settings()
            os.environ["COMPATIBLE_API_KEY"] = (
                " bh-key "  # pragma: allowlist secret -- Synthetic key.
            )
            with (
                patch.dict(
                    os.environ,
                    {"MODEL_PROVIDER": "compatible", "IMAGE_PROVIDER": "compatible"},
                ),
                pytest.raises(ValueError, match="COMPATIBLE_BASE_URL"),
            ):
                load_settings()
            os.environ["COMPATIBLE_BASE_URL"] = "https://gateway.example.test/v1"
            with (
                patch.dict(
                    os.environ,
                    {"MODEL_PROVIDER": "compatible", "IMAGE_PROVIDER": "compatible"},
                ),
                pytest.raises(ValueError, match="IMAGE_MODEL"),
            ):
                load_settings()
            os.environ["MODEL_PROVIDER"] = " Compatible "
            os.environ["IMAGE_PROVIDER"] = "compatible"
            os.environ["IMAGE_MODEL"] = "gpt-image-1-mini"
            settings = load_settings()
            assert settings.model_provider == "compatible"
            assert settings.compatible_api_key == "bh-key"  # pragma: allowlist secret
            assert "bh-key" not in repr(settings)
            assert settings.compatible_base_url == "https://gateway.example.test/v1"
            assert settings.image_generation_enabled
            os.environ["COMPATIBLE_BASE_URL"] = "https://gateway.example.test/v1/"
            assert (
                load_settings().compatible_base_url == "https://gateway.example.test/v1"
            )
            os.environ["COMPATIBLE_BASE_URL"] = "not-a-url"
            with pytest.raises(ValueError, match="COMPATIBLE_BASE_URL"):
                load_settings()
            os.environ["COMPATIBLE_BASE_URL"] = " "
            os.environ["MODEL_PROVIDER"] = "bad"
            with pytest.raises(ValueError, match="MODEL_PROVIDER"):
                load_settings()
