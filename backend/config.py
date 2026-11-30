import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values


@dataclass(frozen=True)
class Settings:
    database_url: str | None = field(default=None, repr=False)
    database_schema: str | None = "public"
    database_columns: str = ""
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:7b"
    gemini_api_key: str = field(default="", repr=False)
    gemini_model: str = ""

    @classmethod
    def from_environment(cls) -> "Settings":
        file_values = dotenv_values(Path(__file__).with_name(".env"))
        defaults = cls()
        values = {
            name: os.environ.get(name.upper(), file_values.get(name.upper()))
            for name in cls.__dataclass_fields__
        }
        values["ollama_model"] = values["ollama_model"] or defaults.ollama_model
        return cls(**{name: value if value is not None else getattr(defaults, name)
                      for name, value in values.items()})
