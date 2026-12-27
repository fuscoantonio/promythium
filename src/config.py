"""Configuration: default functionality parameters, overridable by environment.

`config.yaml` ships with the image and is never edited per deployment. It holds
how the software behaves, never data (workspaces, contents, sources are rows in
the database).

Every leaf is overridable by a prefixed, underscored variable, at any depth:

    store.url                    -> <PREFIX>STORE_URL
    sources.youtube.cookies_file -> <PREFIX>SOURCES_YOUTUBE_COOKIES_FILE

Env only overrides keys the file declares: the file is the schema, the
environment supplies values. A deployment's own values that env cannot carry
(a list) go in the YAML file `<PREFIX>CONFIG_OVERLAY` names, merged over this
one before env, under the same rule. `APP` is the one place the product is named; the
prefix derives from it because reading the file needs the prefix.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

APP = "promythium"
ENV_PREFIX = f"{APP.upper()}_"
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "config.yaml"
OVERLAY_ENV = f"{ENV_PREFIX}CONFIG_OVERLAY"


@dataclass
class StoreConfig:
    url: str = f"sqlite:///data/{APP}.db"
    #: Postgres schema for the application's tables; None is the server default.
    schema: str | None = None
    media_dir: str = "data/media"


@dataclass
class SearchConfig:
    backend: str = "fts5"              # fts5 | meilisearch
    url: str = "http://localhost:7700"
    api_key: str = ""
    index: str = "segments"


@dataclass
class Branding:
    """What a person sees the product called. Deployment branding: from the
    environment with a default in code, not from the file and not tenant data.
    """
    name: str = APP
    tagline: str = ""
    theme: str = ""

    @classmethod
    def from_env(cls, env=None) -> "Branding":
        env = env if env is not None else os.environ
        return cls(name=env.get(f"{ENV_PREFIX}APP_NAME") or APP,
                   tagline=env.get(f"{ENV_PREFIX}APP_TAGLINE") or "",
                   theme=env.get(f"{ENV_PREFIX}APP_THEME") or "")


@dataclass
class Config:
    app: Branding = field(default_factory=Branding)
    store: StoreConfig = field(default_factory=StoreConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    raw: dict[str, Any] = field(default_factory=dict)

    def section(self, name: str) -> dict[str, Any]:
        """Pipeline settings, left as plain dicts passed straight to library calls."""
        return self.raw.get(name, {})


def _coerce(value: str) -> Any:
    low = value.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "none", ""):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _leaves(data: dict[str, Any], path: tuple[str, ...] = ()):
    """(path, container) for every non-dict value, at any depth."""
    for key, value in data.items():
        if isinstance(value, dict):
            yield from _leaves(value, path + (key,))
        else:
            yield path + (key,), data


def _apply_env(data: dict[str, Any], env=None) -> dict[str, Any]:
    """Overlay PROMYTHIUM_<PATH> vars onto the parsed YAML.

    Only overrides keys the file already declares, so a typo surfaces as
    "setting ignored" rather than inventing a key nothing reads.
    """
    env = env if env is not None else os.environ
    wanted = {}
    for path, container in _leaves(data):
        wanted[ENV_PREFIX + "_".join(path).replace(".", "_").upper()] = \
            (path[-1], container)
    for env_key, raw in env.items():
        hit = wanted.get(env_key)
        if hit:
            key, container = hit
            container[key] = _coerce(raw)
    return data


def _merge(base: dict[str, Any], over: dict[str, Any], path: tuple[str, ...] = ()) -> None:
    """Sections merge key by key; any other value, a list included, replaces.

    A key the base does not declare raises: unlike a stray env var, a file a
    deployment wrote is meant to be read, so a typo in it must stop the load.
    """
    for key, value in over.items():
        where = ".".join(path + (key,))
        if key not in base:
            raise ValueError(f"config overlay sets {where}, which config.yaml does not declare")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"config overlay sets {where} to a value, where config.yaml has a section")
            _merge(base[key], value, path + (key,))
        else:
            base[key] = value


def load(path: str | Path | None = None, env=None) -> Config:
    env = env if env is not None else os.environ
    path = Path(path) if path else DEFAULT_PATH
    data: dict[str, Any] = {}
    if path.exists():
        data = yaml.safe_load(path.read_text()) or {}
    if env.get(OVERLAY_ENV):
        _merge(data, yaml.safe_load(Path(env[OVERLAY_ENV]).read_text()) or {})
    data = _apply_env(data, env)

    def build(cls, key):
        section = data.get(key) or {}
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in section.items() if k in known})

    return Config(
        # Branding comes from the environment, never the file.
        app=Branding.from_env(env),
        store=build(StoreConfig, "store"),
        search=build(SearchConfig, "search"),
        raw=data,
    )


def parse_store_url(url: str) -> tuple[str, str]:
    """'sqlite:///data/x.db' -> ('sqlite', 'data/x.db');
    'sqlite:////abs/x.db' -> ('sqlite', '/abs/x.db').

    A sqlite path loses exactly one slash, so an absolute path stays absolute.
    """
    if "://" not in url:
        return "sqlite", url
    scheme, _, rest = url.partition("://")
    if scheme != "sqlite":
        return scheme, rest
    return scheme, rest[1:] if rest.startswith("/") else rest
