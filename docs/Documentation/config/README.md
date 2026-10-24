# Configuration modules

`config_loader.load(mode, section)` recursively merges base and mode TOML dictionaries. `config.cli` routes local-only commands. `config.logconf` exposes the package logger. `tfopt.local.config.constants` resolves input/output paths after configuration selection; imports should occur after selecting `TFOPT_CONFIG`.

Use a fresh process when changing configuration after imports. Notebooks choose their toy configuration before importing TFOpt loaders.
