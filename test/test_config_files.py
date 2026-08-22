import argparse
import json

import pytest

from tcrr.cli._common import add_config_arg, add_training_args, resolve_config
from tcrr.configio import load_config_file


def _parser():
    p = argparse.ArgumentParser()
    add_config_arg(p)
    add_training_args(p)
    return p


def test_load_json_config(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"method": "gmm", "seq_length": 25}))
    loaded = load_config_file(cfg)
    assert loaded == {"method": "gmm", "seq_length": 25}


def test_unknown_key_rejected(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"not_a_field": 1}))
    with pytest.raises(ValueError):
        load_config_file(cfg)


def test_config_file_overrides_defaults(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"method": "spectral", "seq_length": 33, "rf_n_estimators": 111}))
    args = _parser().parse_args(["--config", str(cfg)])
    resolved = resolve_config(args)
    assert resolved.method == "spectral"
    assert resolved.seq_length == 33
    assert resolved.rf_n_estimators == 111
    # A field not in the config keeps the built-in default.
    assert resolved.rf_max_depth == 18


def test_cli_flag_overrides_config_file(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"seq_length": 33, "rf_estimators": 111}
                              if False else {"seq_length": 33, "rf_n_estimators": 111}))
    args = _parser().parse_args(["--config", str(cfg), "--seq-length", "50"])
    resolved = resolve_config(args)
    # CLI flag wins over the config file.
    assert resolved.seq_length == 50
    # Config-file value still applies where no flag was given.
    assert resolved.rf_n_estimators == 111


def test_defaults_when_no_config_no_flags():
    args = _parser().parse_args([])
    resolved = resolve_config(args)
    assert resolved.method == "agglomerative"
    assert resolved.seq_length == 40
    assert resolved.rf_n_estimators == 800


def test_yaml_matches_json(tmp_path):
    yaml = pytest.importorskip("yaml")
    ycfg = tmp_path / "c.yaml"
    ycfg.write_text("method: none\nseq_length: 12\n")
    loaded = load_config_file(ycfg)
    assert loaded == {"method": "none", "seq_length": 12}
