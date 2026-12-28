import subprocess
import sys

import numpy as np
import pytest

from promptless import Ember, LogisticHead, add_new_ember, list_embers, model, remove_ember
from promptless.cli import main

TARGET, CONTRAST = ["bye now", "bye friend"], ["hello now", "hello friend"]


def test_predict_separates_target_from_contrast():
    ember = Ember("T", TARGET, CONTRAST)
    assert ember.predict("bye") is True
    assert ember.predict("hello") is False


def test_text_like_neither_set_is_not_flagged():
    assert Ember("T", TARGET, CONTRAST).predict("sort a python list") is False


@pytest.mark.parametrize("pos, neg, flagged", [
    (0.45, 0.35, True),
    (0.037, 0.011, False),   # closer to the target, but unlike both: used to score 0.777
    (-0.05, -0.10, False),
    (-0.10, -0.05, False),   # a negative sum used to turn this into the target
    (0.30, 0.40, False),
])
def test_score(pos, neg, flagged):
    score = Ember("T", TARGET, CONTRAST).score(pos, neg)
    assert 0 < score < 1
    assert (score > 0.5) is flagged


def test_scores_add_up_to_one():
    assert Ember("T", TARGET, CONTRAST).predict_proba("bye").sum() == pytest.approx(1)


@pytest.mark.parametrize("cls", [Ember, LogisticHead])
def test_save_and_load_round_trip(cls):
    ember = cls("Mixed Case", TARGET, CONTRAST)
    ember.predict("bye", add_observe=True)
    ember.save()
    loaded = Ember.load("mixed case")
    assert type(loaded) is cls and loaded.name == "Mixed Case"
    for text in ["bye", "hello", "something else"]:
        np.testing.assert_allclose(loaded.predict_proba(text), ember.predict_proba(text))
    assert loaded.observe("bye")["vote"] == ember.observe("bye")["vote"]


def test_loading_does_not_unpickle(sandbox):
    model.DIR_PATH.mkdir()
    np.savez(model.DIR_PATH / "evil.npz", meta=np.array([{"x": 1}], dtype=object))
    with pytest.raises(ValueError):
        Ember.load("evil")


def test_observe_without_observations():
    assert Ember("T", TARGET, CONTRAST).observe("bye") == {"vote": None}


def test_logistic_head_learns_its_phrases():
    head = LogisticHead("H", TARGET, CONTRAST)
    assert head.predict("bye") is True and head.predict("hello") is False


def test_stop_button_is_bundled_and_can_be_replaced():
    assert len(Ember.load("StopButton").pos.text) == 21
    add_new_ember("StopButton", TARGET, CONTRAST)
    assert Ember.load("StopButton").pos.text == TARGET
    remove_ember("StopButton")
    assert len(Ember.load("StopButton").pos.text) == 21


@pytest.mark.parametrize("name", ["../evil", "a/b", "", ".hidden", "a\\b"])
def test_names_cannot_leave_the_data_folder(name):
    with pytest.raises(ValueError):
        Ember(name, TARGET, CONTRAST)
    with pytest.raises(ValueError):
        Ember.load(name)


def test_empty_phrases_are_rejected():
    with pytest.raises(ValueError):
        Ember("T", [], CONTRAST)


def test_cli(capsys):
    main(["add", "--name", "T", "--target", *TARGET, "--contrast", *CONTRAST])
    main(["view"])
    assert "stopbutton" in capsys.readouterr().out and list_embers() == ["stopbutton", "t"]
    main(["load", "--name", "t", "--inputs", "bye"])
    assert capsys.readouterr().out.strip() == "True"


@pytest.mark.parametrize("argv", [
    [],
    ["load", "--name", "missing", "--inputs", "bye"],
    ["add", "--name", "../evil", "--target", "a", "--contrast", "b"],
])
def test_cli_errors_exit_without_a_traceback(argv):
    with pytest.raises(SystemExit) as error:
        main(argv)
    assert error.value.code


def test_cli_refuses_to_overwrite():
    argv = ["add", "--name", "T", "--target", "a", "--contrast", "b"]
    main(argv)
    with pytest.raises(SystemExit, match="already exists"):
        main(argv)


def test_import_is_light():
    code = "import sys, promptless.cli; sys.exit(any(m in sys.modules for m in ('torch', 'sentence_transformers', 'sklearn')))"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
