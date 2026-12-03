"""A controller must only restore checkpoints belonging to its own run."""

import pytest

from tests.runtime.experimentalist.test_controller import _config, _stages, setup  # noqa: F401
from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.controller import RunController, RunControllerError


async def test_foreign_checkpoint_is_rejected_before_replacing_state(setup):
    store, checkpoint, root = setup
    config = _config(root)
    checkpoint.save(RunState(run_id="other-run", cycle_id=2))
    controller = RunController(config, store, checkpoint, _stages())
    initial_state = controller.run_state

    with pytest.raises(RunControllerError, match="checkpoint.*run.*does not match"):
        await controller.resume_from_checkpoint()

    assert controller.run_state is initial_state
    assert controller.run_state.run_id == config.run_id
    assert controller.cycle_id == 0
