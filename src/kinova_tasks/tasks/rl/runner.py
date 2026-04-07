"""Custom runner for Kinova tasks.

Extends MjlabOnPolicyRunner to log the task source file to wandb as an
artifact on the first checkpoint save. This gives a versioned snapshot of
the exact env config used for each experiment.

Usage in the task's __main__ block:
    from kinova_tasks.tasks.rl.runner import KinovaOnPolicyRunner
    KinovaOnPolicyRunner.task_file = __file__   # set before launch_training
    register_mjlab_task(..., runner_cls=KinovaOnPolicyRunner)
"""

from __future__ import annotations

from pathlib import Path

from mjlab.rl.runner import MjlabOnPolicyRunner


class KinovaOnPolicyRunner(MjlabOnPolicyRunner):
    """Runner that logs the task source file to wandb on first checkpoint save."""

    # Set this to __file__ of the task before calling launch_training
    task_file: str | None = None

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        self._code_logged: bool = False

    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)

        if self._code_logged or self.task_file is None:
            return
        if self.logger.logger_type != "wandb":
            return

        try:
            import wandb
            if wandb.run is None:
                return
            artifact = wandb.Artifact(
                name=f"task_code_{wandb.run.id}",
                type="code",
                description="Task source file snapshot for this experiment.",
            )
            artifact.add_file(self.task_file, name=Path(self.task_file).name)
            wandb.log_artifact(artifact)
            self._code_logged = True
            print(f"[runner] Logged task file to wandb: {self.task_file}")
        except Exception as e:
            print(f"[runner] wandb artifact upload failed (training continues): {e}")
