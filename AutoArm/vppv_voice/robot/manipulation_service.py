from robot.manipulator_core import Manipulator
from tasks.facade import execute_task
from task_status_flags import (
    mark_manipulation_sequence,
    mark_navigation_goal_reached,
)
from visualizer import viz


class ManipulationService:
    """Task manipulation integration extracted from VisPlayer."""

    def __init__(self, player):
        self.player = player

    def create_manipulator(self, arm_id):
        self.player.manipulator = Manipulator(arm_id)
        self.player.manipulator.confirm_fn = self.player.wait_for_task_confirmation
        self.player.manipulator.player = self.player
        return self.player.manipulator

    def check_finished(self, curr_robot_pos, depth, seg):
        """Page 7: when nav goal is reached, call execute_task (clip/grasp)."""
        print(f"{viz.status_indicator('info', 'Checking task completion...')}")
        success = self.player.is_success(curr_robot_pos, self.player.rcm_goal)
        max_steps_reached = self.player.count >= self.player.player_opts.max_step[self.player.task]            
        if success:
            print(f"{viz.status_indicator('success', 'Target reached successfully!')}")
        elif max_steps_reached:
            print(
                f"{viz.status_indicator('warning', f'Maximum steps ({self.player.player_opts.max_step[self.player.task]}) reached')}"
            )
            return True
        if success or max_steps_reached:
            self.player._finished = True
            mark_navigation_goal_reached(
                self.player.task,
                source="ManipulationService.check_finished",
                reason="success" if success else "max_steps_reached",
            )
            # Vessel/tissue own the policy→servo handoff: run_step is called from
            # run_*_corrected after the pre-grasp goal is set. Skip the recursive
            # execute_task path in that mode.
            if getattr(self.player, "_suppress_manipulation_handoff", False):
                return self.player._finished

            viz.celebration_animation(self.player.task)

            step_num = 10
            tool_offset = self.player.player_opts.tool_offset[self.player.task]
            print(f"{viz.status_indicator('robot', f'Starting {self.player.task} manipulation sequence...')}")
            mark_manipulation_sequence(
                self.player.task,
                "started",
                source="ManipulationService.check_finished",
            )
            self.player.manipulator.start_trajectory_recording()

            manipulation_success = execute_task(
                player=self.player,
                depth=depth,
                seg=seg,
                step_num=step_num,
                tool_offset=tool_offset,
            )

            self.player.manipulator.stop_trajectory_recording()
            if manipulation_success:
                mark_manipulation_sequence(
                    self.player.task,
                    "completed",
                    source="ManipulationService.check_finished",
                )
                print(f"\n{viz.status_indicator('success', 'Manipulation sequence completed!')}")
            else:
                mark_manipulation_sequence(
                    self.player.task,
                    "aborted",
                    source="ManipulationService.check_finished",
                )
                print(
                    f"{viz.status_indicator('warning', 'Manipulation was aborted due to reachability issues. Returning to main menu.')}"
                )

        return self.player._finished

