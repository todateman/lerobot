# !/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specif

import time
import os
from pathlib import Path

from lerobot.model.kinematics import RobotKinematics
from lerobot.processor import (
    RobotProcessorPipeline,
    robot_action_observation_to_transition,
    transition_to_robot_action,
)
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig
from lerobot.robots.so_follower.robot_kinematic_processor import (
    EEBoundsAndSafety,
    EEReferenceAndDelta,
    GripperVelocityToJoint,
    InverseKinematicsEEToJoints,
)
from lerobot.teleoperators.phone import Phone, PhoneConfig
from lerobot.teleoperators.phone.config_phone import PhoneOS
from lerobot.teleoperators.phone.phone_processor import MapPhoneActionToRobotAction
from lerobot.types import RobotAction, RobotObservation
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data

FPS = 30


def _resolve_urdf_path() -> str:
    script_dir = Path(__file__).resolve().parent
    default_urdf = script_dir / "SO101" / "so101_new_calib.urdf"
    urdf_path = Path(os.environ.get("PHONE_SO101_URDF_PATH", default_urdf)).expanduser()
    if not urdf_path.exists():
        raise FileNotFoundError(
            f"URDF not found at {urdf_path}. Copy the SO101 folder from SO-ARM100 into "
            f"{script_dir} or set PHONE_SO101_URDF_PATH."
        )
    return str(urdf_path)


def main():
    # Initialize the robot and teleoperator
    robot_port = os.environ.get("SO101_PORT", "/dev/tty.usbmodem5AA90179561")
    ee_step = float(os.environ.get("PHONE_EE_STEP_SIZE", "0.5"))
    max_ee_step_m = float(os.environ.get("PHONE_MAX_EE_STEP_M", "0.10"))
    robot_config = SO100FollowerConfig(
        port=robot_port, id="my_awesome_follower_arm", use_degrees=True
    )
    teleop_config = PhoneConfig(phone_os=PhoneOS.ANDROID)  # or PhoneOS.ANDROID

    # Initialize the robot and teleoperator
    robot = SO100Follower(robot_config)
    teleop_device = Phone(teleop_config)

    # NOTE: It is highly recommended to use the urdf in the SO-ARM100 repo: https://github.com/TheRobotStudio/SO-ARM100/blob/main/Simulation/SO101/so101_new_calib.urdf
    kinematics_solver = RobotKinematics(
        urdf_path=_resolve_urdf_path(),
        target_frame_name="gripper_frame_link",
        joint_names=list(robot.bus.motors.keys()),
    )

    # Build pipeline to convert phone action to ee pose action to joint action
    phone_to_robot_joints_processor = RobotProcessorPipeline[
        tuple[RobotAction, RobotObservation], RobotAction
    ](
        steps=[
            MapPhoneActionToRobotAction(platform=teleop_config.phone_os),
            EEReferenceAndDelta(
                kinematics=kinematics_solver,
                end_effector_step_sizes={"x": ee_step, "y": ee_step, "z": ee_step},
                motor_names=list(robot.bus.motors.keys()),
                use_latched_reference=True,
            ),
            EEBoundsAndSafety(
                end_effector_bounds={"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]},
                max_ee_step_m=max_ee_step_m,
            ),
            GripperVelocityToJoint(
                speed_factor=20.0,
            ),
            InverseKinematicsEEToJoints(
                kinematics=kinematics_solver,
                motor_names=list(robot.bus.motors.keys()),
                initial_guess_current_joints=True,
            ),
        ],
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )

    # Connect to the robot and teleoperator
    robot.connect()
    teleop_device.connect()

    # Init rerun viewer
    init_rerun(session_name="phone_so100_teleop")

    if not robot.is_connected or not teleop_device.is_connected:
        raise ValueError("Robot or teleop is not connected!")

    print("Starting teleop loop. Move your phone to teleoperate the robot...")
    try:
        while True:
            t0 = time.perf_counter()

            # Get robot observation
            robot_obs = robot.get_observation()

            # Get teleop action
            phone_obs = teleop_device.get_action()
            if not phone_obs:
                precise_sleep(max(1.0 / FPS - (time.perf_counter() - t0), 0.0))
                continue

            # Phone -> EE pose -> Joints transition
            try:
                joint_action = phone_to_robot_joints_processor((phone_obs, robot_obs))
            except ValueError as err:
                # Keep teleoperation running when safety checks reject a sudden pose jump.
                if "EE jump" in str(err):
                    continue
                raise

            # Send action to robot
            _ = robot.send_action(joint_action)

            # Visualize
            log_rerun_data(observation=phone_obs, action=joint_action)

            precise_sleep(max(1.0 / FPS - (time.perf_counter() - t0), 0.0))
    except KeyboardInterrupt:
        print("Stopping teleoperation...")
    finally:
        if teleop_device.is_connected:
            teleop_device.disconnect()
        if robot.is_connected:
            robot.disconnect()


if __name__ == "__main__":
    main()
