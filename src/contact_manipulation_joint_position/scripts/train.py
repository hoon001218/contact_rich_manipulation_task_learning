"""Train the UR5e joint-position project."""

from pathlib import Path
import sys


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "contact_manipulation_symmetric" / "scripts"))
    from launch_controller_project import launch

    launch(__file__, "train", "contact_manipulation_joint_position")
