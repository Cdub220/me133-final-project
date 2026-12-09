"""Atlas basketball shot with both hands."""

import numpy as np

from atlas_shoot import TrajectoryNode, main


class TwoHandTrajectoryNode(TrajectoryNode):

    two_handed = True

    def __init__(self, name):
        super().__init__(name)

        # Both hands lift the ball together and extend toward the hoop.
        self.pstart = np.array([[0.49, 0.13, 1.20], [0.49, -0.13, 1.20]])
        self.pset = np.array([[0.39, 0.13, 1.46], [0.39, -0.13, 1.46]])
        self.pfollow = np.array([[0.57, 0.15, 1.79], [0.57, -0.15, 1.79]])
        self.pstart -= self.anchor_reference
        self.pset -= self.anchor_reference
        self.pfollow -= self.anchor_reference

        # Release earlier in the extension and share the motion with both arms.
        back_pitch = self.jointnames.index('back_bky')
        self.posture_gain[back_pitch] = 75.0
        self.release_weights[back_pitch] = 0.50
        self.release_time = 2.95

        # The center of the ball is just forward of the wrists.
        self.ball_offset = np.array([0.04, 0, 0.04])


if __name__ == '__main__':
    main(node_type=TwoHandTrajectoryNode)
