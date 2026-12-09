import rclpy
import numpy as np

from pathlib import Path
from xml.etree import ElementTree
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Header

# Grab the Utilities
from utils.TrajectoryUtils import goto, hold

from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster
from hw5code.KinematicChain import KinematicChain
from utils.TransformHelpers import Transform_from_Rp, eR


def foot_relative_kinematics(anchor, tip):
    """Express a pelvis-based tip pose and Jacobian in the left-foot frame."""
    pa, Ra, Jva, Jwa = anchor
    p, R, Jv, Jw = tip
    offset = p - pa
    return (
        Ra.T @ offset,
        Ra.T @ R,
        Ra.T @ (Jv - Jva - np.cross(Jwa.T, offset).T),
        Ra.T @ (Jw - Jwa),
    )


#
# Trajectory Generator Node Class
#
class TrajectoryNode(Node):

    two_handed = False

    # Initialization
    def __init__(self, name):

        super().__init__(name)

        ##############################################################
        # INITIALIZE TRAJECTORY DATA

        self.jointnames = [
            'back_bkx', 'back_bky', 'back_bkz',
            'l_arm_elx', 'l_arm_ely', 'l_arm_shx', 'l_arm_shz',
            'l_arm_wrx', 'l_arm_wry', 'l_arm_wry2',
            'l_leg_akx', 'l_leg_aky', 'l_leg_hpx', 'l_leg_hpy',
            'l_leg_hpz', 'l_leg_kny', 'neck_ry',
            'r_arm_elx', 'r_arm_ely', 'r_arm_shx', 'r_arm_shz',
            'r_arm_wrx', 'r_arm_wry', 'r_arm_wry2',
            'r_leg_akx', 'r_leg_aky', 'r_leg_hpx', 'r_leg_hpy',
            'r_leg_hpz', 'r_leg_kny'
        ]

        # Each chain starts at the pelvis. Both arm chains share the spine
        # joints in the full Jacobian.
        spine = ['back_bkz', 'back_bky', 'back_bkx']
        arm = ['shz', 'shx', 'ely', 'elx', 'wry', 'wrx', 'wry2']
        leg = ['hpz', 'hpx', 'hpy', 'kny', 'aky', 'akx']
        self.chains = {}
        joint_basis = np.eye(len(self.jointnames))
        chain_names = {}
        for side in ('l', 'r'):
            chain_names[side + '_foot'] = [side + '_leg_' + name for name in leg]
            chain_names[side + '_hand'] = spine + [side + '_arm_' + name for name in arm]

        for tip, names in chain_names.items():
            chain = KinematicChain(self, 'pelvis', tip, names)
            indices = [self.jointnames.index(name) for name in names]
            # Select this chain's joints and map its Jacobian back to Atlas.
            self.chains[tip] = chain, joint_basis[indices]

        # Starting pose for the Cartesian trajectory, in joint order.
        self.q0 = np.array([
            0, -0.026, 0,                                  # Back
            2.114466, 1.041130, -1.049314, -1.102530, 0, 0, 0,  # Left arm
            0, -0.340413, 0, -0.376189, 0, 0.716602,        # Left leg
            0,                                             # Neck
            -2.106799, 1.065570, 1.080991, 1.057147, 0, 0, 0,  # Right arm
            0, -0.340413, 0, -0.376189, 0, 0.716602,        # Right leg
        ])
        self.lam = 40.0
        self.gamma = 0.01
        self.preferred_posture = self.q0.copy()
        self.posture_gain = np.ones(len(self.jointnames))
        self.posture_gain[self.jointnames.index('back_bky')] = 40.0

        # Anchor the left foot in the world and measure the right foot from it.
        left_foot, _ = self.chains['l_foot']
        right_foot, _ = self.chains['r_foot']
        pleft, Rleft, _, _ = left_foot.fkin(np.zeros(6))
        pright, Rright, _, _ = right_foot.fkin(np.zeros(6))
        self.anchor_reference = np.array([0, 0, 0.862]) + pleft
        self.right_foot_position = Rleft.T @ (pright - pleft)
        self.right_foot_rotation = Rleft.T @ Rright

        # Hand targets expressed relative to the left-foot anchor.
        self.pstart = np.array([[0.49, 0.15, 1.21], [0.49, -0.16, 1.20]])
        self.pset = np.array([[0.38, 0.12, 1.49], [0.39, -0.13, 1.46]])
        self.pfollow = np.array([[0.43, 0.31, 1.52], [0.57, -0.20, 1.79]])
        self.pstart -= self.anchor_reference
        self.pset -= self.anchor_reference
        self.pfollow -= self.anchor_reference

        ##############################################################
        # SETUP NODE LOGISTICS

        self.pubjoint = self.create_publisher(
            JointState, '/atlas_shot/joint_states', 10
        )

        # Update at 100 Hz
        self.dt = 0.01

        self.return_end = 5.70
        self.tfbroad = TransformBroadcaster(self)
        # Read the rim center from the same URDF as the RViz launch.
        hoop_urdf = Path(__file__).resolve().parent / 'atlas_description/urdf/basketball_hoop.urdf'
        rim_origin = ElementTree.parse(hoop_urdf).find("./joint[@name='court_to_hoop']/origin")
        self.hoop_center = np.fromstring(rim_origin.get('xyz'), sep=' ')
        self.ball_radius = 0.12
        self.rim_radius = 0.225
        self.rim_clearance = 0.005
        self.ball_offset = np.array([0, 0.06, 0.12])
        self.release_time = 3.15
        self.gravity = np.array([0, 0, -9.81])
        self.release_swing = 0.06
        self.release_weights = np.ones(len(self.jointnames))
        self.rng = np.random.default_rng()
        self.shot_distances = [2.50, 2.85, 3.20, 3.55]
        self.shot_distance = None
        self.reset_shot()

        self.timer = self.create_timer(
            self.dt, self.update
        )

        self.get_logger().info(
            'Atlas basketball shooting trajectory started'
        )

    def reset_shot(self):
        # Pick a visibly different spot centered in front of the hoop.
        choices = [distance for distance in self.shot_distances
                   if distance != self.shot_distance]
        self.shot_distance = self.rng.choice(choices)
        self.anchor_position = self.anchor_reference.copy()
        self.anchor_position[:2] += self.hoop_center[:2] - [self.shot_distance, 0]
        self.get_logger().info(f'Starting shot {self.shot_distance:.2f} m from the hoop')
        self.qc = self.q0.copy()
        self.ball_release = None
        self.t = -self.dt

    #
    # Shutdown
    #
    def shutdown(self):

        self.timer.cancel()
        self.destroy_node()

    #
    # Update - called at 100 Hz
    #
    def update(self):

        self.t += self.dt
        now = self.get_clock().now()

        ##############################################################
        # COMPUTE TRAJECTORY AT THIS TIME INSTANCE

        if self.t < 0.70:
            pd, vd = hold(self.pstart)
        elif self.t < 2.00:
            pd, vd = goto(self.t - 0.70, 1.30, self.pstart, self.pset)
        elif self.t < 2.85:
            pd, vd = hold(self.pset)
        elif self.t < 3.45:
            pd, vd = goto(self.t - 2.85, 0.60, self.pset, self.pfollow)
        elif self.t < 4.15:
            pd, vd = hold(self.pfollow)
        else:
            pd, vd = goto(min(self.t, self.return_end) - 4.15, 1.55,
                         self.pfollow, self.pstart)

        ##############################################################
        # INVERSE KINEMATICS

        q = self.qc.copy()
        poses = {}
        for tip, (chain, M) in self.chains.items():
            p, R, Jv, Jw = chain.fkin(M @ q)
            poses[tip] = p, R, Jv @ M, Jw @ M

        anchor = poses['l_foot']
        prfoot, Rrfoot, Jvrfoot, Jwrfoot = foot_relative_kinematics(anchor, poses['r_foot'])
        plhand, _, Jvlhand, _ = foot_relative_kinematics(anchor, poses['l_hand'])
        prhand, _, Jvrhand, _ = foot_relative_kinematics(anchor, poses['r_hand'])

        error = np.concatenate((
            self.right_foot_position - prfoot,
            eR(self.right_foot_rotation, Rrfoot),
            pd[0] - plhand,
            pd[1] - prhand,
        ))
        J = np.vstack((Jvrfoot, Jwrfoot, Jvlhand, Jvrhand))
        xdot = np.concatenate((np.zeros(6), vd[0], vd[1]))
        Jinv = J.T @ np.linalg.inv(J @ J.T + self.gamma**2 * np.eye(J.shape[0]))
        # As in HW7, use spare joint motion to stay near the starting posture.
        posture_velocity = self.posture_gain * (self.preferred_posture - q)
        N = np.eye(len(q)) - Jinv @ J
        qdot = Jinv @ (xdot + self.lam * error) + N @ posture_velocity
        self.qc = self.qc + self.dt * qdot

        release_elapsed = self.t - self.release_time
        if abs(release_elapsed) < self.release_swing:
            hand_center = (plhand + prhand) / 2 if self.two_handed else prhand
            ball_center = self.anchor_position + hand_center + self.ball_offset
            delta = self.hoop_center - ball_center
            distance = np.linalg.norm(delta[:2])
            g = -self.gravity[2]

            # Flight time that minimizes launch speed while clearing the rim.
            min_entry = np.arcsin((self.ball_radius + self.rim_clearance) / self.rim_radius)
            clearance_distance = delta[2] + distance * np.tan(min_entry)
            flight_time = np.sqrt(2 * max(np.linalg.norm(delta), clearance_distance) / g)
            launch_velocity = delta / flight_time - 0.5 * self.gravity * flight_time

            # Give each shooting hand the ball's launch velocity.
            Jshoot = np.vstack((Jvlhand, Jvrhand)) if self.two_handed else Jvrhand
            vshoot = np.tile(launch_velocity, 2) if self.two_handed else launch_velocity
            Jrelease = np.vstack((Jvrfoot, Jwrfoot, Jshoot))
            xrelease = np.concatenate((np.zeros(6), vshoot - Jshoot @ qdot))
            # Weight joint motion before solving the release task.
            Jweighted = Jrelease * self.release_weights
            Jrelease_inv = Jweighted.T @ np.linalg.inv(
                Jweighted @ Jweighted.T + self.gamma**2 * np.eye(Jrelease.shape[0])
            )
            dq = self.release_weights * (Jrelease_inv @ xrelease)

            u = abs(release_elapsed) / self.release_swing
            swing = release_elapsed * (1 - u)**2
            swing_rate = (1 - u) * (1 - 3 * u)
            q = q + swing * dq
            qdot = qdot + swing_rate * dq

        # Invert pelvis-to-left-foot kinematics to place the pelvis in RViz.
        lfoot, Mlfoot = self.chains['l_foot']
        pfoot, Rfoot, Jvfoot, Jwfoot = lfoot.fkin(Mlfoot @ q)
        pelvis_rotation = Rfoot.T
        pelvis = self.anchor_position - pelvis_rotation @ pfoot

        rhand, Mrhand = self.chains['r_hand']
        hand, Rhand, Jvhand, Jwhand = rhand.fkin(Mrhand @ q)
        hand_pose = hand, Rhand, Jvhand @ Mrhand, Jwhand @ Mrhand
        anchor = pfoot, Rfoot, Jvfoot @ Mlfoot, Jwfoot @ Mlfoot
        hand, _, Jhand, _ = foot_relative_kinematics(anchor, hand_pose)
        if self.two_handed:
            lhand, Mlhand = self.chains['l_hand']
            p, R, Jv, Jw = lhand.fkin(Mlhand @ q)
            left, _, Jleft, _ = foot_relative_kinematics(anchor, (p, R, Jv @ Mlhand, Jw @ Mlhand))
            hand = (left + hand) / 2
            Jhand = (Jleft + Jhand) / 2
        ball_position = self.anchor_position + hand + self.ball_offset
        landed = False
        if release_elapsed >= -1e-9:
            if self.ball_release is None:
                self.ball_release = ball_position.copy()
                self.ball_velocity = Jhand @ qdot
                vz = self.ball_velocity[2]
                g = -self.gravity[2]
                height = self.ball_release[2] - self.ball_radius
                self.landing_time = (vz + np.sqrt(vz**2 + 2 * g * height)) / g
            landed = release_elapsed >= self.landing_time
            flight = min(max(release_elapsed, 0), self.landing_time)
            ball_position = self.ball_release + self.ball_velocity * flight + 0.5 * self.gravity * flight**2

        ##############################################################
        # PUBLISH JOINT STATES

        header = Header(
            stamp=now.to_msg(),
            frame_id='world'
        )

        # Keep RViz in the world frame while the pelvis dips and rises.
        self.tfbroad.sendTransform(TransformStamped(
            header=header,
            child_frame_id='pelvis',
            transform=Transform_from_Rp(pelvis_rotation, pelvis),
        ))

        self.pubjoint.publish(JointState(
            header=header,
            name=self.jointnames,
            position=q.tolist(),
            velocity=qdot.tolist()
        ))

        self.tfbroad.sendTransform(TransformStamped(
            header=header,
            child_frame_id='basketball',
            transform=Transform_from_Rp(np.eye(3), ball_position),
        ))

        ##############################################################
        # START ANOTHER SHOT AFTER PUBLISHING THE LANDING

        if landed:
            self.reset_shot()


#
# Main Code
#
def main(args=None, node_type=TrajectoryNode):

    rclpy.init(args=args)
    trajectory = None
    try:
        trajectory = node_type('trajectory')
        rclpy.spin(trajectory)
    except KeyboardInterrupt:
        pass
    finally:
        if trajectory is not None:
            trajectory.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
