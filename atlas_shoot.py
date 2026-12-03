import rclpy
import numpy as np

from asyncio import Future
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
from utils.TransformHelpers import Roty, Transform_from_Rp, eR



#
# Trajectory Generator Node Class
#
class TrajectoryNode(Node):

    # Initialization
    def __init__(self, name, future):

        super().__init__(name)
        self.future = future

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
        chain_names = {'utorso': spine}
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
        self.qc = self.q0.copy()

        # Use forward kinematics in the upright stance for the planted feet.
        left_foot, _ = self.chains['l_foot']
        right_foot, _ = self.chains['r_foot']
        pleft, Rleft, _, _ = left_foot.fkin(np.zeros(6))
        pright, Rright, _, _ = right_foot.fkin(np.zeros(6))
        pelvis_upright = np.array([0, 0, 0.862])
        self.feet = {
            'l_foot': (pelvis_upright + pleft, Rleft),
            'r_foot': (pelvis_upright + pright, Rright),
        }

        # Position targets in world coordinates
        self.pstart = np.array([
            [0, 0, 0.830],         # Pelvis
            [0.49, 0.15, 1.21],    # Left hand
            [0.49, -0.16, 1.20],   # Right hand
        ])
        self.pset = np.array([
            [-0.03, 0, 0.780],     # Pelvis
            [0.38, 0.12, 1.49],    # Left hand
            [0.39, -0.13, 1.46],   # Right hand
        ])
        self.pfollow = np.array([
            [0.02, 0, 0.854],      # Pelvis
            [0.43, 0.31, 1.52],    # Left hand
            [0.57, -0.20, 1.79],   # Right hand
        ])

        ##############################################################
        # SETUP NODE LOGISTICS

        self.pubjoint = self.create_publisher(
            JointState, '/atlas_shot/joint_states', 10
        )

        # Update at 100 Hz
        self.dt = 0.01
        self.t = -self.dt

        self.end_time = 5.70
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
        self.pelvis_drive = np.array([2.2, 0, 2.5])
        self.ball_release = None

        self.timer = self.create_timer(
            self.dt, self.update
        )

        self.get_logger().info(
            'Atlas basketball shooting trajectory started'
        )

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
            pd, vd = goto(min(self.t, self.end_time) - 4.15, 1.55,
                         self.pfollow, self.pstart)

        ##############################################################
        # INVERSE KINEMATICS

        pelvis, pleft, pright = pd
        pitch = -0.05 + (0.854 - pelvis[2])
        Rtorso = Roty(pitch)
        lfoot, Mlfoot = self.chains['l_foot']
        rfoot, Mrfoot = self.chains['r_foot']
        lhand, Mlhand = self.chains['l_hand']
        rhand, Mrhand = self.chains['r_hand']
        torso, Mtorso = self.chains['utorso']
        plfoot_d, Rlfoot_d = self.feet['l_foot']
        prfoot_d, Rrfoot_d = self.feet['r_foot']

        q = self.qc.copy()
        plfoot, Rlfoot, Jvlfoot, Jwlfoot = lfoot.fkin(Mlfoot @ q)
        prfoot, Rrfoot, Jvrfoot, Jwrfoot = rfoot.fkin(Mrfoot @ q)
        plhand, _, Jvlhand, _ = lhand.fkin(Mlhand @ q)
        prhand, _, Jvrhand, _ = rhand.fkin(Mrhand @ q)
        _, Rtorso_current, _, Jwtorso = torso.fkin(Mtorso @ q)

        error = np.concatenate((
            plfoot_d - pelvis - plfoot,
            eR(Rlfoot_d, Rlfoot),
            prfoot_d - pelvis - prfoot,
            eR(Rrfoot_d, Rrfoot),
            pleft - pelvis - plhand,
            pright - pelvis - prhand,
            eR(Rtorso, Rtorso_current),
        ))

        # Stack the Jacobians in the same order as the task errors.
        J = np.vstack((
            Jvlfoot @ Mlfoot, Jwlfoot @ Mlfoot,
            Jvrfoot @ Mrfoot, Jwrfoot @ Mrfoot,
            Jvlhand @ Mlhand, Jvrhand @ Mrhand,
            Jwtorso @ Mtorso,
        ))

        # The chains are measured from the moving pelvis.
        vpelvis, vleft, vright = vd
        xdot = np.concatenate((
            -vpelvis, np.zeros(3),
            -vpelvis, np.zeros(3),
            vleft - vpelvis,
            vright - vpelvis,
            np.array([0, -vpelvis[2], 0]),
        ))
        Jinv = J.T @ np.linalg.inv(J @ J.T + self.gamma**2 * np.eye(J.shape[0]))
        qdot = Jinv @ (xdot + self.lam * error)
        self.qc = self.qc + self.dt * qdot

        release_elapsed = self.t - self.release_time
        if abs(release_elapsed) < self.release_swing:
            ball_center = pelvis + prhand + self.ball_offset
            delta = self.hoop_center - ball_center
            distance = np.linalg.norm(delta[:2])
            g = -self.gravity[2]

            # Flight tiem needed for the ball to get to the rim
            min_entry = np.arcsin((self.ball_radius + self.rim_clearance) / self.rim_radius)
            clearance_distance = delta[2] + distance * np.tan(min_entry)
            flight_time = np.sqrt(2 * max(np.linalg.norm(delta), clearance_distance) / g)
            launch_velocity = delta / flight_time - 0.5 * self.gravity * flight_time

            pelvis_drive = self.pelvis_drive.copy()
            if distance > 0:
                pelvis_drive[:2] = self.pelvis_drive[0] * delta[:2] / distance
            else:
                pelvis_drive[:2] = 0

            Jhand = Jvrhand @ Mrhand
            hand_velocity = vpelvis + Jhand @ qdot
            Jhand_inv = Jhand.T @ np.linalg.inv(Jhand @ Jhand.T + self.gamma**2 * np.eye(3))
            dq = Jhand_inv @ (launch_velocity - hand_velocity - pelvis_drive)

            # Let the legs absorb part of the pelvis motion during release.
            foot_velocity = -0.5 * pelvis_drive
            Jleft_inv = Jvlfoot.T @ np.linalg.inv(
                Jvlfoot @ Jvlfoot.T + self.gamma**2 * np.eye(3)
            )
            Jright_inv = Jvrfoot.T @ np.linalg.inv(
                Jvrfoot @ Jvrfoot.T + self.gamma**2 * np.eye(3)
            )
            dq += Mlfoot.T @ (Jleft_inv @ foot_velocity)
            dq += Mrfoot.T @ (Jright_inv @ foot_velocity)

            u = abs(release_elapsed) / self.release_swing
            swing = release_elapsed * (1 - u)**2
            swing_rate = (1 - u) * (1 - 3 * u)
            pelvis = pelvis + swing * pelvis_drive
            vpelvis = vpelvis + swing_rate * pelvis_drive
            q = q + swing * dq
            qdot = qdot + swing_rate * dq

        hand, _, Jv, _ = rhand.fkin(Mrhand @ q)
        ball_position = pelvis + hand + self.ball_offset
        if release_elapsed >= -1e-9:
            if self.ball_release is None:
                self.ball_release = ball_position.copy()
                self.ball_velocity = vpelvis + Jv @ Mrhand @ qdot
                vz = self.ball_velocity[2]
                g = -self.gravity[2]
                height = self.ball_release[2] - self.ball_radius
                self.landing_time = (vz + np.sqrt(vz**2 + 2 * g * height)) / g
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
            transform=Transform_from_Rp(np.eye(3), pelvis),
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
        # STOP TRAJECTORY AFTER FINAL PUBLISH

        if self.t >= self.end_time - 1e-9:
            self.timer.cancel()

            if not self.future.done():
                self.future.set_result(
                    'Shooting motion complete'
                )


#
# Main Code
#
def main(args=None):

    # Initialize ROS
    rclpy.init(args=args)

    # Create future object
    future = Future()

    # Initialize trajectory node
    trajectory = TrajectoryNode(
        'trajectory', future
    )

    # Run until trajectory completes
    try:
        rclpy.spin_until_future_complete(
            trajectory, future
        )

    except KeyboardInterrupt:
        trajectory.get_logger().info(
            'Interrupted'
        )

    # Report completion
    if future.done():
        trajectory.get_logger().info(
            'Stopping: ' + future.result()
        )

    # Shutdown
    trajectory.shutdown()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
