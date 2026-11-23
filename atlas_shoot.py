import rclpy
import numpy as np

from asyncio import Future
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Header

# Grab the Utilities
from utils.TrajectoryUtils import goto, hold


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

        # ------------------------------------------------------------
        # Starting position: Both arms down
        # ------------------------------------------------------------

        q0 = dict.fromkeys(self.jointnames, 0.0)

        q0['r_arm_shx'] = np.deg2rad(75)
        q0['l_arm_shx'] = np.deg2rad(-75)

        # ------------------------------------------------------------
        # Intermediate position: Bring right arm forward
        # ------------------------------------------------------------

        qtuck = q0.copy()

        qtuck.update({
            'r_arm_shz': np.deg2rad(55),
            'r_arm_shx': np.deg2rad(70),
            'r_arm_ely': np.deg2rad(25),
            'r_arm_elx': np.deg2rad(-65),
        })

        # ------------------------------------------------------------
        # Shooting-ready position: Elbow bent 90 degrees
        # ------------------------------------------------------------

        qready = qtuck.copy()

        qready.update({
            'r_arm_shz': np.deg2rad(75),
            'r_arm_shx': np.deg2rad(-20),
            'r_arm_ely': np.deg2rad(30),
            'r_arm_elx': np.deg2rad(-90),
        })

        # ------------------------------------------------------------
        # Release position: Extend arm toward basket
        # ------------------------------------------------------------

        qrelease = qready.copy()

        qrelease.update({
            'r_arm_shz': np.deg2rad(85),
            'r_arm_shx': np.deg2rad(-50),
            'r_arm_elx': np.deg2rad(-10),
        })

        # ------------------------------------------------------------
        # Convert joint dictionaries into NumPy arrays
        # ------------------------------------------------------------

        self.q0 = np.array([
            q0[n] for n in self.jointnames
        ])

        self.qtuck = np.array([
            qtuck[n] for n in self.jointnames
        ])

        self.qready = np.array([
            qready[n] for n in self.jointnames
        ])

        self.qrelease = np.array([
            qrelease[n] for n in self.jointnames
        ])

        ##############################################################
        # SETUP NODE LOGISTICS

        self.pubjoint = self.create_publisher(
            JointState, '/joint_states', 10
        )

        # Update at 100 Hz
        self.dt = 0.01
        self.t = -self.dt

        self.end_time = 9.5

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

        # Hold both arms down
        if self.t < 1.0:

            q, qdot = hold(self.q0)

        # Move right arm forward
        elif self.t < 2.0:

            q, qdot = goto(
                self.t - 1.0, 1.0,
                self.q0, self.qtuck
            )

        # Raise into shooting-ready position
        elif self.t < 4.0:

            q, qdot = goto(
                self.t - 2.0, 2.0,
                self.qtuck, self.qready
            )

        # Hold shooting-ready position
        elif self.t < 4.8:

            q, qdot = hold(self.qready)

        # Extend shoulder and elbow to shoot
        elif self.t < 5.8:

            q, qdot = goto(
                self.t - 4.8, 1.0,
                self.qready, self.qrelease
            )

        # Hold follow-through (no wrist flick)
        elif self.t < 6.5:

            q, qdot = hold(self.qrelease)

        # Return to shooting-ready position
        elif self.t < 7.5:

            q, qdot = goto(
                self.t - 6.5, 1.0,
                self.qrelease, self.qready
            )

        # Lower arm toward chest
        elif self.t < 8.5:

            q, qdot = goto(
                self.t - 7.5, 1.0,
                self.qready, self.qtuck
            )

        # Return to arms-down position
        elif self.t < self.end_time:

            q, qdot = goto(
                self.t - 8.5, 1.0,
                self.qtuck, self.q0
            )

        else:

            q, qdot = hold(self.q0)

        ##############################################################
        # PUBLISH JOINT STATES

        header = Header(
            stamp=now.to_msg(),
            frame_id='world'
        )

        self.pubjoint.publish(JointState(
            header=header,
            name=self.jointnames,
            position=q.tolist(),
            velocity=qdot.tolist()
        ))

        ##############################################################
        # STOP TRAJECTORY AFTER FINAL PUBLISH

        if self.t >= self.end_time:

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
