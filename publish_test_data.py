#!/usr/bin/env python3
import rospy
import numpy as np
from sensor_msgs.msg import BatteryState, Imu, NavSatFix
from nav_msgs.msg import Odometry

def publish_test_data():
    rospy.init_node('publish_test_data', anonymous=True)

    pub_bat = rospy.Publisher('/battery/state', BatteryState, queue_size=10)
    pub_imu = rospy.Publisher('/imu/data', Imu, queue_size=10)
    pub_gps = rospy.Publisher('/gps/fix', NavSatFix, queue_size=10)
    pub_enc = rospy.Publisher('/wheel/encoders', Odometry, queue_size=10)

    rate = rospy.Rate(10)
    print("Publication des donnees de test...")

    while not rospy.is_shutdown():
        t = rospy.Time.now()

        # Batterie
        bat = BatteryState()
        bat.header.stamp = t
        bat.voltage     = 25.5 + np.random.normal(0, 0.1)
        bat.current     = 5.0  + np.random.normal(0, 0.2)
        bat.percentage  = 0.80 + np.random.normal(0, 0.01)
        bat.temperature = 30.0 + np.random.normal(0, 0.5)
        pub_bat.publish(bat)

        # IMU
        imu = Imu()
        imu.header.stamp = t
        imu.linear_acceleration.x = np.random.normal(0, 0.1)
        imu.linear_acceleration.y = np.random.normal(0, 0.1)
        imu.linear_acceleration.z = 9.81 + np.random.normal(0, 0.05)
        imu.angular_velocity.x    = np.random.normal(0, 0.01)
        imu.angular_velocity.y    = np.random.normal(0, 0.01)
        imu.angular_velocity.z    = np.random.normal(0, 0.01)
        pub_imu.publish(imu)

        # GPS
        gps = NavSatFix()
        gps.header.stamp = t
        gps.latitude     = 35.8256 + np.random.normal(0, 0.00001)
        gps.longitude    = 10.6369 + np.random.normal(0, 0.00001)
        gps.status.status = 4
        pub_gps.publish(gps)

        # Encodeurs
        enc = Odometry()
        enc.header.stamp = t
        enc.twist.twist.linear.x = 1.0 + np.random.normal(0, 0.05)
        pub_enc.publish(enc)

        rate.sleep()

if __name__ == '__main__':
    publish_test_data()
