#!/usr/bin/env python3
import rospy
import numpy as np
from std_msgs.msg import Float32MultiArray
from sensor_msgs.msg import BatteryState, Imu, NavSatFix
from nav_msgs.msg import Odometry
from threading import Lock

class SensorAggregator:
    def __init__(self):
        rospy.init_node('sensor_aggregator_node', anonymous=False)
        print("DEMARRAGE sensor_aggregator_node")
        
        self.lock = Lock()
        self.W = 20
        self.window = []
        self.received = {'bat': False, 'imu': False, 'gps': False, 'odom': False}
        
        self.bat  = [25.5, 7.0, 70.0, 30.0]
        self.imu  = [9.8,  0.1,  0.0,  35.0]
        self.gps  = [1.2,  4.0,  0.01]
        self.odom = [1.1,  0.0]
        
        rospy.Subscriber('/battery/state',  BatteryState, self.cb_bat)
        rospy.Subscriber('/imu/data',       Imu,          self.cb_imu)
        rospy.Subscriber('/gps/fix',        NavSatFix,    self.cb_gps)
        rospy.Subscriber('/wheel/encoders', Odometry,     self.cb_odom)
        
        self.pub = rospy.Publisher('/monitoring/features', Float32MultiArray, queue_size=10)
        
        print("Subscribers et publisher crees OK")
        print("En attente de donnees...")
        
        rospy.Timer(rospy.Duration(0.1), self.publish_cb)
        rospy.spin()
    
    def cb_bat(self, msg):
        with self.lock:
            self.bat = [msg.voltage, abs(msg.current), msg.percentage, msg.temperature]
            if not self.received['bat']:
                self.received['bat'] = True
                print(f"[OK] Batterie recue: {msg.voltage:.1f}V")
    
    def cb_imu(self, msg):
        with self.lock:
            a = msg.linear_acceleration
            g = msg.angular_velocity
            self.imu = [
                np.sqrt(a.x**2 + a.y**2 + a.z**2),
                np.sqrt(g.x**2 + g.y**2 + g.z**2),
                msg.orientation.z, 0.0
            ]
            if not self.received['imu']:
                self.received['imu'] = True
                print("[OK] IMU recue")
    
    def cb_gps(self, msg):
        with self.lock:
            self.gps = [1.2, float(msg.status.status + 1), float(msg.position_covariance[0])]
            if not self.received['gps']:
                self.received['gps'] = True
                print("[OK] GPS recu")
    
    def cb_odom(self, msg):
        with self.lock:
            self.odom = [msg.twist.twist.linear.x, msg.twist.twist.angular.z]
            if not self.received['odom']:
                self.received['odom'] = True
                print("[OK] Odometrie recue")
    
    def publish_cb(self, event):
        with self.lock:
            features = self.bat + self.imu + self.gps + self.odom
        
        self.window.append(features)
        if len(self.window) > self.W:
            self.window.pop(0)
        
        if len(self.window) == self.W:
            msg = Float32MultiArray()
            msg.data = np.array(self.window, dtype=np.float32).flatten().tolist()
            self.pub.publish(msg)
            print(f"PUBLIE /monitoring/features | bat={features[0]:.2f}V temp={features[3]:.1f}C")

if __name__ == '__main__':
    SensorAggregator()
