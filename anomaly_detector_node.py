#!/usr/bin/env python3
import rospy, joblib, numpy as np
import onnxruntime as ort
from std_msgs.msg import Float32MultiArray
from pguard_anomaly_detection.msg import AnomalyAlert

class AnomalyDetector:
    def __init__(self):
        rospy.init_node('anomaly_detector_node')
        MODEL_DIR = rospy.get_param('~model_dir', 
            '/root/catkin_ws/src/pguard_anomaly_detection/models')
        
        # Chargement des modèles
        self.scaler     = joblib.load(f'{MODEL_DIR}/scaler.pkl')
        self.iso        = joblib.load(f'{MODEL_DIR}/isolation_forest.pkl')
        self.thresholds = joblib.load(f'{MODEL_DIR}/thresholds.pkl')
        self.ae_session = ort.InferenceSession(f'{MODEL_DIR}/autoencoder.onnx')
        
        self.feature_dim = 13
        self.window_size = 20
        
        # Publishers / Subscribers
        rospy.Subscriber('/monitoring/features', Float32MultiArray, self.features_cb)
        self.pub_score = rospy.Publisher('/anomaly/score', Float32MultiArray, queue_size=10)
        self.pub_alert = rospy.Publisher('/anomaly/alert', AnomalyAlert, queue_size=10)
        
        rospy.loginfo("AnomalyDetector prêt.")
        rospy.spin()
    
    def features_cb(self, msg):
        # msg.data = fenêtre aplatie (window_size × feature_dim)
        window = np.array(msg.data).reshape(self.window_size, self.feature_dim)
        # On prend le dernier échantillon pour les modèles tabulaires
        x_last = window[-1:, :]
        x_scaled = self.scaler.transform(x_last)
        
        # Score Isolation Forest
        iso_score = float(-self.iso.score_samples(x_scaled)[0])
        
        # Score Autoencoder
        x_t = x_scaled.astype(np.float32)
        recon = self.ae_session.run(['output'], {'input': x_t})[0]
        ae_score = float(np.mean((x_t - recon)**2))
        
        # Score combiné (moyenne normalisée)
        combined = (iso_score / self.thresholds['iso'] + 
                    ae_score  / self.thresholds['ae']) / 2.0
        
        # Publication des scores
        score_msg = Float32MultiArray()
        score_msg.data = [iso_score, ae_score, combined]
        self.pub_score.publish(score_msg)
        
        # Alerte si seuil dépassé
        if combined > 1.0:
            alert = AnomalyAlert()
            alert.header.stamp = rospy.Time.now()
            alert.anomaly_score = combined
            alert.threshold     = 1.0
            alert.is_anomaly    = True
            alert.description   = f"Score combiné={combined:.3f} (iso={iso_score:.3f}, ae={ae_score:.4f})"
            self.pub_alert.publish(alert)
            rospy.logwarn(f"ANOMALIE DÉTECTÉE — {alert.description}")

if __name__ == '__main__':
    AnomalyDetector()