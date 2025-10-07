import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import warnings
warnings.filterwarnings('ignore')

class VehicleDataSimulator:
    """Simulate IoT sensor data for vehicle components"""
    
    def __init__(self, n_samples=10000, random_state=42):
        self.n_samples = n_samples
        self.random_state = random_state
        np.random.seed(random_state)
    
    def generate_engine_data(self):
        """Generate synthetic engine sensor data"""
        data = []
        
        for i in range(self.n_samples):
            # Determine if this sample represents a failure case
            is_failure = np.random.random() < 0.15  # 15% failure rate
            
            if is_failure:
                # Abnormal conditions leading to failure
                temp = np.random.normal(105, 15)  # Higher temperature
                rpm = np.random.normal(4500, 800)  # Unusual RPM
                vibration = np.random.normal(8, 2.5)  # High vibration
                oil_pressure = np.random.normal(25, 8)  # Low oil pressure
                coolant_temp = np.random.normal(98, 12)  # High coolant temp
                failure_type = np.random.choice([1, 2, 3])  # Different failure modes
            else:
                # Normal operating conditions
                temp = np.random.normal(85, 8)  # Normal temperature
                rpm = np.random.normal(2500, 600)  # Normal RPM
                vibration = np.random.normal(3, 1)  # Low vibration
                oil_pressure = np.random.normal(45, 5)  # Good oil pressure
                coolant_temp = np.random.normal(80, 8)  # Normal coolant temp
                failure_type = 0  # No failure
            
            # Add some operational parameters
            speed = rpm / 100 + np.random.normal(0, 5)
            load = np.random.uniform(20, 90)
            fuel_consumption = (rpm * load) / 100000 + np.random.normal(0, 0.5)
            
            # Calculate age-related degradation factor
            operating_hours = np.random.uniform(0, 10000)
            degradation = operating_hours / 10000
            
            data.append({
                'temperature': temp + (degradation * 5),
                'rpm': rpm,
                'vibration': vibration + (degradation * 2),
                'oil_pressure': oil_pressure - (degradation * 10),
                'coolant_temp': coolant_temp + (degradation * 5),
                'speed': max(0, speed),
                'load': load,
                'fuel_consumption': max(0, fuel_consumption),
                'operating_hours': operating_hours,
                'failure': 1 if is_failure else 0
            })
        
        return pd.DataFrame(data)
    
    def generate_gearbox_data(self):
        """Generate synthetic gearbox sensor data"""
        data = []
        
        for i in range(self.n_samples):
            is_failure = np.random.random() < 0.10
            
            if is_failure:
                gear_temp = np.random.normal(95, 12)
                input_rpm = np.random.normal(3500, 700)
                output_rpm = np.random.normal(1200, 300)
                vibration = np.random.normal(7, 2)
                oil_level = np.random.normal(40, 15)
            else:
                gear_temp = np.random.normal(75, 10)
                input_rpm = np.random.normal(2500, 500)
                output_rpm = np.random.normal(1000, 200)
                vibration = np.random.normal(2.5, 0.8)
                oil_level = np.random.normal(80, 5)
            
            operating_hours = np.random.uniform(0, 8000)
            degradation = operating_hours / 8000
            
            data.append({
                'gear_temp': gear_temp + (degradation * 8),
                'input_rpm': input_rpm,
                'output_rpm': output_rpm,
                'vibration': vibration + (degradation * 1.5),
                'oil_level': oil_level - (degradation * 20),
                'gear_ratio': input_rpm / max(output_rpm, 1),
                'operating_hours': operating_hours,
                'failure': 1 if is_failure else 0
            })
        
        return pd.DataFrame(data)
    
    def generate_brake_data(self):
        """Generate synthetic brake system sensor data"""
        data = []
        
        for i in range(self.n_samples):
            is_failure = np.random.random() < 0.12
            
            if is_failure:
                brake_temp = np.random.normal(280, 50)
                pad_thickness = np.random.normal(2, 1)
                brake_pressure = np.random.normal(85, 20)
                vibration = np.random.normal(6, 2)
            else:
                brake_temp = np.random.normal(180, 30)
                pad_thickness = np.random.normal(8, 2)
                brake_pressure = np.random.normal(120, 15)
                vibration = np.random.normal(2, 0.8)
            
            operating_hours = np.random.uniform(0, 6000)
            degradation = operating_hours / 6000
            
            data.append({
                'brake_temp': brake_temp + (degradation * 20),
                'pad_thickness': max(0, pad_thickness - (degradation * 5)),
                'brake_pressure': brake_pressure - (degradation * 15),
                'vibration': vibration + (degradation * 1),
                'operating_hours': operating_hours,
                'failure': 1 if is_failure else 0
            })
        
        return pd.DataFrame(data)


class PredictiveMaintenanceModel:
    """ML Model for predictive maintenance"""
    
    def __init__(self, component_type='engine'):
        self.component_type = component_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.model_metrics = {}
    
    def prepare_data(self, df):
        """Prepare data for training"""
        X = df.drop('failure', axis=1)
        y = df['failure']
        self.feature_names = X.columns.tolist()
        return X, y
    
    def train(self, X, y, model_type='random_forest'):
        """Train the predictive model"""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        if model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
        
        print(f"\n{'='*60}")
        print(f"Training {model_type} model for {self.component_type}...")
        print(f"{'='*60}")
        
        self.model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        self.model_metrics = {
            'accuracy': accuracy,
            'y_test': y_test,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        print(f"\nModel Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, 
                                   target_names=['Normal', 'Failure']))
        
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        # Feature importance
        if hasattr(self.model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("\nTop 5 Important Features:")
            print(importance_df.head())
        
        return self.model_metrics
    
    def predict_realtime(self, sensor_data):
        """Simulate real-time prediction"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Convert dict to dataframe
        if isinstance(sensor_data, dict):
            df = pd.DataFrame([sensor_data])
        else:
            df = pd.DataFrame(sensor_data)
        
        # Ensure correct feature order
        df = df[self.feature_names]
        
        # Scale and predict
        X_scaled = self.scaler.transform(df)
        prediction = self.model.predict(X_scaled)
        probability = self.model.predict_proba(X_scaled)
        
        return {
            'prediction': 'FAILURE RISK' if prediction[0] == 1 else 'NORMAL',
            'failure_probability': probability[0][1],
            'normal_probability': probability[0][0],
            'risk_level': self._get_risk_level(probability[0][1])
        }
    
    def _get_risk_level(self, prob):
        """Categorize risk level"""
        if prob < 0.3:
            return 'LOW'
        elif prob < 0.6:
            return 'MEDIUM'
        elif prob < 0.8:
            return 'HIGH'
        else:
            return 'CRITICAL'
    
    def save_model(self, filepath):
        """Save trained model"""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'component_type': self.component_type
        }, filepath)
        print(f"\nModel saved to {filepath}")
    
    def load_model(self, filepath):
        """Load trained model"""
        data = joblib.load(filepath)
        self.model = data['model']
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        self.component_type = data['component_type']
        print(f"\nModel loaded from {filepath}")


def main():
    """Main execution flow"""
    print("\n" + "="*60)
    print("VEHICLE PREDICTIVE MAINTENANCE SYSTEM")
    print("="*60)
    
    # Initialize simulator
    simulator = VehicleDataSimulator(n_samples=10000)
    
    # 1. ENGINE COMPONENT
    print("\n[1] PROCESSING ENGINE COMPONENT")
    engine_data = simulator.generate_engine_data()
    engine_data.to_csv('engine_sensor_data.csv', index=False)
    print(f"Generated {len(engine_data)} engine sensor records")
    print(f"Failure rate: {engine_data['failure'].sum() / len(engine_data) * 100:.2f}%")
    
    engine_model = PredictiveMaintenanceModel('engine')
    X_engine, y_engine = engine_model.prepare_data(engine_data)
    engine_model.train(X_engine, y_engine, model_type='random_forest')
    engine_model.save_model('engine_model.pkl')
    
    # 2. GEARBOX COMPONENT
    print("\n[2] PROCESSING GEARBOX COMPONENT")
    gearbox_data = simulator.generate_gearbox_data()
    gearbox_data.to_csv('gearbox_sensor_data.csv', index=False)
    print(f"Generated {len(gearbox_data)} gearbox sensor records")
    print(f"Failure rate: {gearbox_data['failure'].sum() / len(gearbox_data) * 100:.2f}%")
    
    gearbox_model = PredictiveMaintenanceModel('gearbox')
    X_gearbox, y_gearbox = gearbox_model.prepare_data(gearbox_data)
    gearbox_model.train(X_gearbox, y_gearbox, model_type='random_forest')
    gearbox_model.save_model('gearbox_model.pkl')
    
    # 3. BRAKE COMPONENT
    print("\n[3] PROCESSING BRAKE COMPONENT")
    brake_data = simulator.generate_brake_data()
    brake_data.to_csv('brake_sensor_data.csv', index=False)
    print(f"Generated {len(brake_data)} brake sensor records")
    print(f"Failure rate: {brake_data['failure'].sum() / len(brake_data) * 100:.2f}%")
    
    brake_model = PredictiveMaintenanceModel('brake')
    X_brake, y_brake = brake_model.prepare_data(brake_data)
    brake_model.train(X_brake, y_brake, model_type='random_forest')
    brake_model.save_model('brake_model.pkl')
    
    # DEMO: Real-time prediction
    print("\n" + "="*60)
    print("REAL-TIME PREDICTION DEMO")
    print("="*60)
    
    # Normal condition
    print("\n[TEST 1] Normal Operating Condition:")
    normal_reading = {
        'temperature': 85,
        'rpm': 2500,
        'vibration': 3.0,
        'oil_pressure': 45,
        'coolant_temp': 80,
        'speed': 25,
        'load': 50,
        'fuel_consumption': 1.25,
        'operating_hours': 2000
    }
    result = engine_model.predict_realtime(normal_reading)
    print(f"Prediction: {result['prediction']}")
    print(f"Failure Probability: {result['failure_probability']:.4f}")
    print(f"Risk Level: {result['risk_level']}")
    
    # Abnormal condition
    print("\n[TEST 2] Abnormal Operating Condition (High Risk):")
    abnormal_reading = {
        'temperature': 110,
        'rpm': 4800,
        'vibration': 9.5,
        'oil_pressure': 22,
        'coolant_temp': 102,
        'speed': 48,
        'load': 85,
        'fuel_consumption': 4.08,
        'operating_hours': 8500
    }
    result = engine_model.predict_realtime(abnormal_reading)
    print(f"Prediction: {result['prediction']}")
    print(f"Failure Probability: {result['failure_probability']:.4f}")
    print(f"Risk Level: {result['risk_level']}")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE - Models saved successfully!")
    print("="*60)


if __name__ == "__main__":
    main()