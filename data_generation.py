import numpy as np
import pandas as pd

def generate_synthetic_data(num_students=1000, random_seed=42):
    np.random.seed(random_seed)
    
    # 1. Independent features with natural distributions
    attendance_rate = np.clip(np.random.normal(85, 12, num_students), 0, 100)
    
    # Attentiveness depends non-linearly on attendance (squared penalty for low attendance)
    attentiveness_base = attendance_rate / 10
    attentiveness_score = np.clip(np.random.normal(attentiveness_base - ((100 - attendance_rate)/50)**2, 1.5, num_students), 1, 10).round(1)
    
    # Participation heavily rewards high attentiveness but drops off fast otherwise
    class_participation_score = np.clip(np.random.normal(attentiveness_score * 1.2 - 2, 2, num_students), 1, 10).round(1)
    
    # Lab completion is bimodal - students either finish most of it, or struggle a lot
    lab_comp_modes = np.random.choice([0, 1], size=num_students, p=[0.2, 0.8])
    lab_completion_rate = np.where(lab_comp_modes == 1, 
                                   np.random.normal(92, 8, num_students), 
                                   np.random.normal(40, 15, num_students))
    lab_completion_rate = np.clip(lab_completion_rate, 0, 100)
    
    # Lab errors spike exponentially if lab completion is low and attentiveness is low
    error_base = 10 - (lab_completion_rate / 10)
    interaction_penalty = ((10 - attentiveness_score) * 0.5)
    lab_error_rate = np.clip(np.random.normal(error_base + interaction_penalty, 2, num_students), 0, 10).round(1)
    
    # Peer collaboration
    peer_collaboration = np.clip(np.random.normal(class_participation_score * 0.7 + 3, 2, num_students), 1, 10).round(1)
    
    # 2. Complex Target Variable Generation
    norm_attendance = attendance_rate / 100
    norm_participation = class_participation_score / 10
    norm_lab_comp = lab_completion_rate / 100
    norm_lab_errors = 1 - (lab_error_rate / 10)  # Inverted so 0 errors = 1
    norm_peer = peer_collaboration / 10
    norm_attentive = attentiveness_score / 10
    
    # Non-linear scoring
    # - Synergistic effect between lab completion and low errors
    lab_synergy = norm_lab_comp * norm_lab_errors * 20  # Max 20 points
    
    # - Diminishing returns on attendance (just showing up isn't enough, but missing is bad)
    attendance_score = np.where(norm_attendance > 0.75, 5 + (norm_attendance - 0.75)*10, norm_attendance * 6.66) # Max ~7.5 points
    
    # - Participation and Attentiveness combo
    engagement_score = (norm_participation**1.5 + norm_attentive**1.2) * 8.75 # Max 17.5 points
    
    # - Peer collaboration is a flat bonus
    peer_score = norm_peer * 5 # Max 5 points
    
    # Base score out of 50
    base_score = lab_synergy + attendance_score + engagement_score + peer_score
    
    # Variable noise (heteroscedasticity): students with mid-range scores have more variance
    distance_from_mid = np.abs(base_score - 25) / 25
    noise_variance = 3 + (1 - distance_from_mid) * 3 
    noise = np.random.normal(0, noise_variance, num_students)
    
    internal_assessment_score = np.clip(base_score + noise, 0, 50).round(1)
    
    data = pd.DataFrame({
        'attendance_rate': attendance_rate.round(1),
        'class_participation_score': class_participation_score,
        'lab_completion_rate': lab_completion_rate.round(1),
        'lab_error_rate': lab_error_rate,
        'peer_collaboration': peer_collaboration,
        'attentiveness_score': attentiveness_score,
        'internal_assessment_score': internal_assessment_score
    })
    return data

if __name__ == '__main__':
    print("Generating synthetic student behavior data (Advanced Non-Linear Model)...")
    df = generate_synthetic_data(1500) # Increased data size for better ML training
    df.to_csv('student_behavior_data.csv', index=False)
    print("Data saved to 'student_behavior_data.csv'.")
    print(f"Sample data:\n{df.head()}")
