import cv2
import mediapipe as mp
import pyttsx3
import streamlit as st
import pandas as pd
import plotly.express as px
import json
import smtplib
import os
from email.message import EmailMessage
from datetime import datetime
from scipy.spatial import distance
from sklearn.linear_model import LinearRegression
import numpy as np
from cryptography.fernet import Fernet
import hashlib
import sqlite3
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize text-to-speech engine
engine = pyttsx3.init()
engine.setProperty("rate", 150)

# Mediapipe face detection and landmarks
mp_face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)

# Email Config
EMAIL_SENDER = os.getenv("EMAIL_SENDER")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD")

# Encryption Setup (Using an environment variable to store key securely)
key = os.getenv("ENCRYPTION_KEY", Fernet.generate_key())  # Fallback to generate new if not set
cipher_suite = Fernet(key)

# SQLite DB setup
conn = sqlite3.connect("focus_tracker.db")
cursor = conn.cursor()

# Create table if it doesn't exist
cursor.execute('''CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY,
    email TEXT UNIQUE,
    user_name TEXT
)''')

cursor.execute('''CREATE TABLE IF NOT EXISTS focus_sessions (
    session_id INTEGER PRIMARY KEY,
    user_id INTEGER,
    focus_score INTEGER,
    timestamp TEXT,
    FOREIGN KEY(user_id) REFERENCES users(user_id)
)''')

# Function to hash email for privacy
def hash_email(email):
    return hashlib.sha256(email.encode()).hexdigest()

# Function to encrypt data
def encrypt_data(data):
    return cipher_suite.encrypt(data.encode())

# Function to decrypt data
def decrypt_data(encrypted_data):
    return cipher_suite.decrypt(encrypted_data).decode()

# Function to send email reminder
def send_email(subject, message, user_email):
    try:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = EMAIL_SENDER
        msg["To"] = user_email
        msg.set_content(message)

        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(EMAIL_SENDER, EMAIL_PASSWORD)
            server.send_message(msg)
    except Exception as e:
        print(f"Email error: {e}")

# Calculate Eye Aspect Ratio (EAR)
def eye_aspect_ratio(eye_points):
    A = distance.euclidean(eye_points[1], eye_points[5])
    B = distance.euclidean(eye_points[2], eye_points[4])
    C = distance.euclidean(eye_points[0], eye_points[3])
    return (A + B) / (2.0 * C)

# Calculate Mouth Aspect Ratio (MAR)
def mouth_aspect_ratio(mouth_points):
    if len(mouth_points) < 18:
        return 0  # Return 0 if not enough points detected

    A = distance.euclidean(mouth_points[13], mouth_points[14])  # Vertical distance
    B = distance.euclidean(mouth_points[11], mouth_points[17])  # Vertical distance
    C = distance.euclidean(mouth_points[0], mouth_points[6])    # Horizontal distance

    return (A + B) / (2.0 * C)

# Speak alerts
def speak(text):
    engine.say(text)
    engine.runAndWait()

# Predict break time based on focus history
def predict_break_time(user_id):
    cursor.execute('SELECT * FROM focus_sessions WHERE user_id = ?', (user_id,))
    history = cursor.fetchall()

    if len(history) < 5:
        return 10
    
    X = np.array([i for i in range(len(history))]).reshape(-1, 1)
    y = np.array([session[2] for session in history])  # Focus score from database
    model = LinearRegression()
    model.fit(X, y)
    predicted_focus = model.predict([[len(history)]])[0]
    
    if predicted_focus < 50:
        return 15
    elif predicted_focus < 75:
        return 10
    else:
        return 5

# Streamlit UI
st.markdown("### AI-Powered Study Timer with Focus Tracking 📊")
user_email = st.text_input("Enter your email for personalized reminders:")

# Fetch or register user
cursor.execute("SELECT * FROM users WHERE email = ?", (user_email,))
user_data = cursor.fetchone()

if user_data:
    user_id, email, user_name = user_data
    st.markdown(f"Welcome back, {user_name}!")
else:
    user_name = st.text_input("Enter your name:")
    if user_name:
        cursor.execute("INSERT INTO users (email, user_name) VALUES (?, ?)", (user_email, user_name))
        conn.commit()
        cursor.execute("SELECT * FROM users WHERE email = ?", (user_email,))
        user_data = cursor.fetchone()
        user_id, email, user_name = user_data
        st.markdown(f"Welcome, {user_name}!")
    else:
        st.warning("Please enter a valid name.")

study_duration = st.slider("Study Duration (minutes)", 10, 90, 50)
consent = st.checkbox("I agree to receive email reminders for breaks.")
if not consent:
    st.warning("You must agree to receive email reminders.")

recommended_break = predict_break_time(user_id)
st.markdown(f" 🧠 AI Recommendation: **{recommended_break}-minute break** based on your past focus trends!")

run_detection = st.button("Start Monitoring")

if run_detection:
    cap = cv2.VideoCapture(0)
    fatigue_count = 0
    yawn_count = 0
    focus_score = 100
    focus_data = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = mp_face_mesh.process(rgb_frame)
        
        # Reduce face detection frequency for performance (every 3 frames)
        if results.multi_face_landmarks and len(focus_data) % 3 == 0:
            for landmarks in results.multi_face_landmarks:
                landmarks = landmarks.landmark

                left_eye = [(landmarks[i].x * frame.shape[1], landmarks[i].y * frame.shape[0]) for i in [33, 160, 158, 133, 153, 144]]
                right_eye = [(landmarks[i].x * frame.shape[1], landmarks[i].y * frame.shape[0]) for i in [362, 385, 387, 263, 373, 380]]
                mouth = [(landmarks[i].x * frame.shape[1], landmarks[i].y * frame.shape[0]) for i in [61, 291, 81, 178, 13, 14, 17]]

                avg_ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
                mar = mouth_aspect_ratio(mouth)
                
                if avg_ear < 0.25:
                    fatigue_count += 1
                    focus_score -= 0.5  # Gradual decay
                    if fatigue_count >= 5:
                        st.warning("⚠️ You look tired! Take a break.")
                        speak("Warning! You are looking tired. Please take a break.")
                else:
                    fatigue_count = 0
                
                if mar > 0.6:
                    yawn_count += 1
                    focus_score -= 1.0  # Gradual decay
                    if yawn_count >= 5:
                        st.warning("⚠️ You are yawning frequently! Time for a longer break.")
                        speak("Alert! You are yawning too much. It's time for a break.")
                else:
                    yawn_count = 0

        focus_data.append({"Time": len(focus_data), "Focus Score": max(0, focus_score)})
        st.subheader(f"🎯 Focus Score: {max(0, focus_score)} / 100")
        df = pd.DataFrame(focus_data)
        fig = px.line(df, x="Time", y="Focus Score", title="📈 Focus Score Over Time", markers=True)
        st.plotly_chart(fig, use_container_width=True)

        if focus_score < 50:
            st.error(f"🚨 Your focus score is too low! Take a **{recommended_break}-minute break.**")
            speak(f"Alert! Your focus level is low. Take a {recommended_break}-minute break now.")
            if consent:
                send_email("⏳ Study Break Reminder", f"Your focus score is low. Take a {recommended_break}-minute break now!", user_email)

        cv2.imshow("Focus Tracker", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    cursor.execute("INSERT INTO focus_sessions (user_id, focus_score, timestamp) VALUES (?, ?, ?)",
                   (user_id, focus_score, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()  # Close the database connection

st.markdown("## 📊 Focus History")
cursor.execute("SELECT * FROM focus_sessions WHERE user_id = ?", (user_id,))
focus_sessions = cursor.fetchall()
if focus_sessions:
    for session in focus_sessions:
        st.markdown(f"**Session Date:** {session[3]}")
        st.markdown(f"**Focus Score:** {session[2]} / 100")
else:
    st.info("No past focus data found.")
