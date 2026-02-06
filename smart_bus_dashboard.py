import streamlit as st
import cv2
import numpy as np
import time
import math
import winsound

st.set_page_config(layout="wide")
st.title("🚍 Smart Bus Dashboard")

BUS_CAPACITY = 30
PIXEL_TO_METER = 0.035
ALERT_DISTANCE = 6.0  # 🔥 CHANGED to 6m ALERT threshold
SLEEP_THRESHOLD = 2.0
alarm_active = False

# Initialize variables
passenger_count = 0
direction = 0
prev_y = None
count_cooldown = 0
prev_gray = None
sleep_start_time = None

# Camera setup
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
time.sleep(2)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

GREEN_LINE = 200
RED_LINE = 350

def play_alarm():
    global alarm_active
    if not alarm_active:
        alarm_active = True
        try:
            winsound.Beep(1000, 500)
            winsound.Beep(800, 300)
            winsound.Beep(1200, 400)
        except:
            pass

def stop_alarm():
    global alarm_active
    alarm_active = False

# === TABS ===
tab1, tab2 = st.tabs(["📹 Live Dashboard (4 Screens)", "📊 Capacity Summary"])

# === TAB 1: 4-SCREEN LAYOUT ===
with tab1:
    st.markdown("## 🚌 Live Monitoring Dashboard")
    
    # TOP ROW - 2 columns
    top_left, top_right = st.columns(2)
    
    # BOTTOM ROW - 2 columns  
    bottom_left, bottom_right = st.columns(2)
    
    # === TOP LEFT: Male/Female Detection ===
    with top_left:
        st.header("👥 Gender Detection + Distance")
        frame_mf = st.empty()
    
    # === TOP RIGHT: Passenger Counter ===
    with top_right:
        st.header("🚪 Passenger Counter")
        frame_pc = st.empty()
    
    # === BOTTOM LEFT: Driver Fatigue ===
    with bottom_left:
        st.header("🚗 Driver Alertness")
        frame_driver = st.empty()
    
    # === BOTTOM RIGHT: Live Metrics Dashboard ===
    with bottom_right:
        st.header("📊 Live Status")
        metrics_dashboard = st.empty()

# === TAB 2: Capacity Summary ===
with tab2:
    st.header("📈 Capacity Overview")
    col1, col2, col3 = st.columns(3)
    summary_passengers = col1.empty()
    summary_free = col2.empty()
    summary_occupancy = col3.empty()
    summary_progress = st.progress(0)

# MAIN LOOP
while True:
    ret, frame = cap.read()
    if not ret: 
        time.sleep(0.1)
        continue
    
    # NO FLIP - Natural camera view
    frame = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    current_time = time.time()
    
    # === PASSENGER COUNTER LOGIC ===
    motion_y = None
    if prev_gray is not None:
        diff = cv2.absdiff(prev_gray, gray)
        _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            if cv2.contourArea(contour) > 3000:
                x, y, w, h = cv2.boundingRect(contour)
                motion_y = y + h//2
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), 2)
                break
        
        if motion_y is not None:
            cv2.circle(frame, (320, int(motion_y)), 10, (0, 0, 255), 3)
            
            if prev_y is not None:
                if motion_y > prev_y + 20:
                    direction = 1
                elif motion_y < prev_y - 20:
                    direction = -1
                else:
                    direction = 0
            
            # GREEN LINE ENTRY
            if direction == 1 and prev_y is not None:
                if prev_y < GREEN_LINE and motion_y >= GREEN_LINE:
                    if current_time - count_cooldown > 1.5:
                        passenger_count += 1
                        count_cooldown = current_time
            
            # RED LINE EXIT
            if direction == -1 and prev_y is not None:
                if prev_y > RED_LINE and motion_y <= RED_LINE:
                    if current_time - count_cooldown > 1.5:
                        passenger_count = max(0, passenger_count - 1)
                        count_cooldown = current_time
            
            prev_y = motion_y
    
    # Draw counter lines on passenger counter frame
    pc_frame = frame.copy()
    cv2.line(pc_frame, (0, GREEN_LINE), (640, GREEN_LINE), (0, 255, 0), 5)
    cv2.line(pc_frame, (0, RED_LINE), (640, RED_LINE), (0, 0, 255), 5)
    cv2.rectangle(pc_frame, (10, 10), (350, 80), (30, 30, 30), -1)
    cv2.putText(pc_frame, f"Passengers: {passenger_count}/30", (20, 45), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # === GENDER DETECTION + 6M DISTANCE ALERT ===
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    males = 0
    females = 0
    min_distance_m = float('inf')
    distance_violation = False
    
    mf_frame = frame.copy()
    for i, (x1,y1,w1,h1) in enumerate(faces):
        # Simple gender detection
        if w1/h1 > 0.78:
            males += 1
            color = (0, 0, 255)
            cv2.putText(mf_frame, "M", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        else:
            females += 1
            color = (200, 150, 255)
            cv2.putText(mf_frame, "F", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        cv2.rectangle(mf_frame, (x1,y1), (x1+w1,y1+h1), color, 3)
        
        # 🔥 DISTANCE CHECK - 6M ALERT THRESHOLD
        for j, (x2,y2,w2,h2) in enumerate(faces[i+1:]):
            # Calculate center points
            center1 = (x1 + w1//2, y1 + h1//2)
            center2 = (x2 + w2//2, y2 + h2//2)
            
            # Pixel distance to meters
            dist_pixels = np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
            dist_meters = dist_pixels * PIXEL_TO_METER
            
            if dist_meters < min_distance_m:
                min_distance_m = dist_meters
            
            # 🚨 6M ALERT - RED if < 6m
            if dist_meters < ALERT_DISTANCE:  
                distance_violation = True
                cv2.line(mf_frame, center1, center2, (0,0,255), 8)  # THICK RED
                cv2.putText(mf_frame, f"{dist_meters:.1f}m", 
                           ((center1[0]+center2[0])//2, (center1[1]+center2[1])//2 - 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
                
                # BIG ALERT BOX
                cv2.rectangle(mf_frame, (10, 400), (630, 470), (0,0,50), -1)
                cv2.putText(mf_frame, f"🚨 ALERT: {dist_meters:.1f}m - TOO CLOSE!", (20, 440), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)
            else:
                # Safe distance - Green line
                cv2.line(mf_frame, center1, center2, (0,255,0), 2)
                cv2.putText(mf_frame, f"{dist_meters:.1f}m", 
                           ((center1[0]+center2[0])//2, (center1[1]+center2[1])//2 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    
    # Status display
    light_color = (0,0,255) if distance_violation else (0,255,0)
    cv2.circle(mf_frame, (30, 30), 25, light_color, -1)
    cv2.putText(mf_frame, f"M:{males} F:{females}", (70, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    cv2.putText(mf_frame, f"Min: {min_distance_m:.1f}m", (70, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, light_color, 2)
    cv2.putText(mf_frame, f"Alert: <{ALERT_DISTANCE}m", (70, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    
    # === DRIVER FATIGUE ===
    driver_frame = frame.copy()
    eyes = eye_cascade.detectMultiScale(gray, 1.3, 5)
    
    if len(eyes) >= 2:
        for (ex,ey,ew,eh) in eyes:
            cv2.rectangle(driver_frame, (ex,ey), (ex+ew,ey+eh), (0,255,0), 2)
        if sleep_start_time is not None:
            sleep_start_time = None
            stop_alarm()
        cv2.putText(driver_frame, "AWAKE ✅", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)
    else:
        if sleep_start_time is None:
            sleep_start_time = current_time
        elif current_time - sleep_start_time > SLEEP_THRESHOLD:
            cv2.putText(driver_frame, "ASLEEP! 🚨", (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 5)
            cv2.rectangle(driver_frame, (0,0), (640,480), (0,0,50), 100)
            play_alarm()
        else:
            elapsed = current_time - sleep_start_time
            cv2.putText(driver_frame, f"Eyes closing {elapsed:.1f}s", (10, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 3)
    
    # === LIVE METRICS DASHBOARD ===
    metrics_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    metrics_frame.fill(30)
    
    occupancy_pct = min(100, passenger_count/BUS_CAPACITY*100)
    
    # Big numbers
    cv2.putText(metrics_frame, f"PASSENGERS", (150, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    cv2.putText(metrics_frame, str(passenger_count), (200, 140), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0,255,0), 5)
    
    cv2.putText(metrics_frame, f"VACANT SEATS", (120, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    cv2.putText(metrics_frame, str(BUS_CAPACITY - passenger_count), (180, 280), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0,255,255), 5)
    
    cv2.putText(metrics_frame, f"OCCUPANCY", (160, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    cv2.putText(metrics_frame, f"{occupancy_pct:.0f}%", (170, 420), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255,255,0), 4)
    
    # === DISPLAY FRAMES ===
    with tab1:
        frame_mf.image(mf_frame, channels="BGR", use_column_width=True)
        frame_pc.image(pc_frame, channels="BGR", use_column_width=True)
        frame_driver.image(driver_frame, channels="BGR", use_column_width=True)
        metrics_dashboard.image(metrics_frame, channels="BGR", use_column_width=True)
    
    # === SUMMARY TAB ===
    with tab2:
        occupancy_pct = min(100, passenger_count/BUS_CAPACITY*100)
        summary_passengers.metric("👥 Passengers", passenger_count)
        summary_free.metric("🪑 Vacant Seats", BUS_CAPACITY - passenger_count)
        summary_occupancy.metric("📊 Capacity", f"{occupancy_pct:.0f}%")
        summary_progress.progress(occupancy_pct/100)
    
    prev_gray = gray.copy()
    time.sleep(0.05)

cap.release()
cv2.destroyAllWindows()
