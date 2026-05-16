import os
os.environ["GLOG_minloglevel"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import (FaceLandmarker,
                                            FaceLandmarkerOptions,
                                            RunningMode)
import pygame
import time
import csv
import json
import tensorflow as tf
from datetime import datetime
from collections import deque
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import threading
from voice_alert import VoiceAlert

# ══════════════════════════════════════════════════════════════════════════════
#  LOAD MODELS
# ══════════════════════════════════════════════════════════════════════════════
print("Loading models...")
lstm_model   = tf.keras.models.load_model("fatigue_lstm_model.h5")
cnn_model    = tf.keras.models.load_model("best_eye_model.h5")
scaler_mean  = np.load("scaler_mean.npy")
scaler_scale = np.load("scaler_scale.npy")
voice        = VoiceAlert()
print("All models loaded!")

SEQ_LEN        = 30
FATIGUE_LABELS = {0: "Alert", 1: "Mild Fatigue", 2: "Severe Fatigue"}

# ══════════════════════════════════════════════════════════════════════════════
#  SOUND
# ══════════════════════════════════════════════════════════════════════════════
pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)

def make_beep(frequency=1000, duration=0.5, volume=0.9):
    sample_rate = 44100
    samples     = int(sample_rate * duration)
    t    = np.linspace(0, duration, samples, False)
    wave = (np.sin(2 * np.pi * frequency * t) * volume * 32767).astype(np.int16)
    wave = np.column_stack([wave, wave])
    return pygame.sndarray.make_sound(wave)

beep_sounds = {1: make_beep(600,0.3), 2: make_beep(900,0.5), 3: make_beep(1200,0.8)}

# ══════════════════════════════════════════════════════════════════════════════
#  DRIVER PROFILES  (saved to drivers.json)
# ══════════════════════════════════════════════════════════════════════════════
PROFILES_FILE = "drivers.json"

def load_profiles():
    if os.path.exists(PROFILES_FILE):
        with open(PROFILES_FILE, "r") as f:
            return json.load(f)
    return {}

def save_profiles(profiles):
    with open(PROFILES_FILE, "w") as f:
        json.dump(profiles, f, indent=4)

def get_initials(name):
    parts = name.strip().split()
    if len(parts) >= 2:
        return (parts[0][0] + parts[-1][0]).upper()
    return name[:2].upper()

# ══════════════════════════════════════════════════════════════════════════════
#  LANDMARK INDICES
# ══════════════════════════════════════════════════════════════════════════════
LEFT_EYE     = [362, 385, 387, 263, 373, 380]
RIGHT_EYE    = [33,  160, 158, 133, 153, 144]
MOUTH_TOP    = 13;  MOUTH_BOTTOM = 14
MOUTH_LEFT   = 78;  MOUTH_RIGHT  = 308
NOSE_TIP     = 4;   CHIN         = 152
L_EYE_CORNER = 263; R_EYE_CORNER = 33
L_MOUTH      = 287; R_MOUTH      = 57

EAR_THRESHOLD   = 0.25
FRAME_THRESHOLD = 20
MAR_THRESHOLD   = 0.5
YAWN_THRESHOLD  = 15
PITCH_THRESHOLD = 15
BEEP_COOLDOWN   = 2.0

# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════
def eye_aspect_ratio(landmarks, indices, w, h):
    pts = [(landmarks[i].x*w, landmarks[i].y*h) for i in indices]
    A = np.linalg.norm(np.array(pts[1])-np.array(pts[5]))
    B = np.linalg.norm(np.array(pts[2])-np.array(pts[4]))
    C = np.linalg.norm(np.array(pts[0])-np.array(pts[3]))
    return (A+B)/(2.0*C) if C>0 else 0.3

def mouth_aspect_ratio(landmarks, w, h):
    top   = np.array([landmarks[MOUTH_TOP].x*w,    landmarks[MOUTH_TOP].y*h   ])
    bot   = np.array([landmarks[MOUTH_BOTTOM].x*w, landmarks[MOUTH_BOTTOM].y*h])
    left  = np.array([landmarks[MOUTH_LEFT].x*w,   landmarks[MOUTH_LEFT].y*h  ])
    right = np.array([landmarks[MOUTH_RIGHT].x*w,  landmarks[MOUTH_RIGHT].y*h ])
    v = np.linalg.norm(top-bot); h_ = np.linalg.norm(left-right)
    return v/h_ if h_>0 else 0.2

def get_head_pose(landmarks, w, h):
    ip = np.array([
        [landmarks[NOSE_TIP].x*w,      landmarks[NOSE_TIP].y*h     ],
        [landmarks[CHIN].x*w,          landmarks[CHIN].y*h         ],
        [landmarks[L_EYE_CORNER].x*w,  landmarks[L_EYE_CORNER].y*h ],
        [landmarks[R_EYE_CORNER].x*w,  landmarks[R_EYE_CORNER].y*h ],
        [landmarks[L_MOUTH].x*w,       landmarks[L_MOUTH].y*h      ],
        [landmarks[R_MOUTH].x*w,       landmarks[R_MOUTH].y*h      ],
    ], dtype=np.float64)
    mp_ = np.array([[0,0,0],[0,-63.6,-12.5],[-43.3,32.7,-26],
                    [43.3,32.7,-26],[-28.9,-28.9,-24.1],[28.9,-28.9,-24.1]])
    cam = np.array([[w,0,w/2],[0,w,h/2],[0,0,1]], dtype=np.float64)
    ok, rv, _ = cv2.solvePnP(mp_, ip, cam, np.zeros((4,1)),
                              flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok: return 0.0, 0.0
    rm, _ = cv2.Rodrigues(rv)
    a, *_ = cv2.RQDecomp3x3(rm)
    return a[0], a[1]

def cnn_eye_state(frame, landmarks, w, h):
    xs  = [int(landmarks[i].x*w) for i in LEFT_EYE+RIGHT_EYE]
    ys  = [int(landmarks[i].y*h) for i in LEFT_EYE+RIGHT_EYE]
    x1,y1 = max(0,min(xs)-15), max(0,min(ys)-15)
    x2,y2 = min(w,max(xs)+15), min(h,max(ys)+15)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0: return 1.0
    roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi = cv2.resize(roi,(24,24)).reshape(1,24,24,1)/255.0
    return float(cnn_model.predict(roi, verbose=0)[0][0])

def predict_fatigue(seq_buf):
    if len(seq_buf) < SEQ_LEN: return 0, 1.0
    seq  = (np.array(list(seq_buf)[-SEQ_LEN:])-scaler_mean)/scaler_scale
    prob = lstm_model.predict(seq.reshape(1,SEQ_LEN,4), verbose=0)[0]
    return int(np.argmax(prob)), float(np.max(prob))

def get_score(fc, yc, hn, cnn):
    return int(min(
        min(fc/FRAME_THRESHOLD*40,40) +
        min(yc*10,25) +
        (15 if hn else 0) +
        max(0,(0.5-cnn)*40), 100))

def get_alert_level(score, fl):
    if score>=80 or fl==2: return 3
    if score>=60 or fl==1: return 2
    if score>=30:          return 1
    return 0

# ══════════════════════════════════════════════════════════════════════════════
#  SHARED STATE
# ══════════════════════════════════════════════════════════════════════════════
state = {
    "running":True, "frame":None,
    "ear":0.0, "mar":0.0, "pitch":0.0,
    "score":0, "yawn_count":0,
    "alert_level":0, "alert_reason":"None",
    "fatigue_label":0, "fatigue_conf":1.0,
    "cnn_pred":1.0, "blink_rate":0,
    "session_time":"00:00",
    "score_history":deque(maxlen=200),
    "total_alerts":0, "driver":{}
}

latest_result = None

def on_result(result, output_image, timestamp_ms):
    global latest_result
    latest_result = result

mp_options = FaceLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=r"C:\Users\Pooja C\Downloads\Real-time-Drowsiness-detector-main\Real-time-Drowsiness-detector-main\face_landmarker.task"
    ),
    running_mode=RunningMode.LIVE_STREAM, num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    output_face_blendshapes=False,
    result_callback=on_result
)

# ══════════════════════════════════════════════════════════════════════════════
#  CAMERA THREAD
# ══════════════════════════════════════════════════════════════════════════════
def camera_thread():
    global latest_result
    driver       = state["driver"]
    log_filename = (f"session_{driver.get('username','unknown')}_"
                    f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    log_file     = open(log_filename, 'w', newline='')
    cw           = csv.writer(log_file)
    cw.writerow(["timestamp","session_sec","EAR","MAR","pitch",
                 "cnn_pred","yawn_count","score","alert_level",
                 "fatigue_label","fatigue_text","alert_reason"])

    fc=0; yawn_c=0; yawn_n=0; beep_t=0
    log_c=0; lstm_c=0; fl=0; fc_=1.0
    cnn=1.0; ewc=False; bc=0; bt=time.time(); br=0
    seq=deque(maxlen=SEQ_LEN); sh=deque(maxlen=200)
    t0=datetime.now(); alerts=0
    da=False; ya=False; hn=False
    avg_ear=0.3; mar=0.2; pitch=0.0; score=0
    al=0; ar="None"

    name = driver.get("username","Driver")
    voice._speak(f"Welcome {name}. Drowsiness monitoring started. Drive safely.")

    cap = cv2.VideoCapture(0)

    with FaceLandmarker.create_from_options(mp_options) as lm_det:
        while state["running"] and cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            h, w = frame.shape[:2]
            ts   = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            lm_det.detect_async(
                mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)), ts)

            if latest_result and latest_result.face_landmarks:
                lm = latest_result.face_landmarks[0]

                le = eye_aspect_ratio(lm, LEFT_EYE,  w, h)
                re = eye_aspect_ratio(lm, RIGHT_EYE, w, h)
                avg_ear = (le+re)/2.0

                if avg_ear < EAR_THRESHOLD:
                    fc += 1; da = fc >= FRAME_THRESHOLD
                else:
                    fc = 0; da = False

                if avg_ear < EAR_THRESHOLD and not ewc: ewc=True
                elif avg_ear >= EAR_THRESHOLD and ewc:
                    bc+=1; ewc=False
                if time.time()-bt >= 60:
                    br=bc; bc=0; bt=time.time()

                mar_v = mouth_aspect_ratio(lm, w, h)
                if mar_v > MAR_THRESHOLD:
                    yawn_c += 1
                    if yawn_c == YAWN_THRESHOLD:
                        yawn_n += 1; ya=True
                else:
                    if yawn_c >= YAWN_THRESHOLD: ya=False
                    yawn_c = 0
                mar = mar_v

                pv, _ = get_head_pose(lm, w, h)
                hn = pv < -PITCH_THRESHOLD; pitch=pv

                lstm_c += 1
                if lstm_c % 5 == 0:
                    cnn = cnn_eye_state(frame, lm, w, h)

                score = get_score(fc, yawn_n, hn, cnn)
                sh.append(score)
                seq.append([avg_ear, mar, pitch, score])
                if lstm_c % 10 == 0:
                    fl, fc_ = predict_fatigue(seq)

                al = get_alert_level(score, fl)
                ar = "None"
                if da:      ar="Eyes closed too long"
                elif yawn_n>=3: ar="Too many yawns"
                elif hn:    ar="Head nodding"
                elif fl==2: ar="Severe fatigue"
                elif score>=30: ar="Drowsiness building"

                if al > 0:
                    alerts += 1
                    ct = time.time()
                    if ct-beep_t > BEEP_COOLDOWN/al:
                        beep_sounds[min(al,3)].play()
                        beep_t = ct

                voice.update(score, al, fl, yawn_n, hn, ar)

                # Draw
                ec = (0,0,255) if da else (0,255,0)
                mc = (0,0,255) if ya else (0,255,0)
                for i in LEFT_EYE+RIGHT_EYE:
                    cv2.circle(frame,(int(lm[i].x*w),int(lm[i].y*h)),2,ec,-1)
                for i in [MOUTH_TOP,MOUTH_BOTTOM,MOUTH_LEFT,MOUTH_RIGHT]:
                    cv2.circle(frame,(int(lm[i].x*w),int(lm[i].y*h)),3,mc,-1)

                bl = min(int((score/100)*(w-20)),w-20)
                bc2= (0,255,0) if score<30 else (0,165,255) if score<60 else (0,0,255)
                cv2.rectangle(frame,(10,h-25),(w-10,h-8),(40,40,40),-1)
                cv2.rectangle(frame,(10,h-25),(10+bl,h-8),bc2,-1)

                if al > 0:
                    cfg={1:("CAUTION",(0,120,60)),
                         2:("WARNING",(0,80,180)),
                         3:("CRITICAL",(0,0,200))}
                    msg,col=cfg[al]
                    ov=frame.copy()
                    cv2.rectangle(ov,(0,h//2-45),(w,h//2+45),col,-1)
                    cv2.addWeighted(ov,0.7,frame,0.3,0,frame)
                    cv2.putText(frame,f"{msg}: {ar}",
                                (20,h//2+12),cv2.FONT_HERSHEY_SIMPLEX,
                                0.85,(255,255,255),2)

                log_c += 1
                if log_c % 10 == 0:
                    el=round((datetime.now()-t0).total_seconds(),1)
                    cw.writerow([datetime.now().strftime('%H:%M:%S'),
                                 el,round(avg_ear,4),round(mar,4),
                                 round(pitch,2),round(cnn,3),yawn_n,
                                 score,al,fl,FATIGUE_LABELS[fl],ar])
            else:
                cv2.putText(frame,"No face detected",(20,40),
                            cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,165,255),2)

            el   = int((datetime.now()-t0).total_seconds())
            m,s  = divmod(el,60)
            state.update({
                "frame":frame.copy(),"ear":round(avg_ear,3),
                "mar":round(mar,3),"pitch":round(pitch,1),
                "score":score,"yawn_count":yawn_n,
                "alert_level":al,"alert_reason":ar,
                "fatigue_label":fl,"fatigue_conf":round(fc_*100,1),
                "cnn_pred":round(cnn,3),"blink_rate":br,
                "session_time":f"{m:02d}:{s:02d}",
                "score_history":sh.copy(),"total_alerts":alerts
            })

    cap.release(); log_file.close()

    # Save session to profile
    profiles = load_profiles()
    uname = driver.get("username","")
    if uname in profiles:
        profiles[uname]["total_sessions"] = \
            profiles[uname].get("total_sessions",0)+1
        profiles[uname]["total_alerts"] = \
            profiles[uname].get("total_alerts",0)+alerts
        profiles[uname]["last_session"] = \
            datetime.now().strftime("%Y-%m-%d %H:%M")
        profiles[uname]["last_score"] = score
        save_profiles(profiles)

    voice._speak(f"Session ended. Stay safe {name}. Please rest well.")
    print(f"Session saved to {log_filename}")

# ══════════════════════════════════════════════════════════════════════════════
#  SCREEN 1 — LOGIN
# ══════════════════════════════════════════════════════════════════════════════
class LoginScreen:
    def __init__(self, root, on_login):
        self.root     = root
        self.on_login = on_login
        self.profiles = load_profiles()
        self._build()

    def _build(self):
        self.root.title("Driver Drowsiness System — Login")
        self.root.geometry("520x640")
        self.root.configure(bg="#1a1a2e")
        self.root.resizable(False, False)

        # Clear window
        for w in self.root.winfo_children():
            w.destroy()

        # Logo area
        logo = tk.Frame(self.root, bg="#16213e", pady=30)
        logo.pack(fill=tk.X)
        tk.Label(logo, text="🚗", font=("Arial",40),
                 bg="#16213e").pack()
        tk.Label(logo,
                 text="Driver Drowsiness Monitor",
                 font=("Arial",18,"bold"),
                 fg="#e94560", bg="#16213e").pack()
        tk.Label(logo,
                 text="Cognitive Aware AI System",
                 font=("Arial",11),
                 fg="#a8a8b3", bg="#16213e").pack()

        # Form card
        card = tk.Frame(self.root, bg="#16213e",
                        padx=40, pady=30)
        card.pack(fill=tk.BOTH, expand=True,
                  padx=30, pady=20)

        tk.Label(card, text="Driver Login",
                 font=("Arial",15,"bold"),
                 fg="white", bg="#16213e").pack(anchor=tk.W,pady=(0,20))

        # Username
        tk.Label(card, text="Full Name",
                 font=("Arial",10),
                 fg="#a8a8b3", bg="#16213e").pack(anchor=tk.W)
        self.name_var = tk.StringVar()
        name_entry = tk.Entry(card, textvariable=self.name_var,
                              font=("Arial",13),
                              bg="#0f3460", fg="white",
                              insertbackground="white",
                              relief=tk.FLAT, bd=8)
        name_entry.pack(fill=tk.X, pady=(4,14))
        name_entry.focus()

        # Age
        tk.Label(card, text="Age",
                 font=("Arial",10),
                 fg="#a8a8b3", bg="#16213e").pack(anchor=tk.W)
        self.age_var = tk.StringVar()
        tk.Entry(card, textvariable=self.age_var,
                 font=("Arial",13),
                 bg="#0f3460", fg="white",
                 insertbackground="white",
                 relief=tk.FLAT, bd=8).pack(fill=tk.X, pady=(4,14))

        # License
        tk.Label(card, text="License Number",
                 font=("Arial",10),
                 fg="#a8a8b3", bg="#16213e").pack(anchor=tk.W)
        self.lic_var = tk.StringVar()
        tk.Entry(card, textvariable=self.lic_var,
                 font=("Arial",13),
                 bg="#0f3460", fg="white",
                 insertbackground="white",
                 relief=tk.FLAT, bd=8).pack(fill=tk.X, pady=(4,20))

        # Login button
        tk.Button(card,
                  text="→  Start Session",
                  font=("Arial",13,"bold"),
                  fg="white", bg="#e94560",
                  relief=tk.FLAT, cursor="hand2",
                  pady=10,
                  command=self._login).pack(fill=tk.X)

        # Divider
        tk.Label(card, text="── or select returning driver ──",
                 font=("Arial",9),
                 fg="#a8a8b3", bg="#16213e").pack(pady=(20,8))

        # Returning drivers
        if self.profiles:
            pf = tk.Frame(card, bg="#16213e")
            pf.pack(fill=tk.X)
            for uname, info in list(self.profiles.items())[:4]:
                self._driver_chip(pf, uname, info)
        else:
            tk.Label(card, text="No saved profiles yet.",
                     font=("Arial",9),
                     fg="#555", bg="#16213e").pack()

    def _driver_chip(self, parent, uname, info):
        chip = tk.Frame(parent, bg="#0f3460",
                        cursor="hand2", padx=10, pady=8)
        chip.pack(fill=tk.X, pady=3)

        initials = get_initials(uname)
        av = tk.Label(chip, text=initials,
                      font=("Arial",12,"bold"),
                      fg="white", bg="#e94560",
                      width=3, height=1)
        av.pack(side=tk.LEFT, padx=(0,10))

        info_frame = tk.Frame(chip, bg="#0f3460")
        info_frame.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Label(info_frame, text=uname,
                 font=("Arial",11,"bold"),
                 fg="white", bg="#0f3460").pack(anchor=tk.W)
        sessions = info.get("total_sessions",0)
        last     = info.get("last_session","Never")
        tk.Label(info_frame,
                 text=f"Sessions: {sessions}  |  Last: {last}",
                 font=("Arial",8),
                 fg="#a8a8b3", bg="#0f3460").pack(anchor=tk.W)

        chip.bind("<Button-1>", lambda e: self._quick_login(uname, info))
        for w in chip.winfo_children():
            w.bind("<Button-1>", lambda e: self._quick_login(uname, info))
        for w in info_frame.winfo_children():
            w.bind("<Button-1>", lambda e: self._quick_login(uname, info))

    def _quick_login(self, uname, info):
        driver = {
            "username": uname,
            "age"     : info.get("age","--"),
            "license" : info.get("license","--"),
        }
        self.on_login(driver)

    def _login(self):
        name = self.name_var.get().strip()
        age  = self.age_var.get().strip()
        lic  = self.lic_var.get().strip()

        if not name:
            messagebox.showerror("Missing Info","Please enter your full name.")
            return
        if not age.isdigit():
            messagebox.showerror("Invalid Age","Please enter a valid age.")
            return
        if not lic:
            messagebox.showerror("Missing Info","Please enter your license number.")
            return

        driver = {"username":name, "age":age, "license":lic}

        # Save profile
        profiles = load_profiles()
        profiles[name] = {
            "age"           : age,
            "license"       : lic,
            "total_sessions": profiles.get(name,{}).get("total_sessions",0),
            "total_alerts"  : profiles.get(name,{}).get("total_alerts",0),
            "last_session"  : datetime.now().strftime("%Y-%m-%d %H:%M"),
            "last_score"    : 0
        }
        save_profiles(profiles)
        self.on_login(driver)

# ══════════════════════════════════════════════════════════════════════════════
#  SCREEN 2 — DRIVER PROFILE
# ══════════════════════════════════════════════════════════════════════════════
class ProfileScreen:
    def __init__(self, root, driver, on_start, on_back):
        self.root     = root
        self.driver   = driver
        self.on_start = on_start
        self.on_back  = on_back
        self._build()

    def _build(self):
        self.root.title("Driver Profile")
        self.root.geometry("520x640")
        self.root.configure(bg="#1a1a2e")

        for w in self.root.winfo_children():
            w.destroy()

        profiles = load_profiles()
        info     = profiles.get(self.driver["username"],{})

        # Header
        hdr = tk.Frame(self.root, bg="#16213e", pady=25)
        hdr.pack(fill=tk.X)

        # Avatar circle
        av_frame = tk.Frame(hdr, bg="#16213e")
        av_frame.pack()
        initials = get_initials(self.driver["username"])
        tk.Label(av_frame, text=initials,
                 font=("Arial",32,"bold"),
                 fg="white", bg="#e94560",
                 width=3, relief=tk.FLAT,
                 padx=10, pady=10).pack()

        tk.Label(hdr, text=self.driver["username"],
                 font=("Arial",18,"bold"),
                 fg="white", bg="#16213e").pack(pady=(10,2))
        tk.Label(hdr,
                 text=f"Age: {self.driver['age']}  |  "
                      f"License: {self.driver['license']}",
                 font=("Arial",10),
                 fg="#a8a8b3", bg="#16213e").pack()

        # Stats cards
        stats = tk.Frame(self.root, bg="#1a1a2e")
        stats.pack(fill=tk.X, padx=20, pady=20)

        stats_data = [
            ("Total Sessions",
             str(info.get("total_sessions",0)), "#00d4aa"),
            ("Total Alerts",
             str(info.get("total_alerts",0)),   "#e94560"),
            ("Last Session",
             info.get("last_session","First time!"), "#f5a623"),
            ("Last Score",
             f"{info.get('last_score',0)}%",    "#a8a8b3"),
        ]
        for i, (label, value, color) in enumerate(stats_data):
            row = i // 2; col = i % 2
            sc = tk.Frame(stats, bg="#16213e", padx=15, pady=12)
            sc.grid(row=row, column=col, padx=6, pady=6, sticky="nsew")
            stats.columnconfigure(col, weight=1)
            tk.Label(sc, text=label,
                     font=("Arial",9),
                     fg="#a8a8b3", bg="#16213e").pack()
            tk.Label(sc, text=value,
                     font=("Arial",14,"bold"),
                     fg=color, bg="#16213e").pack()

        # Tips based on history
        tip_frame = tk.Frame(self.root, bg="#0f3460",
                             padx=20, pady=15)
        tip_frame.pack(fill=tk.X, padx=20, pady=(0,10))

        total_alerts = info.get("total_alerts",0)
        last_score   = info.get("last_score",0)

        if total_alerts == 0:
            tip = "💡 Great record! You have no previous alerts. Stay safe!"
            tip_color = "#00d4aa"
        elif last_score > 60:
            tip = ("⚠ Your last session had high drowsiness. "
                   "Make sure you are well rested before driving.")
            tip_color = "#e94560"
        elif total_alerts > 10:
            tip = ("🔔 You have had frequent alerts. "
                   "Consider taking regular breaks every 2 hours.")
            tip_color = "#f5a623"
        else:
            tip = ("✓ Looking good! Remember to take breaks "
                   "every 2 hours for safe driving.")
            tip_color = "#00d4aa"

        tk.Label(tip_frame, text="Safety Tip",
                 font=("Arial",9,"bold"),
                 fg="#a8a8b3", bg="#0f3460").pack(anchor=tk.W)
        tk.Label(tip_frame, text=tip,
                 font=("Arial",10),
                 fg=tip_color, bg="#0f3460",
                 wraplength=440, justify=tk.LEFT).pack(anchor=tk.W, pady=(4,0))

        # Buttons
        btn_frame = tk.Frame(self.root, bg="#1a1a2e")
        btn_frame.pack(fill=tk.X, padx=20, pady=10)

        tk.Button(btn_frame,
                  text="← Back",
                  font=("Arial",11),
                  fg="#a8a8b3", bg="#16213e",
                  relief=tk.FLAT, cursor="hand2",
                  pady=10, command=self.on_back).pack(
                      side=tk.LEFT, fill=tk.X, expand=True, padx=(0,6))

        tk.Button(btn_frame,
                  text="🚗  Start Monitoring",
                  font=("Arial",13,"bold"),
                  fg="white", bg="#e94560",
                  relief=tk.FLAT, cursor="hand2",
                  pady=10, command=self.on_start).pack(
                      side=tk.LEFT, fill=tk.X, expand=True)

# ══════════════════════════════════════════════════════════════════════════════
#  SCREEN 3 — MONITORING DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
class MonitorScreen:
    def __init__(self, root, driver, on_stop):
        self.root    = root
        self.driver  = driver
        self.on_stop = on_stop
        self._build()
        self._update()

    def _build(self):
        self.root.title(
            f"Monitoring — {self.driver['username']}"
        )
        self.root.geometry("1200x720")
        self.root.configure(bg="#1a1a2e")

        for w in self.root.winfo_children():
            w.destroy()

        # Title bar
        tb = tk.Frame(self.root, bg="#16213e", pady=8)
        tb.pack(fill=tk.X)
        tk.Label(tb, text="🚗  Cognitive Aware Driver Drowsiness System",
                 font=("Arial",14,"bold"),
                 fg="#e94560", bg="#16213e").pack(side=tk.LEFT, padx=20)

        # Driver name in title bar
        initials = get_initials(self.driver["username"])
        dk = tk.Frame(tb, bg="#e94560",
                      padx=8, pady=2)
        dk.pack(side=tk.RIGHT, padx=8)
        tk.Label(dk, text=initials,
                 font=("Arial",11,"bold"),
                 fg="white", bg="#e94560").pack(side=tk.LEFT)
        tk.Label(tb, text=self.driver["username"],
                 font=("Arial",11,"bold"),
                 fg="white", bg="#16213e").pack(side=tk.RIGHT, padx=4)

        self.time_lbl = tk.Label(tb, text="00:00",
                                  font=("Arial",12),
                                  fg="#a8a8b3", bg="#16213e")
        self.time_lbl.pack(side=tk.RIGHT, padx=20)

        # Voice bar
        vb = tk.Frame(self.root, bg="#0f3460", pady=4)
        vb.pack(fill=tk.X)
        tk.Label(vb, text="🔊 Voice AI:",
                 font=("Arial",10,"bold"),
                 fg="#00d4aa", bg="#0f3460").pack(side=tk.LEFT, padx=15)
        self.voice_lbl = tk.Label(vb,
                                   text="Monitoring active...",
                                   font=("Arial",10,"italic"),
                                   fg="#e2e2e2", bg="#0f3460")
        self.voice_lbl.pack(side=tk.LEFT)
        self.speak_lbl = tk.Label(vb, text="",
                                   font=("Arial",10),
                                   fg="#f5a623", bg="#0f3460")
        self.speak_lbl.pack(side=tk.RIGHT, padx=15)

        # Content
        content = tk.Frame(self.root, bg="#1a1a2e")
        content.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Left — camera
        left = tk.Frame(content, bg="#1a1a2e")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tk.Label(left, text="📷  Live Feed",
                 font=("Arial",11,"bold"),
                 fg="#a8a8b3", bg="#1a1a2e").pack(anchor=tk.W, pady=(0,4))
        self.cam = tk.Label(left, bg="#0f3460")
        self.cam.pack()

        # Right — dashboard
        right = tk.Frame(content, bg="#1a1a2e", width=340)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(10,0))
        right.pack_propagate(False)

        # Score
        sc = tk.Frame(right, bg="#16213e")
        sc.pack(fill=tk.X, pady=(0,6))
        tk.Label(sc, text="DROWSINESS SCORE",
                 font=("Arial",9),
                 fg="#a8a8b3", bg="#16213e").pack(pady=(8,0))
        self.score_lbl = tk.Label(sc, text="0%",
                                   font=("Arial",40,"bold"),
                                   fg="#00d4aa", bg="#16213e")
        self.score_lbl.pack()
        self.status_lbl = tk.Label(sc, text="● Alert",
                                    font=("Arial",11),
                                    fg="#00d4aa", bg="#16213e")
        self.status_lbl.pack()
        self.score_bar = ttk.Progressbar(sc, length=300,
                                          mode='determinate',
                                          maximum=100)
        self.score_bar.pack(pady=(4,10), padx=10)

        # Alert
        self.alert_card = tk.Frame(right, bg="#16213e")
        self.alert_card.pack(fill=tk.X, pady=(0,6))
        tk.Label(self.alert_card, text="ALERT STATUS",
                 font=("Arial",9),
                 fg="#a8a8b3", bg="#16213e").pack(pady=(8,2))
        self.alert_lbl = tk.Label(self.alert_card,
                                   text="✓  No Alert",
                                   font=("Arial",13,"bold"),
                                   fg="#00d4aa", bg="#16213e")
        self.alert_lbl.pack()
        self.reason_lbl = tk.Label(self.alert_card, text="",
                                    font=("Arial",10),
                                    fg="#a8a8b3", bg="#16213e")
        self.reason_lbl.pack(pady=(0,8))

        # Metrics
        mf = tk.Frame(right, bg="#1a1a2e")
        mf.pack(fill=tk.X, pady=(0,6))
        self.mw = {}
        for i,(k,l,d) in enumerate([
            ("EAR","Eye Ratio","0.000"),("MAR","Mouth Ratio","0.000"),
            ("PITCH","Head Pitch","0.0°"),("CNN","CNN Eye","Open"),
            ("YAWNS","Yawns","0"),("FATIGUE","LSTM Fatigue","Alert"),
        ]):
            r,c = i//2, i%2
            mc  = tk.Frame(mf, bg="#16213e")
            mc.grid(row=r, column=c, padx=3, pady=3, sticky="nsew")
            mf.columnconfigure(c, weight=1)
            tk.Label(mc, text=l, font=("Arial",8),
                     fg="#a8a8b3", bg="#16213e").pack(pady=(5,0))
            v = tk.Label(mc, text=d, font=("Arial",13,"bold"),
                         fg="#e94560", bg="#16213e")
            v.pack(pady=(0,5))
            self.mw[k] = v

        # Stats
        sf = tk.Frame(right, bg="#16213e")
        sf.pack(fill=tk.X, pady=(0,6))
        tk.Label(sf, text="SESSION STATS",
                 font=("Arial",9),
                 fg="#a8a8b3", bg="#16213e").pack(pady=(8,4))
        sr = tk.Frame(sf, bg="#16213e")
        sr.pack(fill=tk.X, padx=10, pady=(0,8))
        self.alerts_lbl = tk.Label(sr, text="Alerts: 0",
                                    font=("Arial",10),
                                    fg="#e94560", bg="#16213e")
        self.alerts_lbl.pack(side=tk.LEFT)
        self.blink_lbl = tk.Label(sr, text="Blinks/min: --",
                                   font=("Arial",10),
                                   fg="#00d4aa", bg="#16213e")
        self.blink_lbl.pack(side=tk.RIGHT)

        # Mute + Stop
        self.muted = False
        self.mute_btn = tk.Button(right,
                                   text="🔊  Voice ON",
                                   font=("Arial",10,"bold"),
                                   fg="white", bg="#0f3460",
                                   relief=tk.FLAT, cursor="hand2",
                                   command=self._toggle_mute,
                                   padx=8, pady=6)
        self.mute_btn.pack(fill=tk.X, pady=(0,4))

        tk.Button(right,
                  text="⏹  End Session",
                  font=("Arial",11,"bold"),
                  fg="white", bg="#e94560",
                  relief=tk.FLAT, cursor="hand2",
                  command=self._end_session,
                  padx=10, pady=8).pack(fill=tk.X)

    def _toggle_mute(self):
        self.muted = not self.muted
        if self.muted:
            voice.cooldowns = {k:99999 for k in voice.cooldowns}
            self.mute_btn.configure(text="🔇  Voice OFF", bg="#444")
        else:
            voice.cooldowns = {1:15,2:10,3:5,
                               "yawn":15,"head":5,
                               "lstm":15,"recovered":30}
            self.mute_btn.configure(text="🔊  Voice ON", bg="#0f3460")

    def _end_session(self):
        state["running"] = False
        self.root.after(1000, lambda: self.on_stop())

    def _update(self):
        if not state["running"]:
            return

        # Camera
        if state["frame"] is not None:
            fr = cv2.resize(state["frame"],(820,570))
            fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            img = ImageTk.PhotoImage(Image.fromarray(fr))
            self.cam.configure(image=img)
            self.cam.image = img

        # Score
        s = state["score"]
        sc,ss = (("#00d4aa","● Alert")     if s<30 else
                 ("#f5a623","● Mild Drowsy") if s<60 else
                 ("#e94560","● Drowsy!"))
        self.score_lbl.configure(text=f"{s}%", fg=sc)
        self.status_lbl.configure(text=ss, fg=sc)
        self.score_bar["value"] = s

        # Alert
        lv = state["alert_level"]
        ac = {0:("✓  No Alert","#00d4aa","#16213e"),
              1:("⚠  CAUTION","#f5a623","#1a1200"),
              2:("⚠⚠  WARNING","#ff6b35","#1a0a00"),
              3:("🚨  CRITICAL","#e94560","#1a0008")}
        at,af,ab = ac[lv]
        self.alert_card.configure(bg=ab)
        self.alert_lbl.configure(text=at, fg=af, bg=ab)
        self.reason_lbl.configure(
            text=state["alert_reason"] if lv>0 else "", bg=ab)
        for w in self.alert_card.winfo_children():
            if isinstance(w,tk.Label): w.configure(bg=ab)

        # Metrics
        e=state["ear"]
        self.mw["EAR"].configure(text=f"{e:.3f}",
            fg="#e94560" if e<0.25 else "#00d4aa")
        m=state["mar"]
        self.mw["MAR"].configure(text=f"{m:.3f}",
            fg="#e94560" if m>0.5 else "#00d4aa")
        p=state["pitch"]
        self.mw["PITCH"].configure(text=f"{p:.1f}°",
            fg="#e94560" if p<-15 else "#00d4aa")
        c=state["cnn_pred"]
        self.mw["CNN"].configure(
            text="Open" if c>0.5 else "Closed",
            fg="#00d4aa" if c>0.5 else "#e94560")
        y=state["yawn_count"]
        self.mw["YAWNS"].configure(text=str(y),
            fg="#f5a623" if y>=3 else "#00d4aa")
        fl=state["fatigue_label"]
        self.mw["FATIGUE"].configure(
            text=FATIGUE_LABELS[fl],
            fg=["#00d4aa","#f5a623","#e94560"][fl])

        self.time_lbl.configure(text=state["session_time"])
        self.alerts_lbl.configure(
            text=f"Alerts: {state['total_alerts']}")
        br=state["blink_rate"]
        self.blink_lbl.configure(
            text=f"Blinks/min: {br if br>0 else '--'}",
            fg="#f5a623" if (br<10 or br>30) and br>0 else "#00d4aa")

        self.speak_lbl.configure(
            text="🔊 Speaking..." if voice.speaking else "")

        self.root.after(30, self._update)

# ══════════════════════════════════════════════════════════════════════════════
#  APP CONTROLLER — switches between screens
# ══════════════════════════════════════════════════════════════════════════════
class App:
    def __init__(self):
        self.root   = tk.Tk()
        self.driver = {}
        self._show_login()
        self.root.mainloop()

    def _show_login(self):
        state["running"] = False
        self.root.geometry("520x640")
        LoginScreen(self.root, on_login=self._show_profile)

    def _show_profile(self, driver):
        self.driver = driver
        ProfileScreen(self.root, driver,
                      on_start=self._start_session,
                      on_back=self._show_login)

    def _start_session(self):
        state["running"] = True
        state["driver"]  = self.driver
        self.root.geometry("1200x720")

        # Start camera thread
        t = threading.Thread(target=camera_thread, daemon=True)
        t.start()

        MonitorScreen(self.root, self.driver,
                      on_stop=self._show_login)

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    App()
    pygame.mixer.quit()
    print("System exited.")