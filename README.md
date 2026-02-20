# 🚶‍♂️ VisionPath – AI Navigation Assistant for the Visually Impaired  

An AI-powered real-time navigation assistant designed to help visually impaired individuals detect obstacles, vehicles, and high-risk hazards using computer vision and priority-based alerting.

---

## 📌 Problem Statement  

Visually impaired individuals face serious challenges while navigating public spaces due to the inability to detect moving vehicles, sudden obstacles, and environmental risks in real time. Traditional aids like white canes detect only nearby ground-level objects and do not provide risk prioritization or instant alerts.  

VisionPath provides an intelligent, affordable AI-based assistive system that detects and prioritizes high-risk obstacles and delivers dual alert modes (voice + beep) for safer and independent mobility.

---

## 🎯 Project Objectives  

- Real-time obstacle and vehicle detection  
- Priority-based hazard identification  
- Dual alert system (Voice + Beep)  
- Direction-based warnings (Left / Center / Right)  
- Environment-based intelligent prioritization  

---

## 🚀 Key Features  

### 🔹 Priority-Based Detection  
System calculates a **priority score** using:
- Distance  
- Object type  
- Speed of approach  
- Environment mode (Indoor/Outdoor)  

Only the highest-risk object triggers alerts to avoid confusion.

### 🔹 Dual Alert Modes  
- 🎙 Voice Alerts (Text-to-Speech)  
- 🔔 Beep/Sound Alerts  

### 🔹 Real-Time AI Detection  
Detects:
- Vehicles (Car, Bus, Truck, Motorcycle)  
- People  
- Furniture & obstacles  
- Hazard objects  

### 🔹 Environment Modes  
- Indoor Mode  
- Outdoor Mode  
- Auto Mode  

### 🔹 SOS Emergency Feature  
Emergency trigger support (extendable to caregiver notification).

---

## 🧠 How It Works  

1. Webcam captures real-time frames  
2. YOLOv8 detects objects  
3. Distance estimated using bounding box height  
4. Object categorized (Large / Medium / Small)  
5. Danger level calculated (HIGH / MEDIUM / LOW)  
6. Priority score computed  
7. Highest-priority object triggers alert  
8. Audio warning delivered with direction  

---

## 🛠 Technology Stack  

- **Backend:** Flask (Python)  
- **AI Model:** YOLOv8 (Ultralytics)  
- **Computer Vision:** OpenCV  
- **Text-to-Speech:** pyttsx3  
- **Frontend:** HTML, CSS, JavaScript  
- **Model File:** yolov8n.pt  

---

## 📂 Project Structure  

```
VisionPath-AI/
│
├── web_app.py
├── yolov8n.pt
├── requirements.txt
├── README.md
├── templates/
│   └── index.html
└── static/
    ├── style.css
    └── script.js
```

---

## ⚙ Installation & Setup  

### 1️⃣ Clone Repository  

```
git clone https://github.com/Adithsingh08533/VisionPath-AI.git
cd VisionPath-AI
```

### 2️⃣ Create Virtual Environment  

```
python -m venv venv
```

Activate:

Windows:
```
venv\Scripts\activate
```

Linux/Mac:
```
source venv/bin/activate
```

### 3️⃣ Install Dependencies  

```
pip install -r requirements.txt
```

### 4️⃣ Run Application  

```
python web_app.py
```

Open browser:
```
http://localhost:5000
```

Allow camera access and click **Start Navigation**.

---

## 👥 End Users  

- Blind individuals  
- Partially sighted people  
- Blind students & professionals  
- Elderly visually impaired persons  
- Daily commuters with vision disabilities  

---

## 📊 Results / Outcomes  

- Improved real-time hazard detection  
- Reduced confusion using single-object priority alerts  
- Enhanced safety & confidence  
- Affordable assistive AI solution  

---

## 🔮 Future Enhancements  

- AI-powered smart glasses integration  
- Smart city traffic integration  
- Advanced deep learning for distance prediction  
- Emergency caregiver notification  
- Distance estimation module  
- Customizable alert intensity  

---

## 🏁 Conclusion  

VisionPath enhances safety, mobility, and independence for visually impaired users by combining real-time object detection, intelligent prioritization, and dual alert mechanisms into an affordable assistive solution.