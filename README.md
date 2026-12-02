# ✈️ AERO GUARD AI
### AI-Powered Aircraft Surface Defect Inspection System

AERO GUARD AI is an AI-assisted aircraft surface inspection prototype designed to detect visible surface defects from aircraft images using computer vision and deep learning.

## 🚀 Features

- **AI Defect Detection:** Identifies visible aircraft surface defects using a trained YOLOv8 model.
- **Supported Defect Classes:** Crack, dent, missing-head, paint-off, and scratch.
- **Interactive Dashboard:** Streamlit-based interface for aircraft inspection workflows.
- **Inspection History:** Displays previously recorded inspections.
- **Analytics Dashboard:** Summarizes inspection counts, defect counts, and detection confidence values.
- **Inspection Reports:** Supports report downloads.
- **Maintenance Review Workspace:** Records engineering observations, review priorities, and follow-up notes.
- **CSV Export:** Exports inspection history and maintenance records.

## 🛠️ Technology Stack

- Python
- Streamlit
- Ultralytics YOLOv8
- PyTorch
- Pandas
- NumPy
- Pillow

## 📁 Project Structure

```text
AERO-GUARD-AI/
├── app/
├── backend/
├── config/
├── data/
│   ├── images/
│   └── sensors/
├── models/
├── reports/
├── runs/
├── services/
├── tests/
├── main.py
├── train_model.py
├── test_detector.py
├── requirements.txt
├── yolov8n.pt
└── README.md
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd AERO-GUARD-AI
```

If the project is already on your computer, navigate directly to its project folder instead.

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Launch the dashboard

```bash
python -m streamlit run main.py
```

Streamlit will provide a local URL to open the dashboard in your browser.

## 🤖 Model Information

The project uses a trained YOLOv8 object-detection model to identify visible surface defects in uploaded aircraft images.

The application expects the trained model at:

```text
runs/detect/aero_guard_experiment/weights/best.pt
```

Make sure the trained weights and required dataset files are available before running model-dependent features.

## 📊 How to Use

1. Launch the Streamlit application.
2. Open the Damage Inspection page.
3. Upload an aircraft surface image.
4. Run AI-based defect detection.
5. Review detected labels, confidence scores, and annotated results.
6. Download the inspection report.
7. View inspection history and analytics.
8. Add maintenance review notes and export maintenance records.

## 🧪 Testing

Run the detector test script using:

```bash
python test_detector.py
```

The training script is available at:

```bash
python train_model.py
```

Training may require the configured dataset and appropriate compute resources.

## ⚠️ Limitations and Safety Notice

AERO GUARD AI is an experimental educational prototype. Detection results depend on the quality and characteristics of the training data and uploaded images.

Model confidence scores do not establish detection accuracy, structural integrity, airworthiness, or remaining aircraft service life. The system is not a certified aviation inspection tool and must not be used as the sole basis for maintenance or flight-safety decisions. All findings require review by qualified aviation maintenance professionals.

## 🔮 Future Enhancements

- Class-wise defect analytics
- Improved inspection report generation
- More comprehensive automated testing
- Database-backed maintenance history
- Model evaluation using precision, recall, and mAP
- Role-based access and audit logging

## 👨‍💻 Project

**Name:** AERO GUARD AI  
**Category:** Artificial Intelligence / Computer Vision  
**Purpose:** AI-assisted aircraft surface defect inspection prototype
