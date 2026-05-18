# 🐺 ALPGEN | Medical AI System

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Framework-FF4B4B)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Scikit_Learn-orange)
![3D Modeling](https://img.shields.io/badge/3D_Modeling-Numpy_STL-green)

**ALPGEN** is a **Bi-Directional (Clinical Analysis + 3D Imaging)** medical artificial intelligence and dashboard designed to accelerate doctors' medical decisions and facilitate surgical planning.

In accordance with the principle of medical data privacy, it is designed to work **completely locally (offline)**. It does not send data to the internet or any cloud system.

---

## 🚀 Core Features

### 🩺 1. Clinical Analysis Module (Machine Learning)
*   **Early Diagnosis:** Analyzes 24 different clinical parameters of the patient such as blood pressure, age, albumin, and hemoglobin.
*   **High Accuracy:** Supported by **5000** synthetic patient data records, it provides a **99.2%** accurate risk analysis (Chronic Kidney Disease - CKD) thanks to its advanced *Random Forest* algorithm.
*   **Fast Results:** Produces instant results and warnings within 0.1 seconds as soon as you enter the tests into the system.

### 🖥️ 2. Tumor 3D Modeling Engine
*   **Wide Format Support:** Supports DICOM (`.dcm`) from hospitals, AI Format NIfTI (`.nii`, `.nii.gz`), and health archive (`.zip`) files.
*   **Automatic Segmentation:** Analyzes black-and-white MRI and CT slices and detects tumor tissue.
*   **Surgical Planning (3D Printing):** Automatically exports the detected tissue in **.stl** format. Surgeons can print this file from a 3D printer and physically examine the patient's tumor before surgery.

---

## 🛠️ Technologies Used

*   **Interface & Dashboard:** `Streamlit`
*   **Machine Learning (ML):** `Scikit-learn`, `Pandas`, `Numpy`
*   **Medical Image Processing:** `nibabel`, `dicom2nifti`
*   **3D Mesh & STL Generation:** `numpy-stl`, `scikit-image` (marching cubes)
*   **Visualization:** `Plotly`

---

## ⚙️ Installation and Execution

Follow the steps below to run the project on your own computer (Local Server):

1. **Clone the Repo:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/alpgen.git
   cd alpgen
   ```

2. **Install Required Libraries:**
   *(Using a virtual environment is recommended)*
   ```bash
   pip install -r requirements.txt
   ```

3. **Start the Application:**
   ```bash
   streamlit run app.py
   ```
   After this command, the ALPGEN dashboard will open in your browser at `http://localhost:8501`.

---

## 📸 Screenshots

![ALPGEN Clinical Analysis Dashboard](klinik_analiz.png)

![ALPGEN 3D Modeling Result](3d_modelleme.png)

---

## ⚠️ Legal Disclaimer
**ALPGEN** is not a doctor that makes medical diagnoses; it is a **Surgical and Clinical Planning Assistant**. The percentage risk rates and 3D models provided by the system are for "advisory and support" purposes only. Definitive diagnosis and treatment decisions must always be made by a specialist physician.

---

## 👨‍💻 Developer & License
© 2026 **ALPGEN Systems** - A Domestic Technology Project developed specifically for the Teknocak Fair.
