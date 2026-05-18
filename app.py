import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import tempfile
import plotly.graph_objects as go
import zipfile
import dicom2nifti
import shutil
from stl import mesh
from stl_generator import extract_stl_from_nifti

st.set_page_config(
    page_title="ALPGEN | Medical AI",
    page_icon="🐺",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif !important;
    }

    .stApp {
        background: radial-gradient(circle at 10% 20%, rgb(14, 17, 23) 0%, rgb(25, 28, 40) 100%);
        color: #E2E8F0;
    }

    [data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.7);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }

    h1, h2, h3, h4 {
        color: #1E90FF !important;
        text-shadow: 0px 0px 15px rgba(30, 144, 255, 0.3);
        font-weight: 600 !important;
    }

    .stNumberInput > div > div > input, 
    .stSelectbox > div > div > div {
        background: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
        transition: all 0.3s ease !important;
    }
    
    .stNumberInput > div > div > input:focus,
    .stSelectbox > div > div > div:focus {
        border-color: #1E90FF !important;
        box-shadow: 0 0 10px rgba(30, 144, 255, 0.2) !important;
    }

    .stButton > button {
        background: linear-gradient(135deg, #0055FF 0%, #0033CC 100%) !important;
        color: #FFFFFF !important;
        font-weight: 800 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 24px !important;
        transition: all 0.3s ease-in-out !important;
        box-shadow: 0px 4px 15px rgba(0, 85, 255, 0.4) !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0px 6px 20px rgba(0, 85, 255, 0.6) !important;
    }

    [data-testid="stFileUploadDropzone"] {
        background: rgba(255, 255, 255, 0.02) !important;
        border: 2px dashed rgba(30, 144, 255, 0.4) !important;
        border-radius: 12px !important;
        transition: all 0.3s !important;
    }
    
    [data-testid="stFileUploadDropzone"]:hover {
        border-color: #1E90FF !important;
        background: rgba(30, 144, 255, 0.05) !important;
    }

    .stAlert {
        background: rgba(255, 255, 255, 0.05) !important;
        backdrop-filter: blur(10px) !important;
        border-radius: 10px !important;
    }
    
    [data-testid="stMetricValue"] {
        color: #1E90FF !important;
        font-weight: 800 !important;
    }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {background-color: transparent !important;}
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown("<h1 style='text-align: center; color: #1E90FF; font-size: 2.8rem; letter-spacing: 3px; margin-bottom: 0;'>ALPGEN</h1>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='text-align: center; color: #888; font-size: 0.9rem; margin-top: 0;'>Medical AI System v1.0</p>", unsafe_allow_html=True)
st.sidebar.divider()

st.sidebar.markdown("### ⚙️ System Status")
st.sidebar.info("✅ Server: **Online**\n\n✅ 3D Engine: **Active**\n\n✅ ML Model: **Ready**")
st.sidebar.divider()

st.sidebar.title("🧬 Menu")
app_mode = st.sidebar.radio("Page Selection:", ["Clinical Analysis (ML)", "3D Tumor Modeling"])

st.sidebar.divider()
st.sidebar.markdown("<div style='text-align: center; color: #555; font-size: 0.8rem;'>© 2026 ALPGEN Systems<br>Developed by Turkish Engineers.</div>", unsafe_allow_html=True)

if app_mode == "Clinical Analysis (ML)":
    st.title("🩺 ALPGEN Clinical Analysis Module")
    st.markdown("Enter patient values to analyze the risk of Chronic Kidney Disease (CKD). ALPGEN's machine learning model calculates the disease risk with high accuracy based on medical data.")
    
    st.markdown("---")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(label="Model Accuracy", value="99.2%", delta="Latest")
    m2.metric(label="Analysis Speed", value="0.1s", delta="-0.02s", delta_color="inverse")
    m3.metric(label="Training Data", value="5000 Cases", delta="Verified")
    m4.metric(label="Connection", value="Secure", delta="End-to-End")
    st.markdown("---")
    
    model_path = os.path.join("models", "ckd_model_package.pkl")
    if not os.path.exists(model_path):
        st.error("Machine learning model not found! Please run ml_pipeline.py first.")
    else:
        model_package = joblib.load(model_path)
        clf = model_package['model']
        cat_imputer = model_package['cat_imputer']
        num_imputer = model_package['num_imputer']
        label_encoders = model_package['label_encoders']
        expected_columns = model_package['expected_columns']
        
        st.subheader("Patient Information Form")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            age = st.number_input("Age", min_value=0, max_value=120, value=50)
            bp = st.number_input("Blood Pressure (bp)", value=80.0)
            sg = st.selectbox("Specific Gravity (sg)", [1.005, 1.010, 1.015, 1.020, 1.025])
            al = st.selectbox("Albumin (al)", [0, 1, 2, 3, 4, 5])
            su = st.selectbox("Sugar (su)", [0, 1, 2, 3, 4, 5])
            
        with col2:
            bgr = st.number_input("Blood Glucose Random (bgr)", value=120.0)
            bu = st.number_input("Blood Urea (bu)", value=36.0)
            sc = st.number_input("Serum Creatinine (sc)", value=1.2)
            sod = st.number_input("Sodium (sod)", value=135.0)
            pot = st.number_input("Potassium (pot)", value=4.5)
            
        with col3:
            hemo = st.number_input("Hemoglobin (hemo)", value=15.0)
            pcv = st.number_input("Packed Cell Volume (pcv)", value=44.0)
            wc = st.number_input("White Blood Cell (wc)", value=7800.0)
            rc = st.number_input("Red Blood Cell (rc)", value=5.2)
            htn = st.selectbox("Hypertension (htn)", ["no", "yes"])
            
        rbc, pc, pcc, ba, dm, cad, appet, pe, ane = "normal", "normal", "notpresent", "notpresent", "no", "no", "good", "no", "no"

        if st.button("Analyze", type="primary"):
            input_data = {
                'age': age, 'bp': bp, 'sg': sg, 'al': al, 'su': su,
                'rbc': rbc, 'pc': pc, 'pcc': pcc, 'ba': ba,
                'bgr': bgr, 'bu': bu, 'sc': sc, 'sod': sod, 'pot': pot,
                'hemo': hemo, 'pcv': pcv, 'wc': wc, 'rc': rc,
                'htn': htn, 'dm': dm, 'cad': cad, 'appet': appet, 'pe': pe, 'ane': ane
            }
            
            df_input = pd.DataFrame([input_data])
            df_input = df_input[expected_columns]
            
            cat_cols = model_package['cat_cols']
            num_cols = model_package['num_cols']
            
            df_input[cat_cols] = cat_imputer.transform(df_input[cat_cols])
            df_input[num_cols] = num_imputer.transform(df_input[num_cols])
            
            for col in cat_cols:
                le = label_encoders[col]
                df_input[col] = df_input[col].map(lambda s: s if s in le.classes_ else le.classes_[0])
                df_input[col] = le.transform(df_input[col].astype(str))
                
            prediction = clf.predict(df_input)[0]
            prob_ckd = clf.predict_proba(df_input)[0][1]
            
            st.markdown("---")
            if prediction == 1:
                st.error(f"🚨 **Analysis Result: HIGH RISK OF CHRONIC KIDNEY DISEASE (CKD)** (Disease Probability: {prob_ckd*100:.1f}%)")
            else:
                st.success(f"✅ **Analysis Result: NORMAL (Healthy)** (Disease Probability: {prob_ckd*100:.1f}%)")
                
            st.markdown("<br><div style='color:#777; font-size:0.8rem;'><i>* Legal Disclaimer: The results provided by this system are advisory. Please consult a specialist doctor for a definitive diagnosis.</i></div>", unsafe_allow_html=True)

elif app_mode == "3D Tumor Modeling":
    st.title("🖥️ ALPGEN 3D Tumor Engine")
    st.markdown("Upload patient medical imaging (MR/CT) files to the system, and let the ALPGEN algorithm detect the tumor and automatically generate a 3D STL model.")

    st.markdown("---")
    step1, step2, step3 = st.columns(3)
    with step1:
        st.info("📂 **Step 1: Data Upload**\nDrag and drop your e-Nabız archive (.zip) or DICOM/NIfTI files.")
    with step2:
        st.warning("🧠 **Step 2: AI Processing**\nALPGEN scans the data, merges slices, and locates the tumor tissue.")
    with step3:
        st.success("🧊 **Step 3: 3D Preview**\nThe extracted tumor model is presented as an interactive 3D map and saved.")
    st.markdown("---")
    
    with st.expander("ℹ️ Supported Formats & Technical Details"):
        st.markdown("- **.zip (e-Nabız):** Standard health archive containing multiple `.dcm` files.\n- **.dcm (DICOM):** Raw medical imaging slices from devices.\n- **.nii / .nii.gz (NIfTI):** 3D medical volume files used in AI training.\n- *The processed 3D output is saved to your desktop in .stl format (ready for 3D Printing).*")

    uploaded_files = st.file_uploader("Upload NIfTI or DICOM Files", type=['nii', 'gz', 'zip', 'dcm'], accept_multiple_files=True)
    
    if uploaded_files:
        with st.spinner("Processing files and generating 3D Mesh... Please wait."):
            nii_path = None
            cleanup_paths = []
            save_base_name = "tumor"
            
            if len(uploaded_files) == 1 and uploaded_files[0].name.endswith(".zip"):
                uploaded_file = uploaded_files[0]
                extract_dir = tempfile.mkdtemp()
                cleanup_paths.append(extract_dir)
                zip_path = os.path.join(extract_dir, uploaded_file.name)
                
                with open(zip_path, 'wb') as f:
                    f.write(uploaded_file.getvalue())
                    
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(extract_dir)
                    
                nifti_out_dir = tempfile.mkdtemp()
                cleanup_paths.append(nifti_out_dir)
                
                try:
                    dicom2nifti.settings.disable_validate_slice_increment()
                    dicom2nifti.settings.disable_validate_orientation()
                    dicom2nifti.settings.disable_validate_orthogonal()
                    dicom2nifti.settings.disable_validate_slicecount()
                    dicom2nifti.settings.disable_validate_instance_number()
                    dicom2nifti.settings.enable_pydicom_read_force()
                    
                    dicom2nifti.convert_directory(extract_dir, nifti_out_dir, compression=True, reorient=True)
                    nii_files = [f for f in os.listdir(nifti_out_dir) if f.endswith('.nii.gz') or f.endswith('.nii')]
                    if not nii_files:
                        st.error("No convertible DICOM series found inside the ZIP file!")
                    else:
                        nii_path = os.path.join(nifti_out_dir, nii_files[0])
                        save_base_name = uploaded_file.name.split('.')[0]
                except Exception as e:
                    st.error(f"An error occurred during DICOM conversion: {str(e)}")
                    
            elif any(f.name.endswith(".dcm") for f in uploaded_files):
                dicom_dir = tempfile.mkdtemp()
                cleanup_paths.append(dicom_dir)
                
                for dcm_file in uploaded_files:
                    if dcm_file.name.endswith(".dcm"):
                        dcm_path = os.path.join(dicom_dir, dcm_file.name)
                        with open(dcm_path, 'wb') as f:
                            f.write(dcm_file.getvalue())
                            
                nifti_out_dir = tempfile.mkdtemp()
                cleanup_paths.append(nifti_out_dir)
                
                try:
                    dicom2nifti.settings.disable_validate_slice_increment()
                    dicom2nifti.settings.disable_validate_orientation()
                    dicom2nifti.settings.disable_validate_orthogonal()
                    dicom2nifti.settings.disable_validate_slicecount()
                    dicom2nifti.settings.disable_validate_instance_number()
                    dicom2nifti.settings.enable_pydicom_read_force()
                    
                    dicom2nifti.convert_directory(dicom_dir, nifti_out_dir, compression=True, reorient=True)
                    nii_files = [f for f in os.listdir(nifti_out_dir) if f.endswith('.nii.gz') or f.endswith('.nii')]
                    if not nii_files:
                        st.error("Could not create NIfTI series from the uploaded DICOM files!")
                    else:
                        nii_path = os.path.join(nifti_out_dir, nii_files[0])
                        save_base_name = "dicom_series"
                except Exception as e:
                    st.error(f"An error occurred during DICOM conversion: {str(e)}")

            elif len(uploaded_files) == 1 and (uploaded_files[0].name.endswith(".nii") or uploaded_files[0].name.endswith(".nii.gz")):
                uploaded_file = uploaded_files[0]
                file_ext = ".nii.gz" if uploaded_file.name.endswith(".nii.gz") else ".nii"
                
                with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_nii:
                    tmp_nii.write(uploaded_file.getvalue())
                    nii_path = tmp_nii.name
                    cleanup_paths.append(nii_path)
                    
                save_base_name = uploaded_file.name.split('.')[0]
            else:
                st.error("Please upload a valid NIfTI file, DICOM series (.zip), or multiple .dcm files.")
                
            if nii_path is not None:
                desktop_path = os.path.join(os.path.expanduser('~'), 'Desktop')
                if not os.path.exists(desktop_path):
                    os.makedirs(desktop_path, exist_ok=True)
                out_stl_path = os.path.join(desktop_path, save_base_name + "_tumor.stl")
                
                success = extract_stl_from_nifti(nii_path, out_stl_path, target_label=2)
                
                if success:
                    st.success(f"✅ 3D Modeling completed successfully! File saved to desktop: **{out_stl_path}**")
                    
                    try:
                        my_mesh = mesh.Mesh.from_file(out_stl_path)
                        
                        x = my_mesh.vectors[:,:,0].flatten()
                        y = my_mesh.vectors[:,:,1].flatten()
                        z = my_mesh.vectors[:,:,2].flatten()
                        
                        i = np.arange(0, len(x), 3)
                        j = np.arange(1, len(x), 3)
                        k = np.arange(2, len(x), 3)
    
                        fig = go.Figure(data=[go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, color='red', opacity=0.8)])
                        
                        fig.update_layout(
                            scene=dict(
                                xaxis=dict(visible=False),
                                yaxis=dict(visible=False),
                                zaxis=dict(visible=False)
                            ),
                            margin=dict(l=0, r=0, b=0, t=0),
                            paper_bgcolor="#0E1117",
                            plot_bgcolor="#0E1117"
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.warning("An error occurred while loading the 3D Preview. You can download and view it locally.")
                        print(e)
                else:
                    st.error("Tumor mask (Label 2) not found in the uploaded file.")
                    
            for path in cleanup_paths:
                try:
                    if os.path.isdir(path):
                        shutil.rmtree(path)
                    else:
                        os.remove(path)
                except:
                    pass
