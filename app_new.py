import streamlit as st
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

def klasifikasi_anemia(gender, hb_val, mcv_val, mchc_val):
    st.write("Debug: Starting classification with values:", {
        "gender": gender,
        "hb": hb_val,
        "mcv": mcv_val,
        "mchc": mchc_val
    })
    
    try:
        # Universe variables
        hb = ctrl.Antecedent(np.arange(5, 21, 0.1), 'hemoglobin')
        mcv = ctrl.Antecedent(np.arange(50, 121, 0.1), 'mcv')
        mchc = ctrl.Antecedent(np.arange(25, 41, 0.1), 'mchc')
        jenis = ctrl.Consequent(np.arange(0, 11, 0.1), 'jenis_anemia')
        tingkat = ctrl.Consequent(np.arange(0, 11, 0.1), 'tingkat_keparahan')
        st.write("Debug: Universe variables created successfully")

        # Membership functions for Hemoglobin based on gender
        if gender == 'Pria':
            # Male-specific membership functions
            hb['berat'] = fuzz.trapmf(hb.universe, [5, 5, 7, 8])
            hb['sedang'] = fuzz.trimf(hb.universe, [8, 9.5, 10.9])
            hb['ringan'] = fuzz.trimf(hb.universe, [11, 12, 12.9])
        else:  # Wanita
            # Female-specific membership functions
            hb['berat'] = fuzz.trapmf(hb.universe, [5, 5, 7, 8])
            hb['sedang'] = fuzz.trimf(hb.universe, [8, 9.5, 10.9])
            hb['ringan'] = fuzz.trimf(hb.universe, [11, 11.5, 11.9])

        # Membership functions for MCV and MCHC
        mcv['rendah'] = fuzz.trapmf(mcv.universe, [50, 50, 78, 80])
        mcv['normal'] = fuzz.trimf(mcv.universe, [80, 88, 96])
        mcv['tinggi'] = fuzz.trapmf(mcv.universe, [96, 98, 120, 120])

        mchc['rendah'] = fuzz.trapmf(mchc.universe, [25, 25, 31, 32])
        mchc['normal'] = fuzz.trimf(mchc.universe, [32, 34, 36])

        st.write("Debug: Setting up output membership functions...")
        
        # Type classification output
        jenis['mikrositik'] = fuzz.trimf(jenis.universe, [0, 2.5, 5])
        jenis['normositik'] = fuzz.trimf(jenis.universe, [2.5, 5, 7.5])
        jenis['makrositik'] = fuzz.trimf(jenis.universe, [5, 7.5, 10])
        st.write("Debug: Type membership functions created")

        # Severity classification output
        tingkat['berat'] = fuzz.trimf(tingkat.universe, [0, 2.5, 5])
        tingkat['sedang'] = fuzz.trimf(tingkat.universe, [2.5, 5, 7.5])
        tingkat['ringan'] = fuzz.trimf(tingkat.universe, [5, 7.5, 10])
        st.write("Debug: Severity membership functions created")

        # View the variables to debug
        st.write("Debug: Available tingkat terms:", tingkat.terms)
        st.write("Debug: Tingkat universe:", tingkat.universe)

        # Create rules for type classification
        rule1 = ctrl.Rule(mcv['rendah'] & mchc['rendah'], jenis['mikrositik'])
        rule2 = ctrl.Rule(mcv['normal'] & mchc['normal'], jenis['normositik'])
        rule3 = ctrl.Rule(mcv['tinggi'], jenis['makrositik'])

        # Create rules for severity classification
        rule4 = ctrl.Rule(hb['berat'], tingkat['berat'])
        rule5 = ctrl.Rule(hb['sedang'], tingkat['sedang'])
        rule6 = ctrl.Rule(hb['ringan'], tingkat['ringan'])

        # Create control systems
        jenis_ctrl = ctrl.ControlSystem([rule1, rule2, rule3])
        tingkat_ctrl = ctrl.ControlSystem([rule4, rule5, rule6])

        st.write("Debug: Control systems created")

        # Create simulators
        jenis_simulator = ctrl.ControlSystemSimulation(jenis_ctrl)
        tingkat_simulator = ctrl.ControlSystemSimulation(tingkat_ctrl)

        st.write("Debug: Simulators created")

        try:
            # Input values - ensure values are within the universe range
            hb_val_bounded = max(5, min(20, hb_val))
            mcv_val_bounded = max(50, min(120, mcv_val))
            mchc_val_bounded = max(25, min(40, mchc_val))

            # Compute type classification
            st.write("Debug: Computing type classification...")
            jenis_simulator.input['mcv'] = mcv_val_bounded
            jenis_simulator.input['mchc'] = mchc_val_bounded
            jenis_simulator.compute()
            
            jenis_val = jenis_simulator.output['jenis_anemia']
            st.write(f"Debug: Type classification value: {jenis_val}")
            
            if jenis_val <= 3.75:
                jenis_label = "Mikrositik"
            elif jenis_val <= 6.25:
                jenis_label = "Normositik"
            else:
                jenis_label = "Makrositik"
            st.write(f"Debug: Type classification result: {jenis_label}")

            # Compute severity classification
            st.write("Debug: Computing severity classification...")
            tingkat_simulator.input['hemoglobin'] = hb_val_bounded
            tingkat_simulator.compute()
            
            tingkat_val = tingkat_simulator.output['tingkat_keparahan']
            st.write(f"Debug: Severity classification value: {tingkat_val}")
            
            if tingkat_val <= 3.75:
                tingkat_label = "Berat"
            elif tingkat_val <= 6.25:
                tingkat_label = "Sedang"
            else:
                tingkat_label = "Ringan"
            st.write(f"Debug: Severity classification result: {tingkat_label}")

            return jenis_label, tingkat_label

        except Exception as e:
            st.error(f"Error in computation: {str(e)}")
            st.write("Debug: Full error details:", e)
            return None, None

    except Exception as e:
        st.error(f"Error in setup: {str(e)}")
        st.write("Debug: Full error details:", e)
        return None, None

# Streamlit UI
st.set_page_config(
    page_title="Sistem Klasifikasi Anemia",
    page_icon="🩸",
    layout="wide"
)

st.title("🩸 Sistem Pendukung Klasifikasi Anemia")
st.header("Berdasarkan Logika Fuzzy Mamdani")

st.warning(
    "PERHATIAN: Hasil dari sistem ini adalah interpretasi simulatif dan edukatif, "
    "bukan diagnosis medis resmi. Selalu konsultasikan dengan tenaga medis profesional "
    "untuk diagnosis yang akurat."
)

st.divider()

st.subheader("1. Masukkan Data Pasien")

# Add gender selection
gender = st.radio(
    "Pilih Jenis Kelamin",
    options=['Pria', 'Wanita'],
    horizontal=True,
    help="Pilih jenis kelamin pasien untuk penentuan nilai referensi yang sesuai"
)

col1, col2, col3 = st.columns(3)

with col1:
    hb = st.number_input(
        "Hemoglobin (g/dL)",
        min_value=0.0,
        max_value=20.0,
        value=12.0,
        step=0.1,
        help="Rentang normal: Pria 13.0-17.0 g/dL, Wanita 12.0-15.5 g/dL"
    )

with col2:
    mcv = st.number_input(
        "MCV (fL)",
        min_value=50.0,
        max_value=120.0,
        value=85.0,
        step=0.1,
        help="Rentang normal: 80-96 fL"
    )

with col3:
    mchc = st.number_input(
        "MCHC (g/dL)",
        min_value=25.0,
        max_value=40.0,
        value=33.0,
        step=0.1,
        help="Rentang normal: 32-36 g/dL"
    )

if st.button("Klasifikasikan Kondisi Anemia", type="primary", use_container_width=True):
    jenis_anemia, tingkat_keparahan = klasifikasi_anemia(gender, hb, mcv, mchc)

    if jenis_anemia and tingkat_keparahan:
        st.subheader("2. Hasil Klasifikasi (Simulatif)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Prediksi Jenis Anemia", jenis_anemia)
        
        with col2:
            st.metric("Prediksi Tingkat Keparahan", tingkat_keparahan)

        # Gender-specific hemoglobin thresholds
        normal_threshold = 13.0 if gender == 'Pria' else 12.0
        
        if hb >= normal_threshold:
            st.success(
                f"Berdasarkan parameter input, kadar Hemoglobin berada dalam rentang normal untuk {'pria' if gender == 'Pria' else 'wanita'} "
                f"(≥ {normal_threshold} g/dL). Tidak terdeteksi adanya kondisi anemia."
            )
        else:
            penjelasan = {
                "Mikrositik": "Anemia mikrositik ditandai dengan sel darah merah yang lebih kecil dari normal. "
                            "Kondisi ini sering terkait dengan defisiensi zat besi.",
                "Normositik": "Anemia normositik memiliki ukuran sel darah merah normal. "
                            "Kondisi ini dapat terkait dengan penyakit kronis atau kehilangan darah.",
                "Makrositik": "Anemia makrositik ditandai dengan sel darah merah yang lebih besar dari normal. "
                            "Kondisi ini sering terkait dengan defisiensi vitamin B12 atau asam folat."
            }
            
            st.info(f"{penjelasan[jenis_anemia]} Tingkat keparahan yang terdeteksi adalah {tingkat_keparahan.lower()}.")
    else:
        st.error("Terjadi kesalahan dalam perhitungan. Silakan coba nilai input yang berbeda.")
