import streamlit as st
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

def klasifikasi_anemia(gender, hb_val, mcv_val, mchc_val):
    try:
        # Universe variables
        hb = ctrl.Antecedent(np.arange(5, 21, 0.1), 'hemoglobin')
        mcv = ctrl.Antecedent(np.arange(50, 121, 0.1), 'mcv')
        mchc = ctrl.Antecedent(np.arange(25, 41, 0.1), 'mchc')
        jenis = ctrl.Consequent(np.arange(0, 11, 0.1), 'jenis_anemia')
        tingkat = ctrl.Consequent(np.arange(0, 11, 0.1), 'tingkat_keparahan')
    except Exception as e:
        st.error(f"Error in variable setup: {str(e)}")
        return None, None

    # Membership functions for Hemoglobin based on gender
    if gender == 'Pria':
        # Male normal: ≥13.0 g/dL
        hb['berat'] = fuzz.trapmf(hb.universe, [5, 5, 8, 9])
        hb['sedang'] = fuzz.trimf(hb.universe, [8, 10, 12])
        hb['ringan'] = fuzz.trimf(hb.universe, [11, 12, 13])
        hb['normal'] = fuzz.trapmf(hb.universe, [12.5, 13, 20, 20])
    else:  # Wanita
        # Female normal: ≥12.0 g/dL
        hb['berat'] = fuzz.trapmf(hb.universe, [5, 5, 8, 9])
        hb['sedang'] = fuzz.trimf(hb.universe, [8, 9.5, 11])
        hb['ringan'] = fuzz.trimf(hb.universe, [10, 11, 12])
        hb['normal'] = fuzz.trapmf(hb.universe, [11.5, 12, 20, 20])

    # Membership functions for MCV (Mean Corpuscular Volume)
    mcv['rendah'] = fuzz.trapmf(mcv.universe, [50, 50, 80, 85])      # Mikrositik
    mcv['normal'] = fuzz.trimf(mcv.universe, [80, 88, 96])           # Normositik
    mcv['tinggi'] = fuzz.trapmf(mcv.universe, [94, 100, 120, 120])   # Makrositik

    # Membership functions for MCHC (Mean Corpuscular Hemoglobin Concentration)
    mchc['rendah'] = fuzz.trapmf(mchc.universe, [25, 25, 32, 33])
    mchc['normal'] = fuzz.trimf(mchc.universe, [32, 34, 36])
    mchc['tinggi'] = fuzz.trapmf(mchc.universe, [35, 36, 40, 40])

    # Output membership functions
    jenis['mikrositik'] = fuzz.trimf(jenis.universe, [0, 2.5, 5])
    jenis['normositik'] = fuzz.trimf(jenis.universe, [2.5, 5, 7.5])
    jenis['makrositik'] = fuzz.trimf(jenis.universe, [5, 7.5, 10])

    tingkat['normal'] = fuzz.trimf(tingkat.universe, [0, 1, 2])
    tingkat['ringan'] = fuzz.trimf(tingkat.universe, [1.5, 3.5, 5.5])
    tingkat['sedang'] = fuzz.trimf(tingkat.universe, [4, 6, 8])
    tingkat['berat'] = fuzz.trimf(tingkat.universe, [7, 8.5, 10])

    try:
        # Rules for anemia type classification (berdasarkan MCV dan MCHC)
        # Mikrositik: MCV rendah DAN/ATAU MCHC rendah
        rule1 = ctrl.Rule(mcv['rendah'] & mchc['rendah'], jenis['mikrositik'])
        rule2 = ctrl.Rule(mcv['rendah'] & mchc['normal'], jenis['mikrositik'])
        rule3 = ctrl.Rule(mcv['rendah'] & mchc['tinggi'], jenis['mikrositik'])

        # Normositik: MCV normal dengan MCHC apapun
        rule4 = ctrl.Rule(mcv['normal'] & mchc['rendah'], jenis['normositik'])
        rule5 = ctrl.Rule(mcv['normal'] & mchc['normal'], jenis['normositik'])
        rule6 = ctrl.Rule(mcv['normal'] & mchc['tinggi'], jenis['normositik'])

        # Makrositik: MCV tinggi dengan MCHC apapun
        rule7 = ctrl.Rule(mcv['tinggi'] & mchc['rendah'], jenis['makrositik'])
        rule8 = ctrl.Rule(mcv['tinggi'] & mchc['normal'], jenis['makrositik'])
        rule9 = ctrl.Rule(mcv['tinggi'] & mchc['tinggi'], jenis['makrositik'])

        # Rules for severity classification (berdasarkan Hemoglobin)
        rule10 = ctrl.Rule(hb['normal'], tingkat['normal'])
        rule11 = ctrl.Rule(hb['ringan'], tingkat['ringan'])
        rule12 = ctrl.Rule(hb['sedang'], tingkat['sedang'])
        rule13 = ctrl.Rule(hb['berat'], tingkat['berat'])

        # Create control systems
        jenis_rules = [rule1, rule2, rule3, rule4, rule5, rule6, rule7, rule8, rule9]
        tingkat_rules = [rule10, rule11, rule12, rule13]

        jenis_ctrl = ctrl.ControlSystem(jenis_rules)
        tingkat_ctrl = ctrl.ControlSystem(tingkat_rules)

        jenis_simulator = ctrl.ControlSystemSimulation(jenis_ctrl)
        tingkat_simulator = ctrl.ControlSystemSimulation(tingkat_ctrl)

    except Exception as e:
        st.error(f"Error in rules setup: {str(e)}")
        return None, None

    try:
        # Input values - ensure values are within the universe range
        hb_val_bounded = max(5.1, min(20.9, hb_val))
        mcv_val_bounded = max(50.1, min(120.9, mcv_val))
        mchc_val_bounded = max(25.1, min(40.9, mchc_val))

        # Compute type classification
        jenis_simulator.input['mcv'] = mcv_val_bounded
        jenis_simulator.input['mchc'] = mchc_val_bounded
        jenis_simulator.compute()
        jenis_val = jenis_simulator.output['jenis_anemia']

        if jenis_val <= 3.75:
            jenis_label = "Mikrositik"
        elif jenis_val <= 6.25:
            jenis_label = "Normositik"
        else:
            jenis_label = "Makrositik"

        # Compute severity classification
        tingkat_simulator.input['hemoglobin'] = hb_val_bounded
        tingkat_simulator.compute()
        tingkat_val = tingkat_simulator.output['tingkat_keparahan']

        if tingkat_val <= 1.75:
            tingkat_label = "Normal"
        elif tingkat_val <= 4.5:
            tingkat_label = "Ringan"
        elif tingkat_val <= 7:
            tingkat_label = "Sedang"
        else:
            tingkat_label = "Berat"

        return jenis_label, tingkat_label

    except Exception as e:
        st.error(f"Error in classification: {str(e)}")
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

# Add medical reference information
with st.expander("📋 Nilai Referensi Normal"):
    st.write("**Hemoglobin (Hb):**")
    st.write("- Pria: 13.0 - 17.0 g/dL")
    st.write("- Wanita: 12.0 - 15.5 g/dL")
    st.write("**MCV (Mean Corpuscular Volume):** 80 - 96 fL")
    st.write("**MCHC (Mean Corpuscular Hemoglobin Concentration):** 32 - 36 g/dL")

st.divider()

st.subheader("1. Masukkan Data Pasien")

# Gender selection
gender = st.radio(
    "Pilih Jenis Kelamin",
    options=['Pria', 'Wanita'],
    horizontal=True,
    help="Pilih jenis kelamin pasien untuk penentuan nilai referensi hemoglobin yang sesuai"
)

col1, col2, col3 = st.columns(3)

with col1:
    hb = st.number_input(
        "Hemoglobin (g/dL)",
        min_value=5.0,
        max_value=20.0,
        value=13.0 if gender == 'Pria' else 12.0,
        step=0.1,
        help="Kadar hemoglobin dalam darah"
    )

with col2:
    mcv = st.number_input(
        "MCV (fL)",
        min_value=50.0,
        max_value=120.0,
        value=88.0,
        step=0.1,
        help="Rata-rata volume sel darah merah"
    )

with col3:
    mchc = st.number_input(
        "MCHC (g/dL)",
        min_value=25.0,
        max_value=40.0,
        value=34.0,
        step=0.1,
        help="Konsentrasi rata-rata hemoglobin dalam sel darah merah"
    )

if st.button("Klasifikasikan Kondisi", type="primary", use_container_width=True):
    with st.spinner("Menganalisis data..."):
        jenis_anemia, tingkat_keparahan = klasifikasi_anemia(gender, hb, mcv, mchc)

    if jenis_anemia and tingkat_keparahan:
        st.subheader("2. Hasil Klasifikasi")

        # Determine normal thresholds
        normal_hb = 13.0 if gender == 'Pria' else 12.0

        # Color coding for results
        if tingkat_keparahan == "Normal":
            severity_color = "🟢"
        elif tingkat_keparahan == "Ringan":
            severity_color = "🟡"
        elif tingkat_keparahan == "Sedang":
            severity_color = "🟠"
        else:
            severity_color = "🔴"

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Jenis Morfologi Sel",
                jenis_anemia,
                help="Berdasarkan ukuran sel darah merah (MCV) dan konsentrasi hemoglobin (MCHC)"
            )

        with col2:
            st.metric(
                "Tingkat Keparahan",
                f"{severity_color} {tingkat_keparahan}",
                help="Berdasarkan kadar hemoglobin"
            )

        # Detailed explanation
        st.subheader("3. Interpretasi Hasil")

        if tingkat_keparahan == "Normal":
            st.success(
                f"✅ **Kondisi Normal**: Kadar hemoglobin ({hb:.1f} g/dL) berada dalam rentang normal "
                f"untuk {'pria' if gender == 'Pria' else 'wanita'} (≥{normal_hb} g/dL)."
            )

            # Still show morphology info even if Hb is normal
            if jenis_anemia == "Mikrositik" and (mcv < 80 or mchc < 32):
                st.info("ℹ️ Meskipun hemoglobin normal, terdapat indikasi sel mikrositik yang mungkin perlu pemantauan.")
            elif jenis_anemia == "Makrositik" and mcv > 96:
                st.info("ℹ️ Meskipun hemoglobin normal, terdapat indikasi sel makrositik yang mungkin perlu pemantauan.")

        else:
            # Anemia detected
            penjelasan = {
                "Mikrositik": "Anemia dengan sel darah merah berukuran kecil (MCV < 80 fL). "
                            "Sering disebabkan oleh defisiensi zat besi atau talasemia.",
                "Normositik": "Anemia dengan sel darah merah berukuran normal (MCV 80-96 fL). "
                            "Dapat disebabkan oleh penyakit kronis, kehilangan darah akut, atau gagal ginjal.",
                "Makrositik": "Anemia dengan sel darah merah berukuran besar (MCV > 96 fL). "
                            "Sering disebabkan oleh defisiensi vitamin B12, folat, atau penyakit hati."
            }

            keparahan_info = {
                "Ringan": "Gejala mungkin ringan atau belum terasa jelas.",
                "Sedang": "Gejala mulai mengganggu aktivitas sehari-hari.",
                "Berat": "Memerlukan perhatian medis segera karena dapat mengganggu fungsi organ vital."
            }

            st.warning(
                f"⚠️ **Terdeteksi Anemia {jenis_anemia} - {tingkat_keparahan}**\n\n"
                f"{penjelasan[jenis_anemia]}\n\n"
                f"**Tingkat Keparahan**: {keparahan_info[tingkat_keparahan]}"
            )

        # Show input summary
        with st.expander("📊 Ringkasan Data Input"):
            col1, col2, col3 = st.columns(3)
            with col1:
                status_hb = "Normal" if hb >= normal_hb else "Rendah"
                st.metric("Hemoglobin", f"{hb:.1f} g/dL", delta=f"{status_hb}")

            with col2:
                if mcv < 80:
                    status_mcv = "Rendah (Mikrositik)"
                elif mcv > 96:
                    status_mcv = "Tinggi (Makrositik)"
                else:
                    status_mcv = "Normal"
                st.metric("MCV", f"{mcv:.1f} fL", delta=f"{status_mcv}")

            with col3:
                if mchc < 32:
                    status_mchc = "Rendah"
                elif mchc > 36:
                    status_mchc = "Tinggi"
                else:
                    status_mchc = "Normal"
                st.metric("MCHC", f"{mchc:.1f} g/dL", delta=f"{status_mchc}")

    else:
        st.error("❌ Terjadi kesalahan dalam perhitungan. Silakan periksa nilai input dan coba lagi.")

st.divider()
st.caption("💡 Sistem ini menggunakan logika fuzzy untuk memberikan interpretasi hasil laboratorium. Hasil bersifat simulatif dan tidak menggantikan konsultasi medis profesional.")
