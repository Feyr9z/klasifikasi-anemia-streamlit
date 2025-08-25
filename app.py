import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Tambahan: Validasi kombinasi nilai sebelum analisis
def validate_input_combination(hb_val, mcv_val, mchc_val, gender):
    """Validate input combination and provide warnings"""
    warnings = []

    # Validasi biologis
    if mcv_val < 60 and mchc_val > 35:
        warnings.append("⚠️ Kombinasi MCV sangat rendah dengan MCHC tinggi tidak biasa - periksa kembali nilai")

    if mcv_val > 110 and mchc_val < 30:
        warnings.append("⚠️ Kombinasi MCV sangat tinggi dengan MCHC rendah jarang terjadi")

    # Validasi konsistensi klinis
    normal_hb = 13.0 if gender == 'Pria' else 12.0
    if hb_val >= normal_hb and (mcv_val < 70 or mcv_val > 110):
        warnings.append("ℹ️ Hemoglobin normal dengan MCV abnormal - kemungkinan kondisi kompensasi")

    return warnings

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
        return None, None, None

    # Membership functions for Hemoglobin based on gender
    if gender == 'Pria':
        hb['berat'] = fuzz.trapmf(hb.universe, [5, 5, 8, 9])
        hb['sedang'] = fuzz.trimf(hb.universe, [8, 10, 12])
        hb['ringan'] = fuzz.trimf(hb.universe, [11, 12, 13])
        hb['normal'] = fuzz.trapmf(hb.universe, [12.5, 13, 20, 20])
    else:
        hb['berat'] = fuzz.trapmf(hb.universe, [5, 5, 8, 9])
        hb['sedang'] = fuzz.trimf(hb.universe, [8, 9.5, 11])
        hb['ringan'] = fuzz.trimf(hb.universe, [10, 11, 12])
        hb['normal'] = fuzz.trapmf(hb.universe, [11.5, 12, 20, 20])

    # Membership functions for MCV
    mcv['rendah'] = fuzz.trapmf(mcv.universe, [50, 50, 80, 85])
    mcv['normal'] = fuzz.trimf(mcv.universe, [80, 88, 96])
    mcv['tinggi'] = fuzz.trapmf(mcv.universe, [94, 100, 120, 120])

    # Membership functions for MCHC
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
        # Rules for anemia type classification
        rule1 = ctrl.Rule(mcv['rendah'] & mchc['rendah'], jenis['mikrositik'])
        rule2 = ctrl.Rule(mcv['rendah'] & mchc['normal'], jenis['mikrositik'])
        rule3 = ctrl.Rule(mcv['rendah'] & mchc['tinggi'], jenis['mikrositik'])
        rule4 = ctrl.Rule(mcv['normal'] & mchc['rendah'], jenis['normositik'])
        rule5 = ctrl.Rule(mcv['normal'] & mchc['normal'], jenis['normositik'])
        rule6 = ctrl.Rule(mcv['normal'] & mchc['tinggi'], jenis['normositik'])
        rule7 = ctrl.Rule(mcv['tinggi'] & mchc['rendah'], jenis['makrositik'])
        rule8 = ctrl.Rule(mcv['tinggi'] & mchc['normal'], jenis['makrositik'])
        rule9 = ctrl.Rule(mcv['tinggi'] & mchc['tinggi'], jenis['makrositik'])

        # Rules for severity classification
        rule10 = ctrl.Rule(hb['normal'], tingkat['normal'])
        rule11 = ctrl.Rule(hb['ringan'], tingkat['ringan'])
        rule12 = ctrl.Rule(hb['sedang'], tingkat['sedang'])
        rule13 = ctrl.Rule(hb['berat'], tingkat['berat'])

        jenis_rules = [rule1, rule2, rule3, rule4, rule5, rule6, rule7, rule8, rule9]
        tingkat_rules = [rule10, rule11, rule12, rule13]

        jenis_ctrl = ctrl.ControlSystem(jenis_rules)
        tingkat_ctrl = ctrl.ControlSystem(tingkat_rules)

        jenis_simulator = ctrl.ControlSystemSimulation(jenis_ctrl)
        tingkat_simulator = ctrl.ControlSystemSimulation(tingkat_ctrl)

    except Exception as e:
        st.error(f"Error in rules setup: {str(e)}")
        return None, None, None

    try:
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

        # Return membership functions for visualization
        membership_data = {
            'hb': hb, 'mcv': mcv, 'mchc': mchc, 'jenis': jenis, 'tingkat': tingkat,
            'hb_val': hb_val_bounded, 'mcv_val': mcv_val_bounded, 'mchc_val': mchc_val_bounded,
            'jenis_val': jenis_val, 'tingkat_val': tingkat_val
        }

        return jenis_label, tingkat_label, membership_data

    except Exception as e:
        st.error(f"Error in classification: {str(e)}")
        return None, None, None

def create_membership_plot(membership_var, var_name, current_val, gender=None):
    """Create interactive membership function plot"""
    fig = go.Figure()

    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']

    for i, (label, mf) in enumerate(membership_var.terms.items()):
        membership_values = fuzz.interp_membership(membership_var.universe, mf.mf, membership_var.universe)
        fig.add_trace(go.Scatter(
            x=membership_var.universe,
            y=membership_values,
            mode='lines',
            name=label.capitalize(),
            line=dict(color=colors[i % len(colors)], width=2),
            fill='tonexty' if i > 0 else 'tozeroy',
            opacity=0.6
        ))

    # Add current value indicator
    if current_val is not None:
        fig.add_vline(
            x=current_val,
            line_dash="dash",
            line_color="red",
            line_width=3,
            annotation_text=f"Input: {current_val:.1f}"
        )

    # Gender-specific reference lines for hemoglobin
    if var_name == "Hemoglobin" and gender:
        normal_threshold = 13.0 if gender == 'Pria' else 12.0
        fig.add_vline(
            x=normal_threshold,
            line_dash="dot",
            line_color="green",
            line_width=2,
            annotation_text=f"Normal {gender}: ≥{normal_threshold}"
        )

    fig.update_layout(
        title=f"Fungsi Keanggotaan - {var_name}",
        xaxis_title=f"{var_name} Value",
        yaxis_title="Membership Degree",
        height=400,
        showlegend=True,
        template="plotly_white"
    )

    return fig

def create_result_radar_chart(hb_val, mcv_val, mchc_val, gender):
    """Create radar chart comparing input values to normal ranges"""

    # Normal ranges
    if gender == 'Pria':
        normal_hb_min, normal_hb_max = 13.0, 17.0
    else:
        normal_hb_min, normal_hb_max = 12.0, 15.5

    normal_mcv_min, normal_mcv_max = 80, 96
    normal_mchc_min, normal_mchc_max = 32, 36

    # Calculate percentages relative to normal range
    hb_pct = min(100, max(0, ((hb_val - normal_hb_min) / (normal_hb_max - normal_hb_min)) * 100))
    mcv_pct = min(100, max(0, ((mcv_val - normal_mcv_min) / (normal_mcv_max - normal_mcv_min)) * 100))
    mchc_pct = min(100, max(0, ((mchc_val - normal_mchc_min) / (normal_mchc_max - normal_mchc_min)) * 100))

    fig = go.Figure()

    # Patient values
    fig.add_trace(go.Scatterpolar(
        r=[hb_pct, mcv_pct, mchc_pct],
        theta=['Hemoglobin', 'MCV', 'MCHC'],
        fill='toself',
        name='Nilai Pasien',
        line_color='rgb(255, 99, 71)',
        fillcolor='rgba(255, 99, 71, 0.3)'
    ))

    # Normal range (100% = upper normal)
    fig.add_trace(go.Scatterpolar(
        r=[100, 100, 100],
        theta=['Hemoglobin', 'MCV', 'MCHC'],
        fill='toself',
        name='Batas Normal Atas',
        line_color='rgb(50, 205, 50)',
        fillcolor='rgba(50, 205, 50, 0.1)'
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 120]
            )
        ),
        showlegend=True,
        title="Perbandingan dengan Nilai Normal",
        height=400
    )

    return fig

def create_classification_distribution():
    """Create sample data distribution for different anemia types"""
    np.random.seed(42)

    # Generate sample data for different anemia types
    n_samples = 100

    # Mikrositik (Iron deficiency)
    mikro_hb = np.random.normal(9.5, 1.5, n_samples//3)
    mikro_mcv = np.random.normal(75, 5, n_samples//3)
    mikro_type = ['Mikrositik'] * (n_samples//3)

    # Normositik (Chronic disease)
    normo_hb = np.random.normal(10.5, 1.0, n_samples//3)
    normo_mcv = np.random.normal(88, 4, n_samples//3)
    normo_type = ['Normositik'] * (n_samples//3)

    # Makrositik (B12/Folate deficiency)
    makro_hb = np.random.normal(9.0, 1.2, n_samples//3)
    makro_mcv = np.random.normal(105, 8, n_samples//3)
    makro_type = ['Makrositik'] * (n_samples//3)

    df = pd.DataFrame({
        'Hemoglobin': np.concatenate([mikro_hb, normo_hb, makro_hb]),
        'MCV': np.concatenate([mikro_mcv, normo_mcv, makro_mcv]),
        'Type': mikro_type + normo_type + makro_type
    })

    return df

def create_scatter_plot_with_patient(df, patient_hb, patient_mcv, patient_type):
    """Create scatter plot showing patient position relative to typical patterns"""

    fig = px.scatter(df, x='MCV', y='Hemoglobin', color='Type',
                     title="Distribusi Pola Anemia (Data Simulasi)",
                     color_discrete_map={
                         'Mikrositik': '#FF6B6B',
                         'Normositik': '#4ECDC4',
                         'Makrositik': '#45B7D1'
                     })

    # Add patient point
    fig.add_scatter(x=[patient_mcv], y=[patient_hb],
                   mode='markers',
                   marker=dict(size=15, color='red', symbol='star',
                             line=dict(width=2, color='darkred')),
                   name=f'Pasien ({patient_type})')

    # Add reference lines
    fig.add_hline(y=12, line_dash="dash", line_color="green",
                  annotation_text="Normal Hb (Wanita)")
    fig.add_hline(y=13, line_dash="dash", line_color="blue",
                  annotation_text="Normal Hb (Pria)")
    fig.add_vline(x=80, line_dash="dot", line_color="gray",
                  annotation_text="MCV Normal Min")
    fig.add_vline(x=96, line_dash="dot", line_color="gray",
                  annotation_text="MCV Normal Max")

    fig.update_layout(height=500, template="plotly_white")

    return fig

# Streamlit UI
st.set_page_config(
    page_title="Sistem Klasifikasi Anemia Advanced",
    page_icon="🩸",
    layout="wide"
)

st.title("🩸 Sistem Klasifikasi Anemia Advanced")
st.header("Dengan Visualisasi Logika Fuzzy Mamdani")

st.warning(
    "PERHATIAN: Hasil dari sistem ini adalah interpretasi simulatif dan edukatif, "
    "bukan diagnosis medis resmi. Selalu konsultasikan dengan tenaga medis profesional "
    "untuk diagnosis yang akurat."
)

# Sidebar for navigation
with st.sidebar:
    st.header("📋 Navigasi")
    section = st.radio("Pilih Bagian:", [
        "🔬 Input & Klasifikasi",
        "📊 Visualisasi Fuzzy",
        "📈 Analisis Distribusi",
        "ℹ️ Informasi Medis"
    ])

if section == "🔬 Input & Klasifikasi":
    st.subheader("Input Data Pasien & Hasil Klasifikasi")

    # Gender selection
    gender = st.radio(
        "Pilih Jenis Kelamin",
        options=['Pria', 'Wanita'],
        horizontal=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        hb = st.number_input(
            "Hemoglobin (g/dL)",
            min_value=5.0,
            max_value=20.0,
            value=13.0 if gender == 'Pria' else 12.0,
            step=0.1
        )

    # Enhanced UX untuk MCV input
    with col2:
        mcv = st.number_input(
            "MCV (fL)",
            min_value=50.0,
            max_value=120.0,
            value=88.0,
            step=0.1,
            help="Mean Corpuscular Volume - Volume rata-rata sel darah merah"
        )

        # Warning untuk nilai MCV ekstrem
        if mcv < 60:
            st.warning("⚠️ Nilai MCV sangat rendah - kemungkinan anemia mikrositik berat")
        elif mcv < 70:
            st.info("ℹ️ Nilai MCV rendah - mengarah ke anemia mikrositik")
        elif mcv > 110:
            st.warning("⚠️ Nilai MCV sangat tinggi - kemungkinan anemia makrositik berat")
        elif mcv > 100:
            st.info("ℹ️ Nilai MCV tinggi - mengarah ke anemia makrositik")

        # Progress bar untuk visualisasi range
        mcv_progress = min(100, max(0, ((mcv - 50) / (120 - 50)) * 100))
        st.progress(mcv_progress / 100, text=f"Range: {mcv:.1f} fL")

    # Enhanced UX untuk MCHC input
    with col3:
        mchc = st.number_input(
            "MCHC (g/dL)",
            min_value=25.0,
            max_value=40.0,
            value=34.0,
            step=0.1,
            help="Mean Corpuscular Hemoglobin Concentration - Konsentrasi Hb rata-rata dalam sel"
        )

        # Warning untuk nilai MCHC ekstrem
        if mchc < 28:
            st.error("🚨 Nilai MCHC sangat rendah - hipokromik berat")
        elif mchc < 30:
            st.warning("⚠️ Nilai MCHC rendah - hipokromik")
        elif mchc < 32:
            st.info("ℹ️ Nilai MCHC sedikit rendah")
        elif mchc > 37:
            st.warning("⚠️ Nilai MCHC tinggi - kemungkinan sferositosis atau lab error")
        elif mchc > 39:
            st.error("🚨 Nilai MCHC sangat tinggi - periksa ulang sampel")

        # Progress bar untuk visualisasi range
        mchc_progress = min(100, max(0, ((mchc - 25) / (40 - 25)) * 100))
        st.progress(mchc_progress / 100, text=f"Range: {mchc:.1f} g/dL")

    # Tambahkan validasi sebelum button analisis
    validation_warnings = validate_input_combination(hb, mcv, mchc, gender)
    if validation_warnings:
        for warning in validation_warnings:
            st.warning(warning)

    # Enhanced button dengan kondisi
    analysis_ready = True
    if mcv < 50.1 or mcv > 119.9:
        st.error("❌ Nilai MCV di luar rentang yang dapat dianalisis")
        analysis_ready = False

    if mchc < 25.1 or mchc > 39.9:
        st.error("❌ Nilai MCHC di luar rentang yang dapat dianalisis")
        analysis_ready = False

    # Info tooltip untuk referensi cepat
    st.info("""
    📋 **Referensi Cepat:**
    - **MCV Normal**: 80-96 fL | **Mikrositik**: <80 fL | **Makrositik**: >96 fL
    - **MCHC Normal**: 32-36 g/dL | **Hipokromik**: <32 g/dL | **Hiperkromik**: >36 g/dL
    """)

    # Preview klasifikasi real-time
    with st.expander("🔍 Preview Klasifikasi Real-time"):
        if 50 < mcv < 120 and 25 < mchc < 40:
            if mcv < 80:
                preview_type = "Mikrositik"
            elif mcv > 96:
                preview_type = "Makrositik"
            else:
                preview_type = "Normositik"

            st.write(f"Berdasarkan MCV ({mcv:.1f}) → **{preview_type}**")

            normal_hb_threshold = 13.0 if gender == 'Pria' else 12.0
            if hb < normal_hb_threshold:
                severity_preview = "Ada Anemia"
            else:
                severity_preview = "Normal"

            st.write(f"Berdasarkan Hb ({hb:.1f}) → **{severity_preview}**")
        else:
            st.write("Masukkan nilai dalam rentang normal untuk preview")

    # Button dengan validasi
    if analysis_ready:
        if st.button("🔍 Analisis Lengkap", type="primary", use_container_width=True):
            with st.spinner("Melakukan analisis komprehensif..."):
                result = klasifikasi_anemia(gender, hb, mcv, mchc)
            # SISA CODE ANALYSIS TETAP SAMA, JANGAN DIUBAH
    else:
        st.button("🔍 Analisis Lengkap", type="primary", use_container_width=True, disabled=True)
        st.error("Perbaiki nilai input terlebih dahulu sebelum melakukan analisis")

        if result[0] and result[1]:
            jenis_anemia, tingkat_keparahan, membership_data = result

            # Store results in session state for other sections
            st.session_state.update({
                'results': (jenis_anemia, tingkat_keparahan, membership_data),
                'input_values': (gender, hb, mcv, mchc)
            })

            # Results display
            st.subheader("🎯 Hasil Klasifikasi")

            normal_hb = 13.0 if gender == 'Pria' else 12.0

            col1, col2, col3 = st.columns(3)

            with col1:
                if tingkat_keparahan == "Normal":
                    st.success(f"✅ **{tingkat_keparahan}**")
                elif tingkat_keparahan == "Ringan":
                    st.warning(f"⚠️ **Anemia {tingkat_keparahan}**")
                else:
                    st.error(f"🚨 **Anemia {tingkat_keparahan}**")

            with col2:
                st.info(f"🔬 **Jenis: {jenis_anemia}**")

            with col3:
                st.metric("Hemoglobin", f"{hb:.1f} g/dL",
                         f"{hb - normal_hb:+.1f} dari normal")

            # Radar chart
            st.subheader("📊 Perbandingan dengan Nilai Normal")
            radar_fig = create_result_radar_chart(hb, mcv, mchc, gender)
            st.plotly_chart(radar_fig, use_container_width=True)

            # Detailed interpretation
            st.subheader("📋 Interpretasi Medis")

            if tingkat_keparahan != "Normal":
                interpretasi = {
                    "Mikrositik": {
                        "deskripsi": "Sel darah merah berukuran kecil (MCV < 80 fL)",
                        "penyebab": "Defisiensi zat besi, Talasemia, Penyakit kronis",
                        "tindakan": "Evaluasi status besi, Tes hemoglobin elektroforesis"
                    },
                    "Normositik": {
                        "deskripsi": "Sel darah merah berukuran normal (MCV 80-96 fL)",
                        "penyebab": "Penyakit ginjal kronis, Kehilangan darah akut, Penyakit kronis",
                        "tindakan": "Evaluasi fungsi ginjal, Cari sumber perdarahan"
                    },
                    "Makrositik": {
                        "deskripsi": "Sel darah merah berukuran besar (MCV > 96 fL)",
                        "penyebab": "Defisiensi B12/Folat, Hipotiroid, Penyakit hati",
                        "tindakan": "Periksa B12, folat, fungsi tiroid dan hati"
                    }
                }

                info = interpretasi[jenis_anemia]

                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"**📝 Deskripsi:**\n{info['deskripsi']}")
                    st.markdown(f"**🔍 Kemungkinan Penyebab:**\n{info['penyebab']}")

                with col2:
                    st.markdown(f"**⚕️ Tindakan Lanjutan:**\n{info['tindakan']}")

                    severity_advice = {
                        "Ringan": "Monitoring rutin, perbaikan nutrisi",
                        "Sedang": "Evaluasi medis, pertimbangkan terapi",
                        "Berat": "Rujukan segera ke spesialis hematologi"
                    }
                    st.markdown(f"**🚨 Rekomendasi:**\n{severity_advice.get(tingkat_keparahan, 'Konsultasi dokter')}")

elif section == "📊 Visualisasi Fuzzy":
    st.subheader("Visualisasi Fungsi Keanggotaan Fuzzy")

    if 'results' in st.session_state:
        jenis_anemia, tingkat_keparahan, membership_data = st.session_state['results']
        gender, hb, mcv, mchc = st.session_state['input_values']

        # Create tabs for different visualizations
        tab1, tab2, tab3 = st.tabs(["🔬 Input Variables", "📊 Output Variables", "🎯 Activation Levels"])

        with tab1:
            col1, col2 = st.columns(2)

            with col1:
                hb_fig = create_membership_plot(membership_data['hb'], "Hemoglobin", hb, gender)
                st.plotly_chart(hb_fig, use_container_width=True)

                mcv_fig = create_membership_plot(membership_data['mcv'], "MCV", mcv)
                st.plotly_chart(mcv_fig, use_container_width=True)

            with col2:
                mchc_fig = create_membership_plot(membership_data['mchc'], "MCHC", mchc)
                st.plotly_chart(mchc_fig, use_container_width=True)

        with tab2:
            col1, col2 = st.columns(2)

            with col1:
                jenis_fig = create_membership_plot(membership_data['jenis'], "Jenis Anemia", membership_data['jenis_val'])
                st.plotly_chart(jenis_fig, use_container_width=True)

            with col2:
                tingkat_fig = create_membership_plot(membership_data['tingkat'], "Tingkat Keparahan", membership_data['tingkat_val'])
                st.plotly_chart(tingkat_fig, use_container_width=True)

        with tab3:
            st.markdown("### Tingkat Aktivasi untuk Setiap Kategori")

            # Calculate membership degrees
            hb_memberships = {}
            for label, mf in membership_data['hb'].terms.items():
                degree = fuzz.interp_membership(membership_data['hb'].universe, mf.mf, hb)
                hb_memberships[label] = degree

            mcv_memberships = {}
            for label, mf in membership_data['mcv'].terms.items():
                degree = fuzz.interp_membership(membership_data['mcv'].universe, mf.mf, mcv)
                mcv_memberships[label] = degree

            mchc_memberships = {}
            for label, mf in membership_data['mchc'].terms.items():
                degree = fuzz.interp_membership(membership_data['mchc'].universe, mf.mf, mchc)
                mchc_memberships[label] = degree

            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("**Hemoglobin Memberships:**")
                for label, degree in hb_memberships.items():
                    st.metric(label.capitalize(), f"{degree:.3f}")

            with col2:
                st.markdown("**MCV Memberships:**")
                for label, degree in mcv_memberships.items():
                    st.metric(label.capitalize(), f"{degree:.3f}")

            with col3:
                st.markdown("**MCHC Memberships:**")
                for label, degree in mchc_memberships.items():
                    st.metric(label.capitalize(), f"{degree:.3f}")

    else:
        st.info("👆 Silakan lakukan klasifikasi terlebih dahulu di bagian 'Input & Klasifikasi'")

elif section == "📈 Analisis Distribusi":
    st.subheader("Analisis Distribusi Pola Anemia")

    # Generate sample data
    df_sample = create_classification_distribution()

    if 'results' in st.session_state:
        jenis_anemia, tingkat_keparahan, membership_data = st.session_state['results']
        gender, hb, mcv, mchc = st.session_state['input_values']

        # Scatter plot with patient position
        scatter_fig = create_scatter_plot_with_patient(df_sample, hb, mcv, jenis_anemia)
        st.plotly_chart(scatter_fig, use_container_width=True)

        # Distribution statistics
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📊 Statistik Distribusi")
            stats_df = df_sample.groupby('Type').agg({
                'Hemoglobin': ['mean', 'std'],
                'MCV': ['mean', 'std']
            }).round(2)
            st.dataframe(stats_df)

        with col2:
            st.subheader("🎯 Posisi Pasien")
            patient_stats = pd.DataFrame({
                'Parameter': ['Hemoglobin', 'MCV', 'MCHC'],
                'Nilai': [hb, mcv, mchc],
                'Status': [
                    'Normal' if hb >= (13.0 if gender == 'Pria' else 12.0) else 'Rendah',
                    'Normal' if 80 <= mcv <= 96 else ('Rendah' if mcv < 80 else 'Tinggi'),
                    'Normal' if 32 <= mchc <= 36 else ('Rendah' if mchc < 32 else 'Tinggi')
                ]
            })
            st.dataframe(patient_stats, use_container_width=True)

    else:
        # Show sample distribution without patient
        fig = px.scatter(df_sample, x='MCV', y='Hemoglobin', color='Type',
                        title="Distribusi Pola Anemia (Data Simulasi)")
        st.plotly_chart(fig, use_container_width=True)
        st.info("👆 Lakukan klasifikasi untuk melihat posisi pasien pada distribusi")

elif section == "ℹ️ Informasi Medis":
    st.subheader("Informasi Medis dan Referensi")

    tab1, tab2, tab3, tab4 = st.tabs(["📚 Nilai Normal", "🩺 Jenis Anemia", "⚕️ Interpretasi Klinis", "📋 About System"])

    with tab1:
        st.markdown("""
        ### 📋 Nilai Referensi Normal

        | Parameter | Pria | Wanita | Satuan |
        |-----------|------|--------|---------|
        | **Hemoglobin** | 13.0 - 17.0 | 12.0 - 15.5 | g/dL |
        | **MCV** | 80 - 96 | 80 - 96 | fL |
        | **MCHC** | 32 - 36 | 32 - 36 | g/dL |

        ### 🎯 Kriteria Anemia (WHO)
        - **Pria**: Hb < 13.0 g/dL
        - **Wanita**: Hb < 12.0 g/dL
        - **Anak 6-14 tahun**: Hb < 12.0 g/dL
        - **Anak 6 bulan-6 tahun**: Hb < 11.0 g/dL

        ### 📊 Tingkat Keparahan Anemia
        - **Ringan**: Hb 10.0 - 12.9 g/dL (wanita), 10.0 - 13.9 g/dL (pria)
        - **Sedang**: 8.0 - 9.9 g/dL
        - **Berat**: < 8.0 g/dL
        """)

    with tab2:
        st.markdown("""
        ### 🔬 Klasifikasi Morfologis Anemia

        #### 1. Anemia Mikrositik (MCV < 80 fL)
        - **Defisiensi Besi**: MCV rendah, MCHC rendah, Feritin rendah
        - **Talasemia**: MCV sangat rendah, jumlah sel darah merah normal/tinggi
        - **Anemia Penyakit Kronis**: MCV normal/mikrositik ringan

        #### 2. Anemia Normositik (MCV 80-96 fL)
        - **Anemia Penyakit Kronis**
        - **Anemia Hemolitik**
        - **Anemia Aplastik**
        - **Kehilangan Darah Akut**

        #### 3. Anemia Makrositik (MCV > 96 fL)
        - **Defisiensi Vitamin B12**
        - **Defisiensi Folat**
        - **Penyakit Hati**
        - **Hipotiroidisme**
        - **Penggunaan Obat-obatan**
        """)

    with tab3:
        st.markdown("""
        ### ⚕️ Pendekatan Diagnosis Anemia

        #### 🩸 Pemeriksaan Awal
        - Hitung darah lengkap (HDL)
        - Indeks eritrosit (MCV, MCH, MCHC)
        - Apusan darah tepi

        #### 🔍 Pemeriksaan Penunjang
        - **Mikrositik**: Feritin, TIBC, saturasi transferin
        - **Makrositik**: Vitamin B12, folat, TSH, LFT
        - **Normositik**: Retikulosit, LDH, bilirubin, tes fungsi ginjal

        #### 📋 Algoritma Diagnosis
        1. Tentukan ada/tidak anemia (berdasarkan Hb dan jenis kelamin)
        2. Klasifikasi berdasarkan MCV
        3. Evaluasi apusan darah tepi
        4. Pemeriksaan penunjang sesuai kecurigaan
        5. Diagnosis definitif dan penatalaksanaan
        """)

    with tab4:
        st.markdown("""
        ### 📋 Tentang Sistem Ini

        #### 🎯 Tujuan
        Sistem ini dikembangkan untuk tujuan edukasi dan simulasi klasifikasi anemia menggunakan logika fuzzy Mamdani.

        #### ⚙️ Metodologi
        - **Sistem Fuzzy**: Mamdani fuzzy inference system
        - **Input**: Hemoglobin, MCV, MCHC
        - **Output**: Jenis anemia dan tingkat keparahan
        - **Aturan**: 13 rules fuzzy yang mengikuti pedoman klinis

        #### 📊 Basis Pengetahuan
        Sistem menggunakan kriteria dari:
        - World Health Organization (WHO)
        - Textbook of Hematology
        - Pedoman praktik klinis

        #### ⚠️ Disclaimer
        **Sistem ini bukan pengganti diagnosis medis profesional.** Hasil yang diperoleh bersifat simulatif dan edukatif. Selalu konsultasikan dengan tenaga medis untuk diagnosis dan penatalaksanaan yang tepat.

        #### 🏥 Dalam Kasus Darurat
        Jika mengalami gejala anemia berat seperti:
        - Sesak napas
        - Nyeri dada
        - Pingsan
        - Denyut jantung sangat cepat

        Segera cari pertolongan medis darurat!
        """)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p><em>Sistem Edukasi Klasifikasi Anemia - Logika Fuzzy Mamdani</em></p>
        <p><small>Disclaimer: Hasil simulasi, bukan diagnosis medis resmi</small></p>
    </div>
    """,
    unsafe_allow_html=True
)
