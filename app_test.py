import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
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
        return None, None, None

    # Membership functions for Hemoglobin based on gender and pregnancy status
    if gender == 'Pria':
        hb['berat'] = fuzz.trapmf(hb.universe, [5, 5, 8, 8])
        hb['sedang'] = fuzz.trimf(hb.universe, [8, 9.5, 11])
        hb['ringan'] = fuzz.trimf(hb.universe, [10.9, 11.95, 13])
        hb['normal'] = fuzz.trapmf(hb.universe, [12.9, 13, 20, 20])
    elif gender == 'Wanita':
        hb['berat'] = fuzz.trapmf(hb.universe, [5, 5, 8, 8])
        hb['sedang'] = fuzz.trimf(hb.universe, [8, 9, 10])
        hb['ringan'] = fuzz.trimf(hb.universe, [10.9, 11.45, 12])
        hb['normal'] = fuzz.trapmf(hb.universe, [11.9, 12, 20, 20])
    else:  # Wanita Hamil
        hb['berat'] = fuzz.trapmf(hb.universe, [5, 5, 7, 7])
        hb['sedang'] = fuzz.trimf(hb.universe, [7, 8.5, 10])
        hb['ringan'] = fuzz.trimf(hb.universe, [9.9, 10.45, 11])
        hb['normal'] = fuzz.trapmf(hb.universe, [10.9, 11, 20, 20])

    # Membership functions for MCV (sesuai Tabel 2)
    mcv['rendah'] = fuzz.trapmf(mcv.universe, [50, 50, 79, 80])
    mcv['normal'] = fuzz.trimf(mcv.universe, [79, 88, 96])
    mcv['tinggi'] = fuzz.trapmf(mcv.universe, [96, 97, 120, 120])

    # Membership functions for MCHC (sesuai Tabel 2)
    mchc['rendah'] = fuzz.trapmf(mchc.universe, [25, 25, 31.9, 32])
    mchc['normal'] = fuzz.trimf(mchc.universe, [31.9, 34, 36])
    mchc['tinggi'] = fuzz.trapmf(mchc.universe, [36, 36.1, 40, 40])

    # Output membership functions untuk jenis anemia (lebih detail sesuai Tabel 3)
    jenis['mikrositik_hipokromik'] = fuzz.trimf(jenis.universe, [0, 2, 4])
    jenis['mikrositik_normokromik'] = fuzz.trimf(jenis.universe, [3, 4, 5])
    jenis['normositik_normokromik'] = fuzz.trimf(jenis.universe, [4, 5, 6])
    jenis['makrositik'] = fuzz.trimf(jenis.universe, [5, 7.5, 10])

    # Output membership functions untuk tingkat keparahan
    tingkat['normal'] = fuzz.trimf(tingkat.universe, [0, 1, 2])
    tingkat['ringan'] = fuzz.trimf(tingkat.universe, [1.5, 3.5, 5.5])
    tingkat['sedang'] = fuzz.trimf(tingkat.universe, [4, 6, 8])
    tingkat['berat'] = fuzz.trimf(tingkat.universe, [7, 8.5, 10])

    try:
        # Rules for anemia type classification (sesuai Tabel 3)
        rule1 = ctrl.Rule(mcv['rendah'] & mchc['rendah'], jenis['mikrositik_hipokromik'])
        rule2 = ctrl.Rule(mcv['rendah'] & mchc['normal'], jenis['mikrositik_normokromik'])
        rule3 = ctrl.Rule(mcv['normal'] & mchc['normal'], jenis['normositik_normokromik'])
        rule4 = ctrl.Rule(mcv['tinggi'], jenis['makrositik'])

        # Rules for severity classification (sesuai Tabel 1)
        rule5 = ctrl.Rule(hb['normal'], tingkat['normal'])
        rule6 = ctrl.Rule(hb['ringan'], tingkat['ringan'])
        rule7 = ctrl.Rule(hb['sedang'], tingkat['sedang'])
        rule8 = ctrl.Rule(hb['berat'], tingkat['berat'])

        jenis_rules = [rule1, rule2, rule3, rule4]
        tingkat_rules = [rule5, rule6, rule7, rule8]

        jenis_ctrl = ctrl.ControlSystem(jenis_rules)
        tingkat_ctrl = ctrl.ControlSystem(tingkat_rules)

        jenis_simulator = ctrl.ControlSystemSimulation(jenis_ctrl)
        tingkat_simulator = ctrl.ControlSystemSimulation(tingkat_ctrl)

    except Exception as e:
        st.error(f"Error in rules setup: {str(e)}")
        return None, None, None

    try:
        # Bound values to avoid out-of-range errors
        hb_val_bounded = max(5.1, min(20.9, hb_val))
        mcv_val_bounded = max(50.1, min(120.9, mcv_val))
        mchc_val_bounded = max(25.1, min(40.9, mchc_val))

        # Compute type classification
        jenis_simulator.input['mcv'] = mcv_val_bounded
        jenis_simulator.input['mchc'] = mchc_val_bounded
        jenis_simulator.compute()
        jenis_val = jenis_simulator.output['jenis_anemia']

        # Determine anemia type based on output value
        if jenis_val <= 3.5:
            jenis_label = "Mikrositik Hipokromik"
        elif jenis_val <= 4.5:
            jenis_label = "Mikrositik Normokromik"
        elif jenis_val <= 5.5:
            jenis_label = "Normositik Normokromik"
        else:
            jenis_label = "Makrositik"

        # Compute severity classification
        tingkat_simulator.input['hemoglobin'] = hb_val_bounded
        tingkat_simulator.compute()
        tingkat_val = tingkat_simulator.output['tingkat_keparahan']

        # Determine severity based on output value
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
        if gender == 'Pria':
            normal_threshold = 13.0
        elif gender == 'Wanita':
            normal_threshold = 12.0
        else:  # Wanita Hamil
            normal_threshold = 11.0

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

    # Normal ranges based on gender
    if gender == 'Pria':
        normal_hb_min, normal_hb_max = 13.0, 17.0
    elif gender == 'Wanita':
        normal_hb_min, normal_hb_max = 12.0, 15.5
    else:  # Wanita Hamil
        normal_hb_min, normal_hb_max = 11.0, 14.0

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

    # Mikrositik Hipokromik (Iron deficiency)
    mikro_hb = np.random.normal(9.5, 1.5, n_samples//4)
    mikro_mcv = np.random.normal(70, 5, n_samples//4)
    mikro_type = ['Mikrositik Hipokromik'] * (n_samples//4)

    # Mikrositik Normokromik (Early iron deficiency/Thalassemia minor)
    mikronormo_hb = np.random.normal(10.0, 1.0, n_samples//4)
    mikronormo_mcv = np.random.normal(75, 4, n_samples//4)
    mikronormo_type = ['Mikrositik Normokromik'] * (n_samples//4)

    # Normositik Normokromik (Chronic disease)
    normo_hb = np.random.normal(10.5, 1.0, n_samples//4)
    normo_mcv = np.random.normal(88, 4, n_samples//4)
    normo_type = ['Normositik Normokromik'] * (n_samples//4)

    # Makrositik (B12/Folate deficiency)
    makro_hb = np.random.normal(9.0, 1.2, n_samples//4)
    makro_mcv = np.random.normal(105, 8, n_samples//4)
    makro_type = ['Makrositik'] * (n_samples//4)

    df = pd.DataFrame({
        'Hemoglobin': np.concatenate([mikro_hb, mikronormo_hb, normo_hb, makro_hb]),
        'MCV': np.concatenate([mikro_mcv, mikronormo_mcv, normo_mcv, makro_mcv]),
        'Type': mikro_type + mikronormo_type + normo_type + makro_type
    })

    return df

def create_scatter_plot_with_patient(df, patient_hb, patient_mcv, patient_type):
    """Create scatter plot showing patient position relative to typical patterns"""

    fig = px.scatter(df, x='MCV', y='Hemoglobin', color='Type',
                     title="Distribusi Pola Anemia (Data Simulasi)",
                     color_discrete_map={
                         'Mikrositik Hipokromik': '#FF6B6B',
                         'Mikrositik Normokromik': '#FFA07A',
                         'Normositik Normokromik': '#4ECDC4',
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
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Sistem Klasifikasi Anemia Advanced 🏥")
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
        options=['Pria', 'Wanita', 'Wanita Hamil'],
        horizontal=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        # Set default values based on gender
        if gender == 'Pria':
            default_hb = 14.0
        elif gender == 'Wanita':
            default_hb = 13.0
        else:  # Wanita Hamil
            default_hb = 11.5

        hb = st.number_input(
            "Hemoglobin (g/dL)",
            min_value=5.0,
            max_value=20.0,
            value=default_hb,
            step=0.1
        )

    with col2:
        mcv = st.number_input(
            "MCV (fL)",
            min_value=50.0,
            max_value=120.0,
            value=88.0,
            step=0.1
        )

    with col3:
        mchc = st.number_input(
            "MCHC (g/dL)",
            min_value=25.0,
            max_value=40.0,
            value=34.0,
            step=0.1
        )

    if st.button("🔍 Analisis Lengkap", type="primary", use_container_width=True):
        with st.spinner("Melakukan analisis komprehensif..."):
            result = klasifikasi_anemia(gender, hb, mcv, mchc)

        if result[0] and result[1]:
            jenis_anemia, tingkat_keparahan, membership_data = result

            # Store results in session state for other sections
            st.session_state.update({
                'results': (jenis_anemia, tingkat_keparahan, membership_data),
                'input_values': (gender, hb, mcv, mchc)
            })

            # Results display
            st.subheader("🎯 Hasil Klasifikasi")

            # Set normal Hb based on gender
            if gender == 'Pria':
                normal_hb = 13.0
            elif gender == 'Wanita':
                normal_hb = 12.0
            else:  # Wanita Hamil
                normal_hb = 11.0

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
                    "Mikrositik Hipokromik": {
                        "deskripsi": "Sel darah merah berukuran kecil dan hipokromik (MCV < 80 fL, MCHC < 32 g/dL)",
                        "penyebab": "Defisiensi zat besi, Talasemia, Anemia sideroblastik",
                        "tindakan": "Feritin, Kadar besi serum, Transferin, TIBC"
                    },
                    "Mikrositik Normokromik": {
                        "deskripsi": "Sel darah merah berukuran kecil dengan warna normal (MCV < 80 fL, MCHC normal)",
                        "penyebab": "Anemia penyakit kronis stadium awal, Talasemia minor",
                        "tindakan": "Feritin, Protein C-reaktif, Laju endap darah"
                    },
                    "Normositik Normokromik": {
                        "deskripsi": "Sel darah merah berukuran dan warna normal (MCV 80-96 fL, MCHC 32-36 g/dL)",
                        "penyebab": "Anemia penyakit kronis, Gangguan sumsum tulang, Perdarahan akut",
                        "tindakan": "Retikulosit, Laju endap darah, Pemeriksaan feses, Tes fungsi ginjal"
                    },
                    "Makrositik": {
                        "deskripsi": "Sel darah merah berukuran besar (MCV > 96 fL)",
                        "penyebab": "Defisiensi vitamin B12, Defisiensi asam folat, Hipotiroid, Konsumsi alkohol berlebihan",
                        "tindakan": "Kadar vitamin B12, Kadar asam folat, Pemeriksaan hormon tiroid, Tes fungsi hati"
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
            # Set normal ranges based on gender
            if gender == 'Pria':
                normal_hb_min, normal_hb_max = 13.0, 17.0
            elif gender == 'Wanita':
                normal_hb_min, normal_hb_max = 12.0, 15.5
            else:  # Wanita Hamil
                normal_hb_min, normal_hb_max = 11.0, 14.0

            patient_stats = pd.DataFrame({
                'Parameter': ['Hemoglobin', 'MCV', 'MCHC'],
                'Nilai': [hb, mcv, mchc],
                'Status': [
                    'Normal' if normal_hb_min <= hb <= normal_hb_max else ('Rendah' if hb < normal_hb_min else 'Tinggi'),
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
        ### 📋 Nilai Referensi Normal (WHO)

        | Parameter | Pria | Wanita | Wanita Hamil | Satuan |
        |-----------|------|--------|--------------|---------|
        | **Hemoglobin** | 13.0 - 17.0 | 12.0 - 15.5 | 11.0 - 14.0 | g/dL |
        | **MCV** | 80 - 96 | 80 - 96 | 80 - 96 | fL |
        | **MCHC** | 32 - 36 | 32 - 36 | 32 - 36 | g/dL |

        ### 🎯 Kriteria Anemia (WHO)
        - **Pria**: Hb < 13.0 g/dL
        - **Wanita**: Hb < 12.0 g/dL
        - **Wanita Hamil**: Hb < 11.0 g/dL
        - **Anak 6-14 tahun**: Hb < 12.0 g/dL
        - **Anak 6 bulan-6 tahun**: Hb < 11.0 g/dL

        ### 📊 Tingkat Keparahan Anemia
        | Populasi | Ringan | Sedang | Berat | Normal |
        |----------|--------|--------|-------|--------|
        | **Pria** | 11.0 - 12.9 | 8.0 - 10.9 | < 8.0 | ≥ 13.0 |
        | **Wanita** | 11.0 - 11.9 | 8.0 - 10.9 | < 8.0 | ≥ 12.0 |
        | **Wanita Hamil** | 10.0 - 10.9 | 7.0 - 9.9 | < 7.0 | ≥ 11.0 |
        """)

    with tab2:
        st.markdown("""
        ### 🔬 Klasifikasi Morfologis Anemia (Berdasarkan MCV dan MCHC)

        #### 1. Anemia Mikrositik Hipokromik (MCV < 80 fL, MCHC < 32 g/dL)
        - **Defisiensi Besi**: MCV rendah, MCHC rendah, Feritin rendah
        - **Talasemia**: MCV sangat rendah, jumlah sel darah merah normal/tinggi
        - **Anemia Sideroblastik**: Sel darah merah dengan cincin sideroblas

        #### 2. Anemia Mikrositik Normokromik (MCV < 80 fL, MCHC normal)
        - **Anemia Penyakit Kronis stadium awal**
        - **Talasemia minor**

        #### 3. Anemia Normositik Normokromik (MCV 80-96 fL, MCHC 32-36 g/dL)
        - **Anemia Penyakit Kronis**
        - **Anemia Hemolitik**
        - **Anemia Aplastik**
        - **Kehilangan Darah Akut**

        #### 4. Anemia Makrositik (MCV > 96 fL)
        - **Defisiensi Vitamin B12**
        - **Defisiensi Folat**
        - **Penyakit Hati**
        - **Hipotiroidisme**
        - **Penggunaan Obat-obatan tertentu**
        """)

    with tab3:
        st.markdown("""
        ### ⚕️ Pendekatan Diagnosis Anemia

        #### 🩸 Pemeriksaan Awal
        - Hitung darah lengkap (HDL)
        - Indeks eritrosit (MCV, MCH, MCHC)
        - Apusan darah tepi

        #### 🔍 Pemeriksaan Penunjang Berdasarkan Jenis Anemia
        | Jenis Anemia | Pemeriksaan Penunjang |
        |--------------|----------------------|
        | **Mikrositik Hipokromik** | Feritin, TIBC, saturasi transferin, elektroforesis hemoglobin |
        | **Mikrositik Normokromik** | Feritin, protein C-reaktif, laju endap darah |
        | **Normositik Normokromik** | Retikulosit, LDH, bilirubin, tes fungsi ginjal, tes Coombs |
        | **Makrositik** | Vitamin B12, folat, TSH, tes fungsi hati, homosistein |

        #### 📋 Algoritma Diagnosis
        1. Tentukan ada/tidak anemia (berdasarkan Hb dan jenis kelamin)
        2. Klasifikasi berdasarkan MCV dan MCHC
        3. Evaluasi apusan darah tepi
        4. Pemeriksaan penunjang sesuai kecurigaan
        5. Diagnosis definitif dan penatalaksanaan
        """)

    with tab4:
        st.markdown("""
        ### 📋 Tentang Sistem Ini

        #### 🎯 Tujuan
        Sistem ini dikembangkan untuk tujuan edukasi dan simulasi klasifikasi anemia menggunakan logika fuzzy Mamdani berdasarkan pedoman WHO.

        #### ⚙️ Metodologi
        - **Sistem Fuzzy**: Mamdani fuzzy inference system
        - **Input**: Hemoglobin, MCV, MCHC, Jenis Kelamin
        - **Output**: Jenis anemia dan tingkat keparahan
        - **Aturan**: 8 rules fuzzy yang mengikuti pedoman klinis WHO

        #### 📊 Basis Pengetahuan
        Sistem menggunakan kriteria dari:
        - World Health Organization (WHO) guidelines on anemia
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
