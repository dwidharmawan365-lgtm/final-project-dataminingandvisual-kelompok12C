import os
import json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ==============================================================================
# WAJIB ADA DI TOP-LEVEL AGAR joblib.load() BISA MEMUAT FunctionTransformer PIPELINE
# ==============================================================================
SKEW_COLS = [
    "gross_spend", "avg_order_val", "total_qty_normal",
    "unique_products", "past_cancel_val", "normal_inv_cnt",
    "past_cancel_cnt", "spend_volatility",
    "avg_days_between_orders", "purchase_frequency_3m"
]

def log_transform_df(X_in):
    X_out = X_in.copy()
    for col in SKEW_COLS:
        if col in X_out.columns:
            X_out[col] = np.log1p(np.clip(X_out[col], 0, None))
    return X_out

# ==============================================================================
# KONFIGURASI HALAMAN & PALET STORYTELLING WITH DATA
# ==============================================================================
st.set_page_config(
    page_title="Order Cancellation Risk Dashboard — Kelompok 12C",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

RED = "#B8332A"
SLATE = "#3B4D61"
AMBER = "#D96B27"
GREY_LIGHT = "#CBD2D9"
GREY_DARK = "#4A4A4A"

st.markdown(f"""
<style>
    .block-container {{ padding-top: 1.5rem; padding-bottom: 2rem; }}
    div[data-testid="stMetric"] {{
        background-color: #FFFFFF;
        border: 1px solid #E4E7EB;
        border-radius: 10px;
        padding: 14px 18px;
    }}
    div[data-testid="stMetricValue"] {{ color: {GREY_DARK}; font-weight: 700; }}
</style>
""", unsafe_allow_html=True)

def fmt_id(val, decimals=1):
    s = f"{val:,.{decimals}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")

def get_sop(quadrant):
    sop_map = {
        "High Risk + High Value": ("Prioritas 1 — Verifikasi Manual PO", "Konfirmasi ulang PO & cek ketersediaan stok fisik oleh Account Manager sebelum packing."),
        "High Risk + Standard Value": ("Prioritas 2 — Konfirmasi Otomatis", "Kirim notifikasi konfirmasi otomatis (email/WA) berbiaya rendah sebelum pengiriman."),
        "Low Risk + High Value": ("Prioritas 3 — Program Retensi VIP", "Berikan jalur fast-track dan program loyalitas untuk menjaga retensi akun grosir."),
        "Low Risk + Standard Value": ("Prioritas 4 — Pemantauan Rutin", "Proses operasional standar secara otomatis tanpa intervensi khusus.")
    }
    return sop_map.get(quadrant, ("Pemantauan Rutin", "Proses standar."))

# ==============================================================================
# LOAD ARTEFAK DARI REPOSITORI GITHUB (CACHED)
# ==============================================================================
@st.cache_data
def load_data():
    # Deteksi path otomatis baik dijalankan dari root repo maupun dari folder app/
    base = "." if os.path.exists("data/clean") else ".."

    df_clean = pd.read_parquet(os.path.join(base, "data/clean/clean_online_retail.parquet"))
    col_map = {}
    for c in df_clean.columns:
        cl = c.lower().replace(" ", "").replace("_", "")
        if cl in ["invoice", "invoiceno", "invoicestr"]: col_map["invoice"] = c
        elif cl in ["stockcode", "stockcodestr"]: col_map["stock"] = c
        elif cl == "description": col_map["desc"] = c
        elif cl == "quantity": col_map["qty"] = c
        elif cl == "invoicedate": col_map["date"] = c
        elif cl in ["price", "unitprice"]: col_map["price"] = c
        elif cl == "customerid": col_map["cust"] = c
        elif cl == "country": col_map["country"] = c

    df_clean["Invoice_str"] = df_clean[col_map["invoice"]].astype(str).str.strip()
    df_clean["StockCode_str"] = df_clean[col_map["stock"]].astype(str).str.strip()
    df_clean["Description_clean"] = df_clean[col_map["desc"]].astype(str).str.strip()
    df_clean["InvoiceDate"] = pd.to_datetime(df_clean[col_map["date"]])
    df_clean["is_cancelled"] = df_clean["Invoice_str"].str.upper().str.startswith("C")
    df_clean["AbsLineTotal"] = (df_clean[col_map["qty"]] * df_clean[col_map["price"]]).abs()
    df_clean["CustomerID"] = df_clean[col_map["cust"]]
    df_clean["Country_clean"] = df_clean[col_map["country"]]

    risk_df = pd.read_csv(os.path.join(base, "data/clean/customer_risk_scores.csv"))
    test_feat_df = pd.read_csv(os.path.join(base, "data/clean/test_features.csv"))
    with open(os.path.join(base, "outputs/models/model_metadata.json"), "r", encoding="utf-8") as f:
        metadata = json.load(f)

    eval_excel = os.path.join(base, "data/clean/model_evaluation_summary.xlsx")
    comp_df = pd.read_excel(eval_excel, sheet_name=0)
    or_df = pd.read_excel(eval_excel, sheet_name=1)
    shap_df = pd.read_excel(eval_excel, sheet_name=2)
    lift_df = pd.read_excel(eval_excel, sheet_name=3)

    return df_clean, risk_df, test_feat_df, metadata, comp_df, or_df, shap_df, lift_df

@st.cache_resource
def load_model():
    base = "." if os.path.exists("outputs/models") else ".."
    return joblib.load(os.path.join(base, "outputs/models/best_model.joblib"))

df_clean, risk_df, test_feat_df, metadata, comp_df, or_df, shap_df, lift_df = load_data()
model = load_model()
FEATURE_COLS = metadata["features"]
DEFAULT_TH = float(metadata["classification"]["threshold"])
DEFAULT_Q3 = float(metadata["classification"].get("high_value_q3_gbp", risk_df["gross_spend"].quantile(0.75)))

# ==============================================================================
# SIDEBAR CONTROL PANEL
# ==============================================================================
st.sidebar.markdown(f"<h3 style='color:{RED}; margin-bottom:0;'>CONTROL PANEL</h3>", unsafe_allow_html=True)
st.sidebar.caption("Online Retail II — Cancellation Risk Suite (Kelompok 12C)")
st.sidebar.divider()

market_filter = st.sidebar.selectbox("Filter Pasar (EDA & Watchlist)", ["Semua Pasar", "Domestik (United Kingdom)", "Internasional (Non-UK)"])
sim_threshold = st.sidebar.slider("Simulasi Threshold Risiko", min_value=0.30, max_value=0.80, value=round(DEFAULT_TH, 2), step=0.01)
sim_q3 = st.sidebar.slider("Batas High Value (Gross Spend £)", min_value=500, max_value=5000, value=int(round(DEFAULT_Q3)), step=50)

st.sidebar.divider()
st.sidebar.info(
    f"**Model Aktif:** {metadata['model_name']}\n\n"
    f"• Fitur: {len(FEATURE_COLS)} (Skema 1 Anti-Leakage)\n"
    f"• Best ExpVal PR-AUC: {fmt_id(metadata.get('expanding_validation_metrics', {}).get('best_exp_val_pr_auc', 0), 4)}\n"
    f"• Test PR-AUC: {fmt_id(metadata['out_of_time_test_metrics']['pr_auc'], 4)}\n"
    f"• Test ROC-AUC: {fmt_id(metadata['out_of_time_test_metrics']['roc_auc'], 4)}"
)

# ==============================================================================
# HEADER UTAMA & 4 TAB NAVIGASI
# ==============================================================================
st.title("Order Cancellation Pattern & Customer Risk Scoring")
st.caption("Dashboard Analitik Diagnostik, Prediktif, & Preskriptif — Dataset Online Retail II (2009–2011) | Kelompok 12C DMV")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Executive & Pola Pembatalan",
    "2. Risk Watchlist & Matriks 2×2",
    "3. Simulator Risiko & Batch Scoring",
    "4. Performa Model & Validasi"
])

# ==============================================================================
# TAB 1: EXECUTIVE OVERVIEW & POLA PEMBATALAN (FOKUS 1 — DIAGNOSTIC)
# ==============================================================================
with tab1:
    df_eda = df_clean.copy()
    if market_filter == "Domestik (United Kingdom)":
        df_eda = df_eda[df_eda["Country_clean"] == "United Kingdom"]
    elif market_filter == "Internasional (Non-UK)":
        df_eda = df_eda[df_eda["Country_clean"] != "United Kingdom"]

    inv_eda = df_eda.groupby("Invoice_str", as_index=False).agg(
        CustomerID=("CustomerID", "first"),
        InvoiceDate=("InvoiceDate", "min"),
        is_cancelled=("is_cancelled", "max"),
        abs_val=("AbsLineTotal", "sum"),
        country=("Country_clean", "first")
    )

    total_loss_eda = df_eda.loc[df_eda["is_cancelled"], "AbsLineTotal"].sum()
    gross_sales_eda = df_eda.loc[~df_eda["is_cancelled"], "AbsLineTotal"].sum()
    cancel_inv_rate = inv_eda["is_cancelled"].mean() * 100
    canc_cust_eda = df_eda.loc[df_eda["is_cancelled"], "CustomerID"].nunique()
    tot_cust_eda = df_eda["CustomerID"].nunique()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Kerugian Produk Bersih", f"£{fmt_id(total_loss_eda, 0)}", f"{fmt_id(total_loss_eda / max(gross_sales_eda, 1) * 100, 2)}% dari Gross Sales")
    c2.metric("Rasio Invoice Batal ('C')", f"{fmt_id(cancel_inv_rate, 2)}%", f"{fmt_id(inv_eda['is_cancelled'].sum(), 0)} dari {fmt_id(len(inv_eda), 0)} invoice")
    c3.metric("Pelanggan Pernah Batal", f"{fmt_id(canc_cust_eda / max(tot_cust_eda, 1) * 100, 1)}%", f"{fmt_id(canc_cust_eda, 0)} dari {fmt_id(tot_cust_eda, 0)} akun")

    # Hitung Pareto Top 20% dinamis
    cc_pareto = df_eda[df_eda["is_cancelled"]].groupby("CustomerID", as_index=False)["AbsLineTotal"].sum().sort_values("AbsLineTotal", ascending=False).reset_index(drop=True)
    if len(cc_pareto) > 0:
        k20_p = max(1, int(np.ceil(0.20 * len(cc_pareto))))
        pareto_20 = cc_pareto.iloc[:k20_p]["AbsLineTotal"].sum() / cc_pareto["AbsLineTotal"].sum() * 100
    else:
        pareto_20 = 0.0
    c4.metric("Konsentrasi Pareto (Top 20%)", f"{fmt_id(pareto_20, 1)}%", "Kerugian dari 20% pelanggan batal")

    st.markdown("#### Tren Bulanan Pembatalan (Tanpa Sumbu Ganda — Sesuai *Storytelling with Data*)")
    inv_eda["YearMonth"] = inv_eda["InvoiceDate"].dt.to_period("M").astype(str)
    monthly = inv_eda.groupby("YearMonth", as_index=False).agg(
        cancel_rate=("is_cancelled", lambda s: s.mean() * 100),
        cancel_val=("abs_val", lambda s: s[inv_eda.loc[s.index, "is_cancelled"]].sum())
    )

    col_t1, col_t2 = st.columns(2)
    with col_t1:
        fig_val = px.bar(monthly, x="YearMonth", y="cancel_val", title="Total Nilai Pembatalan Bulanan (£)",
                         labels={"YearMonth": "Bulan", "cancel_val": "Nilai Batal (£)"})
        fig_val.update_traces(marker_color=RED)
        fig_val.update_layout(plot_bgcolor="white", yaxis_showgrid=False, xaxis_showgrid=False)
        st.plotly_chart(fig_val, use_container_width=True)
    with col_t2:
        fig_rate = px.line(monthly, x="YearMonth", y="cancel_rate", markers=True, title="Rasio Invoice Batal Bulanan (%)",
                           labels={"YearMonth": "Bulan", "cancel_rate": "Rasio Batal (%)"})
        fig_rate.update_traces(line_color=SLATE, marker_color=RED)
        fig_rate.update_layout(plot_bgcolor="white", yaxis_showgrid=False, xaxis_showgrid=False)
        st.plotly_chart(fig_rate, use_container_width=True)

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        top_prod = df_eda[df_eda["is_cancelled"]].groupby("Description_clean", as_index=False).agg(
            Nilai_Batal=("AbsLineTotal", "sum"),
            Frekuensi=("Invoice_str", "nunique")
        ).sort_values("Nilai_Batal", ascending=False).head(8)
        fig_prod = px.bar(top_prod.iloc[::-1], x="Nilai_Batal", y="Description_clean", orientation="h",
                          title="Top 8 Produk Penyumbang Kerugian Pembatalan (£)",
                          labels={"Nilai_Batal": "Nilai Batal (£)", "Description_clean": "Produk"})
        fig_prod.update_traces(marker_color=RED)
        fig_prod.update_layout(plot_bgcolor="white", xaxis_showgrid=False, yaxis_showgrid=False)
        st.plotly_chart(fig_prod, use_container_width=True)
    with col_g2:
        geo_top = inv_eda.groupby("country", as_index=False).agg(
            Total_Inv=("Invoice_str", "count"),
            Rasio_Batal=("is_cancelled", lambda s: s.mean() * 100)
        ).sort_values("Total_Inv", ascending=False).head(10).sort_values("Rasio_Batal", ascending=True)
        fig_geo = px.bar(geo_top, x="Rasio_Batal", y="country", orientation="h",
                         title="Rasio Pembatalan Top 10 Negara Bervolume Tertinggi (%)",
                         labels={"Rasio_Batal": "Rasio Batal (%)", "country": "Negara"})
        fig_geo.update_traces(marker_color=SLATE)
        fig_geo.update_layout(plot_bgcolor="white", xaxis_showgrid=False, yaxis_showgrid=False)
        st.plotly_chart(fig_geo, use_container_width=True)

# ==============================================================================
# TAB 2: CUSTOMER RISK WATCHLIST & MATRIKS INTERVENSI 2x2 (PRESCRIPTIVE)
# ==============================================================================
with tab2:
    df_watch = risk_df.copy()
    if market_filter == "Domestik (United Kingdom)" and "is_uk" in df_watch.columns:
        df_watch = df_watch[df_watch["is_uk"] == 1]
    elif market_filter == "Internasional (Non-UK)" and "is_uk" in df_watch.columns:
        df_watch = df_watch[df_watch["is_uk"] == 0]

    # Hitung ulang kuadran secara DINAMIS mengikuti slider sidebar!
    df_watch["risk_tier_dyn"] = np.where(df_watch["risk_probability"] >= sim_threshold, "High Risk", "Low Risk")
    df_watch["value_tier_dyn"] = np.where(df_watch["gross_spend"] >= sim_q3, "High Value", "Standard Value")
    df_watch["kuadran_dyn"] = df_watch["risk_tier_dyn"] + " + " + df_watch["value_tier_dyn"]
    df_watch["SOP"] = df_watch["kuadran_dyn"].apply(lambda q: get_sop(q)[0])

    n_p1 = int((df_watch["kuadran_dyn"] == "High Risk + High Value").sum())
    n_p2 = int((df_watch["kuadran_dyn"] == "High Risk + Standard Value").sum())
    n_p3 = int((df_watch["kuadran_dyn"] == "Low Risk + High Value").sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Pelanggan Uji", fmt_id(len(df_watch), 0), f"Threshold aktif: {fmt_id(sim_threshold, 2)}")
    k2.metric("Prioritas 1 (High × High)", f"{fmt_id(n_p1, 0)} akun", f"{fmt_id(n_p1 / max(len(df_watch), 1) * 100, 1)}% populasi")
    k3.metric("Prioritas 2 (High × Std)", f"{fmt_id(n_p2, 0)} akun", f"{fmt_id(n_p2 / max(len(df_watch), 1) * 100, 1)}% populasi")
    k4.metric("Prioritas 3 (Low × High)", f"{fmt_id(n_p3, 0)} akun", "Fokus program retensi VIP")

    col_m1, col_m2 = st.columns([1.45, 1])
    with col_m1:
        color_map = {
            "High Risk + High Value": RED,
            "High Risk + Standard Value": AMBER,
            "Low Risk + High Value": SLATE,
            "Low Risk + Standard Value": GREY_LIGHT
        }
        plot_sample = df_watch[df_watch["gross_spend"] > 0].copy()
        fig_mat = px.scatter(
            plot_sample, x="risk_probability", y="gross_spend", color="kuadran_dyn",
            color_discrete_map=color_map, log_y=True,
            hover_data=["CustomerID", "past_cancel_cnt", "SOP"],
            title="Matriks Intervensi 2×2: Skor Risiko vs Total Belanja 12 Bulan (Skala Log £)",
            labels={"risk_probability": "Probabilitas Risiko Pembatalan", "gross_spend": "Gross Spend 12 Bln (£)", "kuadran_dyn": "Kuadran"}
        )
        fig_mat.add_vline(x=sim_threshold, line_dash="dash", line_color=RED)
        fig_mat.add_hline(y=sim_q3, line_dash="dash", line_color=SLATE)
        fig_mat.update_layout(plot_bgcolor="white", legend_title_text="")
        st.plotly_chart(fig_mat, use_container_width=True)

    with col_m2:
        st.markdown("#### Distribusi Kuadran & Panduan SOP")
        q_cnt = df_watch["kuadran_dyn"].value_counts().rename_axis("Kuadran").reset_index(name="Jumlah Akun")
        q_cnt["Proporsi (%)"] = (q_cnt["Jumlah Akun"] / max(len(df_watch), 1) * 100).round(2)
        st.dataframe(q_cnt, use_container_width=True, hide_index=True)

        st.markdown(
            f"**Aturan Aksi Cepat:**\n"
            f"- 🔴 **High Risk + High Value:** Verifikasi manual PO & stok fisik sebelum *packing*.\n"
            f"- 🟠 **High Risk + Standard Value:** Konfirmasi otomatis via email/WA.\n"
            f"- 🔵 **Low Risk + High Value:** Jalur prioritas *VIP Fast-Track*.\n"
            f"- ⚪ **Low Risk + Standard Value:** Proses standar otomatis."
        )

    st.markdown("#### Antrean Prioritas Pelanggan (*Customer Risk Watchlist*)")
    selected_quads = st.multiselect(
        "Filter Kuadran Intervensi:",
        options=["High Risk + High Value", "High Risk + Standard Value", "Low Risk + High Value", "Low Risk + Standard Value"],
        default=["High Risk + High Value", "High Risk + Standard Value"]
    )
    filtered_tbl = df_watch[df_watch["kuadran_dyn"].isin(selected_quads)].sort_values("risk_probability", ascending=False)
    st.dataframe(
        filtered_tbl[["CustomerID", "risk_probability", "gross_spend", "past_cancel_cnt", "kuadran_dyn", "SOP"]].head(100),
        use_container_width=True, hide_index=True
    )
    st.download_button(
        label="Unduh Daftar Watchlist Terfilter (.CSV)",
        data=filtered_tbl.to_csv(index=False).encode("utf-8-sig"),
        file_name="customer_risk_watchlist_filtered.csv",
        mime="text/csv"
    )

# ==============================================================================
# TAB 3: SIMULATOR RISIKO INDIVIDU & BATCH SCORING (LIVE MODEL INFERENCE)
# ==============================================================================
with tab3:
    mode = st.radio("Pilih Mode Penilaian Risiko:", ["Lookup Customer ID (Data Uji)", "Simulasi What-If (Pelanggan Baru)", "Batch Scoring (Upload CSV)"], horizontal=True)

    if mode == "Lookup Customer ID (Data Uji)":
        cust_list = risk_df.sort_values("risk_probability", ascending=False)["CustomerID"].astype(int).tolist()
        chosen_id = st.selectbox("Pilih atau ketik Customer ID (diurutkan dari risiko tertinggi):", cust_list)
        row_c = risk_df[risk_df["CustomerID"].astype(int) == chosen_id].iloc[0]

        prob_c = float(row_c["risk_probability"])
        spend_c = float(row_c["gross_spend"])
        quad_c = ("High Risk" if prob_c >= sim_threshold else "Low Risk") + " + " + ("High Value" if spend_c >= sim_q3 else "Standard Value")
        sop_title, sop_desc = get_sop(quad_c)

        col_l1, col_l2, col_l3 = st.columns(3)
        col_l1.metric("Skor Risiko Pembatalan", f"{fmt_id(prob_c * 100, 1)}%", "Berisiko Tinggi" if prob_c >= sim_threshold else "Risiko Terkendali")
        col_l2.metric("Total Belanja 12 Bulan", f"£{fmt_id(spend_c, 2)}", f"Batal Historis: {int(row_c['past_cancel_cnt'])}x")
        col_l3.metric("Kuadran Intervensi", quad_c, sop_title)
        st.warning(f"**Rekomendasi Operasional ({sop_title}):** {sop_desc}")

    elif mode == "Simulasi What-If (Pelanggan Baru)":
        st.caption("Ubah profil perilaku 12 bulan terakhir di bawah ini untuk menguji prediksi model secara *real-time*.")
        c_in1, c_in2, c_in3 = st.columns(3)
        gross_spend_in = c_in1.number_input("Total Belanja Kotor 12 Bln (£)", min_value=0.0, value=2500.0, step=100.0)
        normal_inv_in = c_in1.number_input("Jumlah Invoice Normal 12 Bln", min_value=1, value=10, step=1)
        past_cancel_in = c_in2.number_input("Jumlah Invoice Batal 12 Bln", min_value=0, value=3, step=1)
        past_cancel_val_in = c_in2.number_input("Total Nilai Batal Historis (£)", min_value=0.0, value=250.0, step=25.0)
        recency_in = c_in3.slider("Jarak Hari dari Transaksi Terakhir (Recency)", 0, 365, 15)
        freq_3m_in = c_in3.number_input("Frekuensi Beli 3 Bln Terakhir", min_value=0, value=4, step=1)

        if st.button("Hitung Skor Risiko (Live Inference)", type="primary"):
            # Gunakan median fitur non-utama dari test_features agar input ringkas & tetap valid 19 fitur
            base_vec = test_feat_df[FEATURE_COLS].median().to_dict()
            tot_inv = normal_inv_in + past_cancel_in
            base_vec.update({
                "gross_spend": gross_spend_in,
                "normal_inv_cnt": normal_inv_in,
                "avg_order_val": gross_spend_in / max(normal_inv_in, 1),
                "past_cancel_cnt": past_cancel_in,
                "past_cancel_val": past_cancel_val_in,
                "past_cancel_rate": past_cancel_in / max(tot_inv, 1),
                "has_past_cancel": int(past_cancel_in > 0),
                "cancel_value_ratio": past_cancel_val_in / max(past_cancel_val_in + gross_spend_in, 1e-6),
                "recency_days": recency_in,
                "purchase_frequency_3m": freq_3m_in,
            })
            X_sim = pd.DataFrame([base_vec])[FEATURE_COLS]
            prob_sim = float(model.predict_proba(X_sim)[:, 1][0])
            quad_sim = ("High Risk" if prob_sim >= sim_threshold else "Low Risk") + " + " + ("High Value" if gross_spend_in >= sim_q3 else "Standard Value")
            sop_t, sop_d = get_sop(quad_sim)
            st.success(f"**Hasil Prediksi Model:** Skor Risiko **{fmt_id(prob_sim * 100, 1)}%** → Kuadran **{quad_sim}** | **{sop_t}:** {sop_d}")

    else:
        st.caption("Unggah file CSV yang memuat kolom `CustomerID` dan 19 fitur observasi (unduh contoh template di bawah).")
        sample_csv = test_feat_df[["CustomerID"] + FEATURE_COLS].head(10).to_csv(index=False).encode("utf-8")
        st.download_button("Unduh Template CSV (10 Baris Contoh)", data=sample_csv, file_name="template_batch_scoring.csv", mime="text/csv")

        uploaded = st.file_uploader("Upload file CSV pelanggan", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            missing_cols = [c for c in FEATURE_COLS if c not in batch_df.columns]
            if missing_cols:
                st.error(f"Kolom fitur berikut belum tersedia di CSV: {missing_cols}")
            else:
                probs_b = model.predict_proba(batch_df[FEATURE_COLS])[:, 1]
                out_b = batch_df[["CustomerID", "gross_spend", "past_cancel_cnt"]].copy() if "CustomerID" in batch_df.columns else pd.DataFrame(index=batch_df.index)
                out_b["risk_probability"] = np.round(probs_b, 4)
                out_b["predicted_cancel"] = (probs_b >= sim_threshold).astype(int)
                out_b["intervention_quadrant"] = np.where(probs_b >= sim_threshold, "High Risk", "Low Risk") + " + " + np.where(batch_df["gross_spend"] >= sim_q3, "High Value", "Standard Value")
                st.dataframe(out_b, use_container_width=True)
                st.download_button("Unduh Hasil Batch Scoring (.CSV)", data=out_b.to_csv(index=False).encode("utf-8-sig"), file_name="hasil_batch_risk_scoring.csv", mime="text/csv")

# ==============================================================================
# TAB 4: PERFORMA MODEL, VALIDASI ANTI-LEAKAGE & TRANSPARANSI
# ==============================================================================
with tab4:
    st.markdown("#### 1. Perbandingan 3 Algoritma Pasca-Tuning (Out-of-Time Test: Jun–Nov 2011)")
    st.dataframe(comp_df.drop(columns=["Best_Parameters"], errors="ignore").round(4), use_container_width=True, hide_index=True)

    col_v1, col_v2 = st.columns(2)
    with col_v1:
        st.markdown("#### 2. Ringkasan Lift & Dampak Nilai Pembatalan")
        st.dataframe(lift_df, use_container_width=True, hide_index=True)
        st.caption("Catatan: *Cancellation value* merupakan nilai transaksi batal yang tercakup pada antrean prioritas, bukan pendapatan yang sudah pasti terselamatkan.")
    with col_v2:
        st.markdown("#### 3. Top 10 Faktor Pemicu Risiko (Mean |SHAP|)")
        st.dataframe(shap_df.head(10), use_container_width=True, hide_index=True)
        st.caption("Catatan: Nilai SHAP menunjukkan kontribusi fitur terhadap prediksi model, bukan hubungan sebab-akibat.")

    with st.expander("Lihat Detail Validasi Anti-Leakage & Metadata Model (JSON)"):
        st.json(metadata)
