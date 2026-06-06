import streamlit as st
import pandas as pd
import plotly.express as px

# Set page configuration
st.set_page_config(page_title="Model Performance Dashboard", layout="wide")

st.title("📊 Model Performance Evaluation Dashboard")
st.markdown("Upload your classification and regression results to filter and compare models side-by-side.")

# -----------------------------------------------------------------------------
# 1. File Uploads
# -----------------------------------------------------------------------------
st.sidebar.header("📂 Upload Metrics Files")
class_file = st.sidebar.file_uploader("Upload Classification CSV", type=["csv"])
reg_file = st.sidebar.file_uploader("Upload Regression CSV", type=["csv"])

# -----------------------------------------------------------------------------
# 2. Main Logic
# -----------------------------------------------------------------------------
if class_file is not None or reg_file is not None:
    
    # Create tabs dynamically based on uploaded files
    tabs_to_create = []
    if class_file is not None: tabs_to_create.append("🎯 Classification Results")
    if reg_file is not None: tabs_to_create.append("📈 Regression Results")
    
    tabs = st.tabs(tabs_to_create)
    current_tab_idx = 0
    
    # --- CLASSIFICATION TAB ---
    if class_file is not None:
        with tabs[current_tab_idx]:
            df_class = pd.read_csv(class_file)
            
            st.header("Classification Model Comparison")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                class_datasets = df_class["Dataset"].unique()
                selected_class_ds = st.selectbox("Select Dataset", class_datasets, key="class_ds")
                
            with col2:
                class_targets = df_class[df_class["Dataset"] == selected_class_ds]["Target"].unique()
                selected_class_target = st.selectbox("Select Target", class_targets, key="class_target")
                
            df_class_filtered = df_class[
                (df_class["Dataset"] == selected_class_ds) & 
                (df_class["Target"] == selected_class_target)
            ]
            
            if not df_class_filtered.empty:
                with col3:
                    class_metrics = ["Accuracy", "Precision", "Recall", "F1"]
                    selected_class_metric = st.selectbox("Select Metric to Compare", class_metrics, key="class_metric_choice")
                
                train_col = f"Train {selected_class_metric}"
                test_col = f"Test {selected_class_metric}"
                
                # --- SORTING LOGIC ---
                # Sort descending by Test Metric so best models appear first
                df_class_filtered = df_class_filtered.sort_values(by=test_col, ascending=False)
                
                df_melted_class = df_class_filtered.melt(
                    id_vars=["Model"], 
                    value_vars=[train_col, test_col],
                    var_name="Split", 
                    value_name="Score"
                )
                df_melted_class["Split"] = df_melted_class["Split"].str.replace(f" {selected_class_metric}", "")
                
                fig_class = px.bar(
                    df_melted_class,
                    x="Model",
                    y="Score",
                    color="Split",
                    barmode="group",
                    title=f"{selected_class_metric} Comparison (Sorted by {test_col})",
                    labels={"Score": selected_class_metric},
                    color_discrete_sequence=["#1f77b4", "#ff7f0e"]
                )
                fig_class.update_layout(yaxis_range=[0, 1.05])
                
                # Dynamic Baseline using ValidP
                if "ValidP" in df_class_filtered.columns:
                    valid_p_baseline = df_class_filtered["ValidP"].values[0]
                    
                    if selected_class_metric == "Accuracy":
                        fig_class.add_hline(y=valid_p_baseline, line_dash="dash", line_color="red",
                                             annotation_text=f"Always '1' Baseline ({valid_p_baseline:.2f})", annotation_position="top right")
                    elif selected_class_metric == "Precision":
                        fig_class.add_hline(y=valid_p_baseline, line_dash="dash", line_color="red",
                                             annotation_text=f"Always '1' Precision ({valid_p_baseline:.2f})", annotation_position="top right")
                
                st.plotly_chart(fig_class, use_container_width=True)
                st.subheader("Filtered Data Table")
                st.dataframe(df_class_filtered)
            else:
                st.warning("No classification data found matching the selected filters.")
        
        current_tab_idx += 1

    # --- REGRESSION TAB ---
    if reg_file is not None:
        with tabs[current_tab_idx]:
            df_reg = pd.read_csv(reg_file)
            
            st.header("Regression Model Comparison")
            
            r_col1, r_col2, r_col3 = st.columns(3)
            
            with r_col1:
                reg_datasets = df_reg["Dataset"].unique()
                selected_reg_ds = st.selectbox("Select Dataset", reg_datasets, key="reg_ds")
                
            with r_col2:
                reg_targets = df_reg[df_reg["Dataset"] == selected_reg_ds]["Target"].unique()
                selected_reg_target = st.selectbox("Select Target", reg_targets, key="reg_target")
                
            df_reg_filtered = df_reg[
                (df_reg["Dataset"] == selected_reg_ds) & 
                (df_reg["Target"] == selected_reg_target)
            ]
            
            if not df_reg_filtered.empty:
                with r_col3:
                    reg_metrics = ["RMSE", "R2"]
                    selected_reg_metric = st.selectbox("Select Metric to Compare", reg_metrics, key="reg_metric_choice")
                
                train_col = f"Train {selected_reg_metric}"
                test_col = f"Test {selected_reg_metric}"
                
                # --- SORTING LOGIC ---
                # For R2: higher is better (ascending=False)
                # For RMSE: lower is better (ascending=True)
                should_ascend = True if selected_reg_metric == "RMSE" else False
                df_reg_filtered = df_reg_filtered.sort_values(by=test_col, ascending=should_ascend)
                
                df_melted_reg = df_reg_filtered.melt(
                    id_vars=["Model"], 
                    value_vars=[train_col, test_col],
                    var_name="Split", 
                    value_name="Value"
                )
                df_melted_reg["Split"] = df_melted_reg["Split"].str.replace(f" {selected_reg_metric}", "")
                
                fig_reg = px.bar(
                    df_melted_reg,
                    x="Model",
                    y="Value",
                    color="Split",
                    barmode="group",
                    title=f"{selected_reg_metric} Comparison (Sorted by {test_col})",
                    labels={"Value": selected_reg_metric},
                    color_discrete_sequence=["#2ca02c", "#d62728"]
                )
                
                if selected_reg_metric == "RMSE" and "Test Target Std" in df_reg_filtered.columns:
                    target_std = df_reg_filtered["Test Target Std"].values[0]
                    fig_reg.add_hline(y=target_std, line_dash="dash", line_color="darkred",
                                       annotation_text=f"Target Std ({target_std:.2f})", annotation_position="top right")
                
                st.plotly_chart(fig_reg, use_container_width=True)
                st.subheader("Filtered Data Table")
                st.dataframe(df_reg_filtered)
            else:
                st.warning("No regression data found matching the selected filters.")

else:
    st.info("💡 Please upload at least one CSV file in the sidebar to begin visualizing your model performances.")