#!/usr/bin/env python3
"""
Streamlit Interactive Dashboard for Comprehensive Immune Analysis
Industrial-grade data visualization and exploration interface
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import os
import glob
import json
from pathlib import Path
from PIL import Image
import requests

# Page configuration
st.set_page_config(
    page_title="Immune Analysis Dashboard", 
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    font-weight: bold;
    color: #1f77b4;
    text-align: center;
    margin-bottom: 2rem;
}
.metric-card {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    padding: 1rem;
    border-radius: 10px;
    color: white;
    text-align: center;
    margin-bottom: 1rem;
}
.success-box {
    background-color: #d4edda;
    border: 1px solid #c3e6cb;
    border-radius: 5px;
    padding: 1rem;
    margin: 1rem 0;
}
.info-box {
    background-color: #d1ecf1;
    border: 1px solid #bee5eb;
    border-radius: 5px;
    padding: 1rem;
    margin: 1rem 0;
}
</style>
""", unsafe_allow_html=True)

# Title and header
st.markdown('<h1 class="main-header">🧬 Comprehensive Immune Analysis Dashboard</h1>', unsafe_allow_html=True)
st.markdown("### Exercise-Induced Immune Response Analysis Platform")

# Sidebar for configuration
st.sidebar.header("⚙️ Configuration")

# API Configuration
with st.sidebar.expander("🔌 API Configuration", expanded=False):
    api_url = st.text_input("API URL", value="http://localhost:8000", help="FastAPI server URL")
    
    if st.button("🔍 Test API Connection"):
        try:
            response = requests.get(f"{api_url}/health", timeout=5)
            if response.status_code == 200:
                st.success("✅ API connection successful!")
                api_info = requests.get(f"{api_url}/info").json()
                st.json(api_info)
            else:
                st.error(f"❌ API connection failed: {response.status_code}")
        except Exception as e:
            st.error(f"❌ Could not connect to API: {e}")

# Results directory configuration
results_dir = st.sidebar.text_input(
    "📁 Results Directory", 
    value="./results", 
    help="Path to analysis results directory"
)

# Analysis parameters
with st.sidebar.expander("🧪 Analysis Parameters", expanded=False):
    base_path = st.text_input(
        "Data Path", 
        value="/Users/haley/code/bioinfo/mini_result/4_model_revised",
        help="Path to input data"
    )
    samples = st.multiselect(
        "Samples to Analyze",
        options=["a1", "b1", "c1", "d1"],
        default=["a1", "b1", "c1", "d1"],
        help="Select samples for analysis"
    )
    gene_sets = st.multiselect(
        "Gene Sets",
        options=["immune", "all"],
        default=["immune", "all"],
        help="Gene sets to analyze"
    )
    batch_method = st.selectbox(
        "Batch Correction",
        options=["sample_wise"],
        index=0,
        help="Individual-wise batch correction (Z-score per mouse)"
    )

# Main content area
tab1, tab2, tab3, tab4 = st.tabs(["📊 Dashboard", "🤖 Run Analysis", "📈 Results Explorer", "📋 Feature Rankings"])

with tab1:
    st.header("📊 Analysis Dashboard")
    
    # Check if results directory exists
    if os.path.exists(results_dir):
        # Load and display key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        # Get CSV files for metrics
        csv_files = glob.glob(os.path.join(results_dir, "feature_importance_*.csv"))
        
        if csv_files:
            # Extract performance metrics
            metrics_data = []
            for csv_file in csv_files:
                try:
                    df = pd.read_csv(csv_file)
                    if not df.empty and 'cv_auc' in df.columns:
                        metrics_data.append({
                            'gene_set': df.iloc[0].get('gene_set', 'unknown'),
                            'batch_method': df.iloc[0].get('batch_method', 'unknown'), 
                            'cv_auc': df.iloc[0].get('cv_auc', 0),
                            'n_genes': len(df)
                        })
                except Exception:
                    continue
            
            if metrics_data:
                metrics_df = pd.DataFrame(metrics_data)
                
                # Display key metrics
                with col1:
                    best_auc = metrics_df['cv_auc'].max()
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>🎯 Best AUC</h3>
                        <h2>{best_auc:.3f}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    gene_sets_count = metrics_df['gene_set'].nunique()
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>🧬 Gene Sets</h3>
                        <h2>{gene_sets_count}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    batch_methods_count = metrics_df['batch_method'].nunique()
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>⚙️ Methods</h3>
                        <h2>{batch_methods_count}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col4:
                    total_files = len(glob.glob(os.path.join(results_dir, "*")))
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>📁 Files</h3>
                        <h2>{total_files}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Performance comparison heatmap
                st.subheader("🔥 Performance Comparison")
                
                if len(metrics_df) > 1:
                    pivot_df = metrics_df.pivot(
                        index='gene_set', 
                        columns='batch_method', 
                        values='cv_auc'
                    ).fillna(0)
                    
                    fig_heatmap = px.imshow(
                        pivot_df,
                        text_auto='.3f',
                        aspect="auto",
                        color_continuous_scale='RdYlBu_r',
                        title="Cross-Validation AUC by Gene Set and Batch Method"
                    )
                    fig_heatmap.update_layout(height=400)
                    st.plotly_chart(fig_heatmap, use_container_width=True)
                    
                    # Summary table
                    st.dataframe(
                        metrics_df.sort_values('cv_auc', ascending=False),
                        use_container_width=True
                    )
                else:
                    st.info("Run analysis with multiple methods to see performance comparison.")
        else:
            st.info("📁 No analysis results found. Run an analysis to see dashboard metrics.")
    else:
        st.warning(f"📁 Results directory '{results_dir}' not found.")
    
    # Display result images if available
    st.subheader("📊 Visualization Gallery")
    
    image_files = [
        "comprehensive_ml_comparison.png",
        "feature_importance_immune.png", 
        "feature_importance_all.png",
        "batch_correction_comparison.png"
    ]
    
    cols = st.columns(2)
    
    for i, img_file in enumerate(image_files):
        img_path = os.path.join(results_dir, img_file)
        if os.path.exists(img_path):
            with cols[i % 2]:
                st.image(
                    Image.open(img_path),
                    caption=img_file.replace('_', ' ').replace('.png', '').title(),
                    use_column_width=True
                )

with tab2:
    st.header("🤖 Run Analysis")
    
    st.markdown("""
    <div class="info-box">
    <strong>ℹ️ Analysis Pipeline</strong><br>
    This will run the complete immune analysis including:
    • Sample loading and validation<br>
    • ML classification (immune vs all genes)<br>  
    • Batch correction comparison<br>
    • Feature importance ranking<br>
    • Publication-quality visualizations<br>
    </div>
    """, unsafe_allow_html=True)
    
    # Analysis configuration form
    with st.form("analysis_form"):
        st.subheader("⚙️ Analysis Configuration")
        
        form_base_path = st.text_input("Data Path", value=base_path)
        form_samples = st.multiselect("Samples", ["a1", "b1", "c1", "d1"], default=samples)
        form_output_dir = st.text_input("Output Directory", value=results_dir)
        
        col1, col2 = st.columns(2)
        with col1:
            enable_mlflow = st.checkbox("Enable MLflow Tracking", value=True)
            mlflow_experiment = st.text_input("MLflow Experiment", value="ImmuneAnalysis")
        
        with col2:
            analysis_seed = st.number_input("Random Seed", value=42, min_value=1)
            mlflow_uri = st.text_input("MLflow Tracking URI (optional)", value="")
        
        submitted = st.form_submit_button("🚀 Run Analysis", type="primary")
        
        if submitted:
            if not form_samples:
                st.error("❌ Please select at least one sample.")
            elif not os.path.exists(form_base_path):
                st.error(f"❌ Data path does not exist: {form_base_path}")
            else:
                # Prepare API request
                request_data = {
                    "base_path": form_base_path,
                    "samples": form_samples,
                    "output_dir": form_output_dir,
                    "seed": analysis_seed,
                    "mlflow_enable": enable_mlflow,
                    "mlflow_experiment": mlflow_experiment,
                    "mlflow_tracking_uri": mlflow_uri if mlflow_uri else None,
                    "gene_sets": gene_sets,
                    "batch_methods": ["sample_wise"]
                }
                
                # Show request data
                with st.expander("📋 Request Details"):
                    st.json(request_data)
                
                # Progress tracking
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    status_text.text("🔄 Sending request to API...")
                    progress_bar.progress(20)
                    
                    # Send API request
                    response = requests.post(
                        f"{api_url}/run",
                        json=request_data,
                        timeout=600  # 10 minutes timeout
                    )
                    
                    progress_bar.progress(100)
                    
                    if response.status_code == 200:
                        result = response.json()
                        status_text.empty()
                        
                        st.markdown("""
                        <div class="success-box">
                        <strong>✅ Analysis Completed Successfully!</strong>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Show results summary
                        st.subheader("📈 Analysis Results")
                        
                        if 'best_results' in result:
                            results_df = pd.DataFrame.from_dict(result['best_results'], orient='index')
                            st.dataframe(results_df, use_container_width=True)
                        
                        if 'summary' in result:
                            st.subheader("📋 Summary")
                            st.json(result['summary'])
                        
                        # Auto-refresh results
                        st.success("🔄 Results updated! Check the Dashboard tab.")
                        
                    else:
                        st.error(f"❌ API Error: {response.status_code}")
                        st.text(response.text)
                        
                except requests.exceptions.Timeout:
                    st.error("⏰ Analysis timed out. Please check the API logs.")
                except Exception as e:
                    st.error(f"❌ Request failed: {e}")
                finally:
                    progress_bar.empty()
                    status_text.empty()

with tab3:
    st.header("📈 Results Explorer")
    
    # File browser
    if os.path.exists(results_dir):
        all_files = list(Path(results_dir).glob("*"))
        
        # Filter by file type
        file_type = st.selectbox(
            "Filter by file type",
            options=["All", "Images (.png)", "Data (.csv)", "Other"],
            index=0
        )
        
        filtered_files = []
        if file_type == "All":
            filtered_files = all_files
        elif file_type == "Images (.png)":
            filtered_files = [f for f in all_files if f.suffix == '.png']
        elif file_type == "Data (.csv)":
            filtered_files = [f for f in all_files if f.suffix == '.csv']
        else:
            filtered_files = [f for f in all_files if f.suffix not in ['.png', '.csv']]
        
        # Display files
        if filtered_files:
            st.subheader(f"📁 Files ({len(filtered_files)} items)")
            
            for file_path in sorted(filtered_files):
                with st.expander(f"📄 {file_path.name}"):
                    col1, col2, col3 = st.columns([2, 1, 1])
                    
                    with col1:
                        st.text(f"Path: {file_path}")
                        st.text(f"Size: {file_path.stat().st_size} bytes")
                    
                    with col2:
                        if st.button(f"Download", key=f"download_{file_path.name}"):
                            # Note: In a real deployment, you'd implement proper file serving
                            st.info("Download functionality would be implemented in production")
                    
                    with col3:
                        if file_path.suffix == '.png':
                            if st.button(f"Preview", key=f"preview_{file_path.name}"):
                                st.image(Image.open(file_path))
                        elif file_path.suffix == '.csv':
                            if st.button(f"Preview", key=f"preview_{file_path.name}"):
                                df = pd.read_csv(file_path)
                                st.dataframe(df.head(10))
        else:
            st.info("No files found matching the selected filter.")
    else:
        st.warning(f"Results directory '{results_dir}' not found.")

with tab4:
    st.header("📋 Feature Rankings")
    
    # Load feature importance data
    csv_files = glob.glob(os.path.join(results_dir, "feature_importance_*.csv"))
    
    if csv_files:
        # File selector
        selected_file = st.selectbox(
            "Select Feature Importance File",
            options=csv_files,
            format_func=lambda x: os.path.basename(x)
        )
        
        if selected_file:
            try:
                df = pd.read_csv(selected_file)
                
                # Display metadata
                if not df.empty:
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Gene Set", df.iloc[0].get('gene_set', 'Unknown'))
                    with col2:
                        st.metric("Batch Method", df.iloc[0].get('batch_method', 'Unknown'))
                    with col3:
                        st.metric("CV AUC", f"{df.iloc[0].get('cv_auc', 0):.3f}")
                    with col4:
                        st.metric("Total Genes", len(df))
                    
                    # Top features visualization
                    st.subheader("🏆 Top Features")
                    
                    n_features = st.slider("Number of features to display", 5, min(50, len(df)), 15)
                    top_features = df.nlargest(n_features, 'importance')
                    
                    # Interactive bar chart
                    fig = px.bar(
                        top_features.sort_values('importance'),
                        x='importance',
                        y='gene',
                        orientation='h',
                        title=f"Top {n_features} Most Important Genes",
                        labels={'importance': 'Feature Importance', 'gene': 'Gene'},
                        color='importance',
                        color_continuous_scale='viridis'
                    )
                    fig.update_layout(height=max(400, n_features * 25))
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Detailed table
                    st.subheader("📊 Detailed Rankings")
                    
                    # Add search functionality
                    search_term = st.text_input("🔍 Search genes", placeholder="Enter gene name...")
                    
                    if search_term:
                        filtered_df = df[df['gene'].str.contains(search_term, case=False, na=False)]
                    else:
                        filtered_df = df
                    
                    # Display columns selection
                    available_columns = df.columns.tolist()
                    selected_columns = st.multiselect(
                        "Select columns to display",
                        options=available_columns,
                        default=['gene', 'importance', 'rank', 'immune_categories'] if 'immune_categories' in available_columns else available_columns[:4]
                    )
                    
                    if selected_columns:
                        st.dataframe(
                            filtered_df[selected_columns].head(100), 
                            use_container_width=True
                        )
                    
                    # Download button for filtered data
                    if st.button("💾 Download Filtered Data"):
                        csv = filtered_df.to_csv(index=False)
                        st.download_button(
                            label="Download CSV",
                            data=csv,
                            file_name=f"filtered_features_{search_term or 'all'}.csv",
                            mime="text/csv"
                        )
                        
            except Exception as e:
                st.error(f"Error loading file: {e}")
    else:
        st.info("No feature importance files found. Run an analysis to generate feature rankings.")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666;'>"
    "🧬 Comprehensive Immune Analysis Dashboard | "
    "Powered by Streamlit & FastAPI | "
    "Industrial-Grade Spatial Transcriptomics"
    "</div>", 
    unsafe_allow_html=True
)

# Auto-refresh option
with st.sidebar:
    st.markdown("---")
    if st.checkbox("🔄 Auto-refresh (30s)", value=False):
        st.rerun()