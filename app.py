import streamlit as st
import pandas as pd
import numpy as np
import shap
import plotly.graph_objects as go
from src.utils import (
    calculate_shap_values,
    validate_file,
    generate_synthetic_data,
    process_batch_files,
    load_model,
    check_dependencies,
    cleanup_memory
)
from src.plotting import (
    create_shap_plot,
    create_native_shap_plot,
    calculate_feature_importance
)
import io
import base64
import kaleido

# Initialize session state for data and filename
if 'data' not in st.session_state:
    st.session_state['data'] = None
if 'filename' not in st.session_state:
    st.session_state['filename'] = None

# Page configuration
st.set_page_config(
    page_title="SHAP Plot Generator",
    page_icon="📊",
    layout="wide"
)

# Add custom CSS for styling
st.markdown("""
    <style>
    .stAlert {border-radius: 10px;}
    .stButton>button {border-radius: 5px;}
    .uploaded-file {margin-bottom: 2rem;}
    .tooltip {position: relative; display: inline-block;}
    </style>
""", unsafe_allow_html=True)

# Sidebar with instructions and data options
with st.sidebar:
    st.title("📊 SHAP Plot Generator")
    st.markdown("""
        This tool helps you generate SHAP (SHapley Additive exPlanations) plots 
        to understand your model's predictions.
        
        ### How to use:
        1. Upload your dataset or generate synthetic data
        2. Preview your data
        3. Configure plot settings
        4. Generate SHAP plots
        5. Download visualizations
    """)
    
# Data loading options

    
with st.sidebar:
    st.subheader("Data Options")

    # Button to load sample dataset
    if st.button("Load Sample Data"):
        try:
            df = pd.read_csv("sample_data.csv")
            st.session_state['data'] = df
            st.session_state['filename'] = "sample_data.csv"
            st.success("Sample data loaded successfully!")
        except FileNotFoundError:
            st.error("Sample data file not found. Please make sure 'sample_data.csv' exists in the project directory.")
        except pd.errors.EmptyDataError:
            st.error("The sample data file is empty.")
        except Exception as e:
            st.error(f"Error loading sample data: {str(e)}")
    
    # Synthetic data generation options
    st.markdown("### Generate Synthetic Data")
    st.markdown("""
        Create a synthetic dataset with:
        - Features from different distributions
        - A mix of linear and non-linear relationships
        - Realistic noise in the target variable
    """)
    
    synth_n_samples = st.slider(
        "Number of samples",
        min_value=100,
        max_value=5000,
        value=1000,
        step=100,
        help="Choose the number of data points to generate"
    )
    
    synth_n_features = st.slider(
        "Number of features",
        min_value=2,
        max_value=8,
        value=4,
        step=1,
        help="Choose the number of features to generate"
    )
    
    if st.button("Generate Synthetic Data"):
        try:
            df = generate_synthetic_data(n_samples=synth_n_samples, n_features=synth_n_features)
            st.session_state['data'] = df
            st.session_state['filename'] = "synthetic_data.csv"
            st.success("Synthetic data generated successfully!")
        except Exception as e:
            st.error(f"Error generating synthetic data: {str(e)}")

# Main content of the app
st.title("SHAP Plot Generator")

# File upload section for CSV or Excel files
uploaded_file = st.file_uploader(
    "Upload your dataset (CSV or Excel)", 
    type=['csv', 'xlsx'],
    help="Upload a CSV or Excel file containing your feature data"
)

MAX_FILE_SIZE = 200 * 1024 * 1024  # 200MB limit

def validate_file_size(file):
    """Validate that the uploaded file size does not exceed the limit."""
    if file.size > MAX_FILE_SIZE:
        raise ValueError(f"File size exceeds {MAX_FILE_SIZE/1024/1024}MB limit")

# Existing file uploader logic
uploaded_file = st.file_uploader(
    "Upload your dataset (CSV or Excel)", 
    type=['csv', 'xlsx'],
    help="Upload a CSV or Excel file containing your feature data"
)

if uploaded_file is not None:
    try:
        validate_file_size(uploaded_file)
        df = validate_file(uploaded_file)
        st.session_state['data'] = df
        st.session_state['filename'] = uploaded_file.name
        st.success(f"File '{uploaded_file.name}' loaded successfully!")
    except Exception as e:
        st.error(f"Error processing uploaded file: {str(e)}")

# **New** universal data preview logic:
if st.session_state.get('data') is not None:
    st.subheader("Data Preview")
    st.dataframe(st.session_state['data'].head(), use_container_width=True)
else:
    st.info("Please upload a file or generate synthetic data to begin.")

    
        
        # Display a preview of the data
if st.session_state.get('data') is not None:
    df = st.session_state['data']    
    st.subheader("Data Preview")
    st.dataframe(df.head(), use_container_width=True)
        
        # Create two tabs: one for SHAP Plot and one for Feature Importance
        viz_tabs = st.tabs(["SHAP Plot", "Feature Importance"])
        
        # ---------------------- SHAP Plot Tab ----------------------
        with viz_tabs[0]:
            # Plot Settings Section
            with st.expander("Plot Settings", expanded=True):
                st.subheader("Plot Type")
                plot_type = st.radio(
                    "Select plot type",
                    ["Interactive Plotly", "Native SHAP Beeswarm"],
                    help="Choose between interactive Plotly visualization or native SHAP beeswarm plot"
                )
            
            # Model Settings Section
            st.subheader("Model Settings")
            col1, col2 = st.columns(2)
            custom_model = None  # Initialize custom model variable
            with col1:
                use_custom_model = st.checkbox(
                    "Use Custom Model",
                    value=False,
                    help="Upload your own pre-trained model"
                )
                if use_custom_model:
                    model_file = st.file_uploader(
                        "Upload Model File",
                        type=['pkl', 'pickle', 'joblib'],
                        help="Upload your pre-trained model (pickle or joblib format)"
                    )
                    if model_file is not None:
                        try:
                            custom_model = load_model(model_file)
                            st.success("Model loaded successfully!")
                        except Exception as e:
                            st.error(f"Error loading model: {str(e)}")
                            custom_model = None
                    else:
                        custom_model = None
                    model_type = None  # When using a custom model, set model_type to None
                else:
                    model_type = st.selectbox(
                        "Select model type",
                        ['random_forest', 'linear', 'svm', 'xgboost'],
                        help="Choose the type of model to use for SHAP calculation"
                    )
                task_type = st.selectbox(
                    "Select task type",
                    ['regression', 'classification'],
                    help="Choose between regression or classification task"
                )
                target_column = st.selectbox(
                    "Select target column",
                    df.columns,
                    help="Choose the column you want to predict"
                )
            
            with col2:
                n_shap_samples = st.slider(
                    "Number of samples for SHAP calculation",
                    min_value=50,
                    max_value=1000,
                    value=50,
                    help="More samples = more accurate but slower. Use fewer samples for faster results."
                )
                if n_shap_samples > 100:
                    st.warning("Using more than 100 samples may slow down the calculation significantly.")
                title = st.text_input(
                    "Plot Title",
                    value="SHAP Values Distribution",
                    help="Enter a custom title for the plot",
                    key="plot_title"
                )
                show_confidence = st.checkbox(
                    "Show Confidence Intervals",
                    value=False,
                    help="Display uncertainty in SHAP values"
                )
            
            # Performance Options Section (consolidated settings)
            with st.expander("Performance Options", expanded=False):
                perf_col1, perf_col2 = st.columns(2)
                with perf_col1:
                    fast_mode = st.checkbox("Fast Mode", value=False, help="Enable fast mode for quicker but less detailed plots")
                    approximate_shap = st.checkbox("Use Approximate SHAP", value=False)
                    use_caching = st.checkbox("Use Caching", value=True, help="Cache calculations for faster reloads")
                with perf_col2:
                    simplified_plot = st.checkbox("Simplified Plot (Top 10 features)", value=False)
                    use_parallel = st.checkbox("Use Parallel Processing", value=True)
                    chunk_size = st.slider("Chunk Size", 100, 1000, 500, help="Size of data chunks for processing")
                if fast_mode or approximate_shap:
                    st.info("Using performance optimizations may slightly reduce accuracy but will be much faster.")
            
            # Plot-specific settings based on the selected plot type
            if plot_type == "Interactive Plotly":
                st.subheader("Basic Settings")
                basic_col1, basic_col2 = st.columns(2)
                with basic_col2:
                    plot_width = st.slider(
                        "Plot Width",
                        min_value=600,
                        max_value=1600,
                        value=800,
                        step=50,
                        help="Adjust the width of the plot"
                    )
                    plot_height = st.slider(
                        "Plot Height",
                        min_value=400,
                        max_value=1200,
                        value=600,
                        step=50,
                        help="Adjust the height of the plot"
                    )
                    plot_layout = st.selectbox(
                        "Plot Layout",
                        ["vertical", "horizontal"],
                        help="Choose the orientation of the plot"
                    )
                
                st.subheader("Visual Customization")
                vis_col1, vis_col2 = st.columns(2)
                with vis_col1:
                    color_scheme = st.selectbox(
                        "Color Scheme",
                        ["RdBu", "Viridis", "Plasma", "Blues", "Reds", "Custom"],
                        help="Choose the color scheme for the plot"
                    )
                    if color_scheme == "Custom":
                        positive_color = st.color_picker(
                            "Positive Values Color",
                            "#2E86C1",
                            help="Choose color for positive SHAP values"
                        )
                        negative_color = st.color_picker(
                            "Negative Values Color",
                            "#E74C3C",
                            help="Choose color for negative SHAP values"
                        )
                    background_color = st.color_picker(
                        "Background Color",
                        "#FFFFFF",
                        help="Choose plot background color"
                    )
                with vis_col2:
                    marker_size = st.slider(
                        "Marker Size",
                        min_value=4,
                        max_value=20,
                        value=8,
                        help="Adjust the size of data points"
                    )
                    marker_opacity = st.slider(
                        "Marker Opacity",
                        min_value=0.1,
                        max_value=1.0,
                        value=0.6,
                        step=0.1,
                        help="Adjust the transparency of data points"
                    )
                
                st.subheader("Grid Settings")
                grid_col1, grid_col2 = st.columns(2)
                with grid_col1:
                    show_grid = st.checkbox("Show Grid", value=True)
                    if show_grid:
                        grid_style = st.selectbox(
                            "Grid Line Style",
                            ["solid", "dashed", "dotted", "dashdot"],
                            help="Choose the style of grid lines"
                        )
                        grid_width = st.slider(
                            "Grid Line Width",
                            min_value=1,
                            max_value=5,
                            value=1,
                            help="Adjust the width of grid lines"
                        )
                        grid_color = st.color_picker(
                            "Grid Color",
                            "#D3D3D3",
                            help="Choose the color of grid lines"
                        )
                # Build plot parameters dictionary for the interactive plot
                plot_params = {
                    'height': plot_height,
                    'width': plot_width,
                    'marker_size': marker_size,
                    'marker_opacity': marker_opacity,
                    'colorscale': color_scheme,
                    'background_color': background_color,
                    'show_grid': show_grid,
                    'grid_style': grid_style if show_grid else None,
                    'grid_width': grid_width if show_grid else None,
                    'grid_color': grid_color if show_grid else None,
                    'custom_colors': {'positive': positive_color, 'negative': negative_color} if color_scheme == "Custom" else None
                }
            else:
                # Native SHAP Beeswarm Plot Settings
                st.subheader("Native SHAP Plot Settings")
                native_col1, native_col2 = st.columns(2)
                with native_col1:
                    figsize_width = st.slider(
                        "Figure Width",
                        min_value=6,
                        max_value=20,
                        value=10,
                        help="Width of the figure in inches"
                    )
                    figsize_height = st.slider(
                        "Figure Height",
                        min_value=4,
                        max_value=16,
                        value=8,
                        help="Height of the figure in inches"
                    )
                    shap_plot_type = st.selectbox(
                        "SHAP Plot Type",
                        ["beeswarm", "bar", "violin", "summary"],
                        help="Choose the type of SHAP plot to display"
                    )
                with native_col2:
                    max_display = st.number_input(
                        "Maximum Features to Display",
                        min_value=1,
                        max_value=len(df.columns)-1,
                        value=min(20, len(df.columns)-1),
                        help="Maximum number of features to show in the plot"
                    )
                    plot_size = st.slider(
                        "Plot Size",
                        min_value=0.1,
                        max_value=2.0,
                        value=0.5,
                        step=0.1,
                        help="Size multiplier for the plot"
                    )
            
            # Feature Label Settings section
            with st.expander("Feature Label Settings", expanded=False):
                st.info("Edit feature labels that will appear in the plot. Leave blank to keep original names.")
                feature_labels = {}
                label_cols = st.columns(2)
                feature_names = [col for col in df.columns if col != target_column]
                for i, feature in enumerate(feature_names):
                    col_idx = i % 2
                    with label_cols[col_idx]:
                        new_label = st.text_input(
                            f"Label for {feature}",
                            value="",
                            key=f"label_{feature}",
                            help=f"Enter new label for {feature}"
                        )
                        if new_label:
                            feature_labels[feature] = new_label
                        else:
                            feature_labels[feature] = feature
            
            # Adjust SHAP sample size and confidence display if fast mode is enabled
            if fast_mode:
                n_shap_samples = min(50, n_shap_samples)
                show_confidence = False
            
            # Button to generate the SHAP plot
            if st.button("Generate SHAP Plot", key="generate_plot"):
                try:
                    with st.spinner("Calculating SHAP values..."):
                        # Prepare the data for SHAP calculation
                        X = df.drop(columns=[target_column])
                        y = df[target_column]
                        
                        # Calculate SHAP values using the provided parameters
                        shap_values, std_vals = calculate_shap_values(
                            X=X,
                            y=y,
                            n_samples=n_shap_samples,
                            model_type=model_type,
                            task_type=task_type,
                            approximate=approximate_shap
                        )
                        
                        if plot_type == "Native SHAP Beeswarm":
                            # Create native SHAP plot
                            plot_bytes = create_native_shap_plot(
                                shap_values=shap_values,
                                X=X,
                                title=title,
                                figsize=(figsize_width, figsize_height),
                                max_display=max_display,
                                plot_size=(plot_size * 8, plot_size * 12),
                                feature_labels=feature_labels,
                                plot_type=shap_plot_type
                            )
                            # Display the native SHAP plot image
                            st.image(plot_bytes, use_container_width=True)
                            # Download button for the native plot as PNG
                            st.download_button(
                                label="Download Plot as PNG",
                                data=plot_bytes,
                                file_name="shap_plot.png",
                                mime="image/png"
                            )
                        else:
                            # Create interactive Plotly SHAP plot
                            fig = create_shap_plot(
                                shap_values=shap_values,
                                X_sample=X,
                                std_vals=std_vals if show_confidence else None,
                                title=title,
                                simplified=simplified_plot,
                                feature_labels=feature_labels,
                                **plot_params
                            )
                            # Display the interactive plot
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Download buttons for interactive plot as HTML and PNG
                            dl_col1, dl_col2 = st.columns(2)
                            with dl_col1:
                                buffer = io.StringIO()
                                fig.write_html(buffer)
                                html_bytes = buffer.getvalue().encode()
                                st.download_button(
                                    label="Download Plot as HTML",
                                    data=html_bytes,
                                    file_name="shap_plot.html",
                                    mime="text/html"
                                )
                            with dl_col2:
                                img_bytes = fig.to_image(format="png", scale=2)
                                st.download_button(
                                    label="Download Plot as PNG",
                                    data=img_bytes,
                                    file_name="shap_plot.png",
                                    mime="image/png"
                                )
                except Exception as e:
                    st.error(f"Error generating plot: {str(e)}")
        
        # ------------------ Feature Importance Tab ------------------
        with viz_tabs[1]:
            st.subheader("Feature Importance Settings")
            importance_display = st.radio(
                "Display Format",
                ["Table", "Bar Chart"],
                help="Choose how to display feature importance"
            )
            show_relative = st.checkbox(
                "Show Relative Importance (%)",
                value=True,
                help="Display importance values as percentages"
            )
            if importance_display == "Bar Chart":
                chart_orientation = st.radio(
                    "Chart Orientation",
                    ["Horizontal", "Vertical"],
                    help="Choose the orientation of the bar chart"
                )
                bar_color_scheme = st.selectbox(
                    "Color Scheme",
                    ["blues", "greens", "reds", "purples", "oranges"],
                    help="Choose the color scheme for the bar chart"
                )
            if st.button("Generate Feature Importance", key="generate_importance"):
                try:
                    with st.spinner("Calculating feature importance..."):
                        # Prepare the data for feature importance calculation
                        X = df.drop(columns=[target_column])
                        y = df[target_column]
                        
                        # Calculate feature importance
                        feature_importance = calculate_feature_importance(
                            X=X,
                            y=y,
                            model_type=model_type,
                            task_type=task_type,
                            use_custom_model=use_custom_model,
                            custom_model=custom_model
                        )
                        
                        if importance_display == "Table":
                            st.subheader("Feature Importance Table")
                            st.dataframe(feature_importance, use_container_width=True)
                        else:
                            st.subheader("Feature Importance Bar Chart")
                            fig = go.Figure()
                            if chart_orientation == "Horizontal":
                                fig.add_trace(go.Bar(
                                    x=feature_importance["importance"],
                                    y=feature_importance["feature"],
                                    orientation='h',
                                    marker=dict(color=feature_importance["importance"], colorscale=bar_color_scheme)
                                ))
                            else:
                                fig.add_trace(go.Bar(
                                    x=feature_importance["feature"],
                                    y=feature_importance["importance"],
                                    marker=dict(color=feature_importance["importance"], colorscale=bar_color_scheme)
                                ))
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Download buttons for the feature importance plot as HTML and PNG
                            dl_imp_col1, dl_imp_col2 = st.columns(2)
                            with dl_imp_col1:
                                buffer_imp = io.StringIO()
                                fig.write_html(buffer_imp)
                                html_imp_bytes = buffer_imp.getvalue().encode()
                                st.download_button(
                                    label="Download Plot as HTML",
                                    data=html_imp_bytes,
                                    file_name="feature_importance_plot.html",
                                    mime="text/html"
                                )
                            with dl_imp_col2:
                                img_imp_bytes = fig.to_image(format="png", scale=2)
                                st.download_button(
                                    label="Download Plot as PNG",
                                    data=img_imp_bytes,
                                    file_name="feature_importance_plot.png",
                                    mime="image/png"
                                )
                except Exception as e:
                    st.error(f"Error calculating feature importance: {str(e)}")
    
    except Exception as e:
        st.error(f"Error processing uploaded file: {str(e)}")

# Footer information
st.markdown("""
    ---
    Made with ❤️ using Streamlit | [Documentation](https://github.com/slundberg/shap)
""")

# Final dependency check and cleanup
check_dependencies()
cleanup_memory()
