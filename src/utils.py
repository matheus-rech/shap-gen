import pandas as pd
import numpy as np
import shap
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVR, SVC
import xgboost as xgb
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import io
from typing import Tuple, Union, Dict, Any, Optional, List
import streamlit as st
import pickle
import joblib
from joblib import Parallel, delayed
import gc
import pkg_resources

def handle_model_error(func):
    """Decorator for handling model errors."""
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            st.error(f"Model error: {str(e)}")
            st.stop()
    return wrapper

@st.cache_data(ttl=3600)
def load_and_preprocess_data(file):
    """Cache data loading and preprocessing."""
    return validate_file(file)

@st.cache_resource
def get_explainer(_model, X):
    """
    Cache SHAP explainer creation.
    The model argument is renamed to _model to avoid hashing issues.
    """
    if hasattr(_model, 'estimators_'):
        return shap.TreeExplainer(_model)
    elif hasattr(_model, 'coef_'):
        return shap.LinearExplainer(_model, X)
    else:
        background = shap.kmeans(X, 10)
        return shap.KernelExplainer(_model.predict, background)

def cluster_features_fn(shap_values: np.ndarray, n_clusters: int = 3) -> np.ndarray:
    """Cluster features based on their SHAP value patterns."""
    feature_patterns = shap_values.T  # Transpose to get features as samples
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(feature_patterns)
    return cluster_labels

@st.cache_resource
def get_model(model_type: str, task_type: str):
    """Get the appropriate model based on model_type and task_type."""
    models = {
        'random_forest': {
            'regression': RandomForestRegressor(n_estimators=100, random_state=42),
            'classification': RandomForestClassifier(n_estimators=100, random_state=42)
        },
        'linear': {
            'regression': LinearRegression(),
            'classification': LogisticRegression(random_state=42)
        },
        'svm': {
            'regression': SVR(kernel='rbf'),
            'classification': SVC(kernel='rbf', probability=True)
        },
        'xgboost': {
            'regression': xgb.XGBRegressor(random_state=42),
            'classification': xgb.XGBClassifier(random_state=42)
        }
    }
    return models[model_type][task_type]

def handle_memory_error(func):
    """Decorator for handling memory errors."""
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except MemoryError:
            st.error("Out of memory. Try reducing the number of samples or using Fast Mode.")
            st.stop()
        except Exception as e:
            st.error(f"Error: {str(e)}")
            st.stop()
    return wrapper

@handle_memory_error
@st.cache_data(ttl=3600)
def calculate_shap_values(
    X: pd.DataFrame,
    y: pd.Series,
    n_samples: int,
    model_type: str = 'random_forest',
    task_type: str = 'regression',
    approximate: bool = False,
    use_parallel: bool = True,
    chunk_size: int = 500
) -> Tuple[shap.Explanation, Optional[np.ndarray]]:
    """Calculate SHAP values using parallel processing."""
    # Label encoding for classification tasks
    if task_type == 'classification':
        le = LabelEncoder()
        y = le.fit_transform(y)
    
    # Get and train the model on the full dataset
    model = get_model(model_type, task_type)
    
    # Sample data for SHAP calculation if necessary
    if n_samples < len(X):
        X_sample = X.sample(n=n_samples, random_state=42)
    else:
        X_sample = X.copy()
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        progress_bar.progress(0.2)
        status_text.text("Training model...")
        model.fit(X, y)
        
        progress_bar.progress(0.5)
        status_text.text("Calculating SHAP values...")
        explainer = get_explainer(model, X)
        
        # Process data in chunks if necessary
        if len(X_sample) > chunk_size:
            chunks = np.array_split(X_sample, len(X_sample) // chunk_size + 1)
            if use_parallel:
                shap_values_list = Parallel(n_jobs=-1)(
                    delayed(process_data_chunk)(chunk, explainer) for chunk in chunks
                )
            else:
                shap_values_list = [process_data_chunk(chunk, explainer) for chunk in chunks]
            shap_values = np.concatenate(shap_values_list)
        else:
            shap_values = explainer(X_sample)
        
        progress_bar.progress(1.0)
        status_text.text("Done!")
        
        # Handle classification tasks
        if task_type == 'classification':
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # For binary classification
            elif shap_values.values.ndim > 2:
                class_idx = np.argmax(model.predict_proba(X_sample), axis=1)
                shap_values = shap.Explanation(
                    values=np.array([shap_values.values[i, :, class_idx[i]] for i in range(len(X_sample))]),
                    base_values=np.array([shap_values.base_values[i, class_idx[i]] for i in range(len(X_sample))]),
                    data=shap_values.data,
                    feature_names=shap_values.feature_names
                )
        std_vals = None
        return shap_values, std_vals
    finally:
        progress_bar.empty()
        status_text.empty()

@st.cache_data
def create_shap_plot(
    _shap_values: shap.Explanation,
    X_sample: pd.DataFrame,
    std_vals: Optional[np.ndarray] = None,
    title: str = "SHAP Values Distribution",
    height: int = 600,
    width: int = 800,
    marker_size: int = 8,
    marker_opacity: float = 0.6,
    colorscale: str = "RdBu",
    custom_colors: Optional[Dict[str, str]] = None,
    show_grid: bool = True,
    show_legend: bool = True,
    legend_position: str = "right",
    show_confidence: bool = False,
    cluster_features: bool = False,
    n_clusters: int = 3,
    layout: str = "vertical",
    axis_config: Optional[Dict[str, Any]] = None,
    background_color: str = "white",
    font_sizes: Optional[Dict[str, int]] = None,
    grid_style: Optional[Dict[str, Any]] = None,
    zoom_level: Optional[float] = None,
    hover_template: Optional[str] = None,
    feature_labels: Optional[Dict[str, str]] = None
) -> go.Figure:
    """Create an interactive SHAP plot using Plotly."""
    # Use a local variable for further processing
    shap_values = _shap_values

    # Validate inputs
    if height <= 0 or width <= 0:
        raise ValueError("Plot dimensions must be positive")
    if marker_size <= 0:
        raise ValueError("Marker size must be positive")
    
    # Determine feature names using custom labels if provided
    feature_names = [feature_labels.get(col, col) for col in X_sample.columns] if feature_labels else X_sample.columns.tolist()
    
    # Handle feature clustering or sort features by importance
    if cluster_features:
        cluster_labels = cluster_features_fn(shap_values.values, n_clusters)
        sorted_indices = np.argsort(cluster_labels)
    else:
        feature_importance = np.abs(shap_values.values).mean(0)
        sorted_indices = np.argsort(feature_importance)
    
    # Reorder shap_values and feature names based on sorted indices
    shap_values = shap.Explanation(
        values=shap_values.values[:, sorted_indices],
        base_values=shap_values.base_values,
        data=shap_values.data,
        feature_names=[feature_names[i] for i in sorted_indices]
    )
    feature_names = [feature_names[i] for i in sorted_indices]
    
    # Create the Plotly figure and add scatter traces for each feature
    fig = go.Figure()
    for idx, feature in enumerate(feature_names):
        shap_vals = shap_values.values[:, idx]
        
        # Configure error bars if confidence intervals are enabled
        error_x = None
        if show_confidence and std_vals is not None:
            error_x = {
                'type': 'data',
                'array': std_vals[:, idx],
                'visible': True,
                'color': 'rgba(0,0,0,0.3)'
            }
        
        # Set marker colors using custom colors if provided
        if custom_colors:
            marker_color = [custom_colors['positive'] if v > 0 else custom_colors['negative'] for v in shap_vals]
        else:
            marker_color = shap_vals
        
        fig.add_trace(go.Scatter(
            x=shap_vals,
            y=[feature] * len(shap_vals),
            mode='markers',
            name=feature,
            error_x=error_x,
            hovertemplate=hover_template or "%{y}: %{x:.4f}<extra></extra>",
            marker={
                'size': marker_size,
                'opacity': marker_opacity,
                'color': marker_color,
                'colorscale': colorscale if not custom_colors else None,
                'showscale': idx == len(feature_names) - 1
            },
            showlegend=False
        ))
    
    # Perform garbage collection once after processing all traces
    gc.collect()
    
    # Update layout settings for the figure
    layout_args = {
        'title': title,
        'height': height,
        'width': width,
        'plot_bgcolor': background_color,
        'paper_bgcolor': background_color,
        'showlegend': show_legend,
        'margin': dict(l=100, r=100, t=50, b=50)
    }
    if font_sizes:
        layout_args['font'] = font_sizes
    fig.update_layout(**layout_args)
    
    # Update x-axis settings with grid, zoom, and any additional configuration
    xaxis_args = {
        'showgrid': show_grid,
        'gridwidth': grid_style.get('width', 1) if grid_style else 1,
        'gridcolor': grid_style.get('color', 'lightgray') if grid_style else 'lightgray',
        'zeroline': True,
        'zerolinewidth': 1,
        'zerolinecolor': 'black'
    }
    if grid_style and 'style' in grid_style:
        xaxis_args['griddash'] = grid_style['style']
    if zoom_level:
        xaxis_args['range'] = [-zoom_level, zoom_level]
    if axis_config:
        xaxis_args.update(axis_config)
    fig.update_xaxes(**xaxis_args)
    fig.update_yaxes(showgrid=False)
    
    return fig


@st.cache_data(ttl=3600)
def validate_file(uploaded_file) -> pd.DataFrame:
    """Validate and load the uploaded file."""
    try:
        if not uploaded_file.name.lower().endswith(('.csv', '.xlsx')):
            raise ValueError("Unsupported file type. Please upload CSV or Excel files.")
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        if df.empty:
            raise ValueError("The uploaded file is empty")
        if df.columns.duplicated().any():
            raise ValueError("Duplicate column names found")
        if df.isnull().any().any():
            st.warning("Warning: Dataset contains missing values. They will be handled automatically.")
            df = df.fillna(df.mean(numeric_only=True))
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            raise ValueError("No numeric columns found in the dataset")
        return df
    except Exception as e:
        raise ValueError(f"Error reading file: {str(e)}")

def generate_synthetic_data(n_samples: int = 1000, n_features: int = 4) -> pd.DataFrame:
    """Generate synthetic data with different distributions and relationships."""
    np.random.seed(42)
    # Create a dictionary with fixed distributions
    features = {
        'normal': np.random.normal(0, 1, n_samples),
        'uniform': np.random.uniform(-2, 2, n_samples),
        'exponential': np.random.exponential(1, n_samples),
        'lognormal': np.random.lognormal(0, 0.5, n_samples)
    }
    # Select only the requested number of features (if n_features is less than available)
    selected_keys = list(features.keys())[:min(n_features, len(features))]
    df = pd.DataFrame({key: features[key] for key in selected_keys})
    # Generate target with a mix of linear and non-linear relationships
    target = (
        2.0 * df[selected_keys[0]] -
        1.5 * (df[selected_keys[1]] if len(selected_keys) > 1 else 1) +
        0.5 * (np.square(df[selected_keys[2]]) if len(selected_keys) > 2 else 1) +
        np.sin(df[selected_keys[0]]) +
        np.random.normal(0, 0.1, n_samples)
    )
    df['target'] = target
    # Rename only the feature columns; leave target as "target"
    rename_dict = {col: f'feature{i+1}' for i, col in enumerate(df.columns) if col != 'target'}
    df.rename(columns=rename_dict, inplace=True)
    return df

def create_native_shap_plot(
    shap_values: Union[np.ndarray, shap.Explanation],
    X: pd.DataFrame,
    title: str = "SHAP Values Distribution",
    figsize: Tuple[int, int] = (10, 8),
    max_display: int = None,
    plot_size: Tuple[float, float] = (8, 12),
    feature_labels: Dict[str, str] = None,
    plot_type: str = "beeswarm"
) -> bytes:
    """Create a native SHAP plot and return it as bytes."""
    plt.figure(figsize=figsize)
    if feature_labels:
        X = X.copy()
        X.columns = [feature_labels.get(col, col) for col in X.columns]
        if isinstance(shap_values, shap.Explanation):
            shap_values.feature_names = [feature_labels.get(name, name) for name in shap_values.feature_names]
    try:
        if plot_type == "beeswarm":
            shap.plots.beeswarm(
                shap_values,
                show=False,
                max_display=max_display or len(X.columns),
                plot_size=plot_size
            )
        elif plot_type == "bar":
            shap.plots.bar(
                shap_values,
                show=False,
                max_display=max_display or len(X.columns)
            )
        elif plot_type == "violin":
            shap.plots.violin(
                shap_values,
                show=False,
                max_display=max_display or len(X.columns)
            )
        else:
            shap.summary_plot(
                shap_values.values if isinstance(shap_values, shap.Explanation) else shap_values,
                X,
                show=False,
                max_display=max_display or len(X.columns),
                plot_size=plot_size
            )
    except Exception as e:
        st.error(f"Error creating SHAP plot: {str(e)}")
        shap.summary_plot(
            shap_values.values if isinstance(shap_values, shap.Explanation) else shap_values,
            X,
            show=False,
            max_display=max_display or len(X.columns),
            plot_size=plot_size
        )
    plt.title(title)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=300)
    plt.close()
    return buf.getvalue()

@st.cache_data
def calculate_feature_importance(
    shap_values: Union[np.ndarray, shap.Explanation],
    feature_names: List[str]
) -> pd.DataFrame:
    """Calculate feature importance from SHAP values."""
    if isinstance(shap_values, shap.Explanation):
        values = shap_values.values
    else:
        values = shap_values
    importances = np.abs(values).mean(axis=0)
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    })
    importance_df = importance_df.sort_values('Importance', ascending=False)
    importance_df['Relative Importance (%)'] = (
        importance_df['Importance'] / importance_df['Importance'].sum() * 100
    )
    importance_df['Importance'] = importance_df['Importance'].round(4)
    importance_df['Relative Importance (%)'] = importance_df['Relative Importance (%)'].round(2)
    return importance_df

def process_batch_files(
    files: List[Any],
    settings: Dict[str, Any],
    progress_callback: Optional[callable] = None
) -> List[Dict[str, Any]]:
    """Process multiple files with shared settings."""
    results = []
    n_files = len(files)
    for idx, file in enumerate(files):
        try:
            if progress_callback:
                progress_callback(idx / n_files, f"Processing {file.name}")
            df = validate_file(file)
            X = df.drop(columns=[settings['target_column']])
            y = df[settings['target_column']]
            shap_values, _ = calculate_shap_values(
                X=X,
                y=y,
                n_samples=settings['n_samples'],
                model_type=settings['model_type'],
                task_type=settings['task_type']
            )
            fig = create_shap_plot(
                shap_values=shap_values,
                X_sample=X,
                title=f"{settings['title']} - {file.name}",
                height=settings.get('height', 600),
                width=settings.get('width', 800),
                marker_size=settings.get('marker_size', 8),
                marker_opacity=settings.get('marker_opacity', 0.6),
                colorscale=settings.get('colorscale', "RdBu"),
                custom_colors=settings.get('custom_colors', None),
                show_grid=settings.get('show_grid', True),
                show_legend=settings.get('show_legend', True),
                legend_position=settings.get('legend_position', "right"),
                show_confidence=settings.get('show_confidence', False),
                cluster_features=settings.get('cluster_features', False),
                n_clusters=settings.get('n_clusters', 3),
                layout=settings.get('layout', "vertical"),
                axis_config=settings.get('axis_config', None),
                background_color=settings.get('background_color', "white"),
                font_sizes=settings.get('font_sizes', None),
                grid_style=settings.get('grid_style', None),
                zoom_level=settings.get('zoom_level', None),
                hover_template=settings.get('hover_template', None),
                feature_labels=settings.get('feature_labels', None),
                simplified=settings.get('simplified', False)
            )
            results.append({
                'filename': file.name,
                'figure': fig,
                'success': True,
                'error': None
            })
        except Exception as e:
            results.append({
                'filename': file.name,
                'figure': None,
                'success': False,
                'error': str(e)
            })
        if progress_callback and idx == n_files - 1:
            progress_callback(1.0, "Processing complete")
    return results

def validate_custom_model(model: Any) -> bool:
    """Validate that the custom model has required methods."""
    required_methods = ['predict']
    for method in required_methods:
        if not hasattr(model, method):
            raise ValueError(f"Custom model must have '{method}' method")
    return True

def load_model(model_file) -> Any:
    """Load and validate a model from a pickle or joblib file."""
    try:
        file_extension = model_file.name.lower().split('.')[-1]
        file_content = model_file.read()
        if file_extension in ['pkl', 'pickle']:
            model = pickle.loads(file_content)
        elif file_extension in ['joblib']:
            model = joblib.load(io.BytesIO(file_content))
        else:
            raise ValueError("Unsupported file format. Please use .pkl, .pickle, or .joblib files.")
        validate_custom_model(model)
        return model
    except Exception as e:
        raise ValueError(f"Error loading model: {str(e)}")

def calculate_shap_values_custom_model(
    model: Any,
    X: pd.DataFrame,
    n_samples: int,
    task_type: str = 'regression'
) -> Tuple[shap.Explanation, Optional[np.ndarray]]:
    """Calculate SHAP values using a custom pre-trained model."""
    if n_samples < len(X):
        X_sample = X.sample(n=n_samples, random_state=42)
    else:
        X_sample = X.copy()
    try:
        is_tree_model = hasattr(model, 'estimators_') or hasattr(model, 'trees_') or (type(model).__name__.lower().find('tree') != -1)
        if is_tree_model:
            explainer = shap.TreeExplainer(model)
        else:
            background = shap.kmeans(X, 10)
            predict_fn = model.predict_proba if task_type == 'classification' and hasattr(model, 'predict_proba') else model.predict
            explainer = shap.KernelExplainer(predict_fn, background)
        shap_values = explainer(X_sample)
        if task_type == 'classification':
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            elif hasattr(shap_values, 'values') and shap_values.values.ndim > 2:
                if hasattr(model, 'predict_proba'):
                    class_idx = np.argmax(model.predict_proba(X_sample), axis=1)
                else:
                    class_idx = np.argmax(shap_values.values, axis=2)
                shap_values = shap.Explanation(
                    values=np.array([shap_values.values[i, :, class_idx[i]] for i in range(len(X_sample))]),
                    base_values=np.array([shap_values.base_values[i, class_idx[i]] for i in range(len(X_sample))]),
                    data=shap_values.data,
                    feature_names=shap_values.feature_names
                )
        std_vals = None
        return shap_values, std_vals
    except Exception as e:
        raise ValueError(f"Error calculating SHAP values: {str(e)}")

@st.cache_data
def process_data_chunk(chunk: pd.DataFrame, explainer: Any) -> np.ndarray:
    """Process a chunk of data with caching."""
    return explainer(chunk)

def cleanup_memory():
    """Clean up memory after heavy computations."""
    gc.collect()
    if 'shap_values' in st.session_state:
        del st.session_state['shap_values']
    if 'model' in st.session_state:
        del st.session_state['model']

def check_dependencies():
    """Check if all required dependencies are installed with correct versions."""
    try:
        required = {
            'streamlit': '1.24.0',
            'shap': '0.41.0',
            'plotly': '5.13.0'
        }
        for package, min_version in required.items():
            installed = pkg_resources.get_distribution(package).version
            if pkg_resources.parse_version(installed) < pkg_resources.parse_version(min_version):
                st.warning(f"{package} version {min_version} or higher required. Found version {installed}")
    except Exception as e:
        st.warning(f"Could not verify package versions: {str(e)}")

