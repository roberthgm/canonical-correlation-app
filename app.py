from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
from flask_cors import CORS
import pandas as pd
import numpy as np
import json
import io
import base64
from werkzeug.utils import secure_filename
import os

# Importar módulos personalizados
from utils.data_generator import generate_synthetic_data, get_example_datasets
from utils.canonical_analysis import perform_canonical_analysis, calculate_significance_tests, calculate_redundancy_analysis, interpret_canonical_analysis
from utils.visualizations import plot_canonical_correlations, plot_canonical_loadings, plot_canonical_variates, plot_loadings_heatmap, plot_variance_explained, plot_biplot
from utils.educational_content import get_educational_content

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'dev-solo-local')
CORS(app)

# Configuración de carga de archivos
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'csv'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Crear directorio de uploads si no existe
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def plot_to_html(fig):
    """Convierte un gráfico de Plotly a HTML"""
    return fig.to_html(include_plotlyjs='cdn', div_id=None, config={'displayModeBar': False})

@app.route('/')
def index():
    """Página principal"""
    return render_template('index.html')

@app.route('/teoria')
def teoria():
    """Página de teoría"""
    return render_template('teoria.html')

@app.route('/datos')
def datos():
    """Página de gestión de datos"""
    return render_template('datos.html')

@app.route('/analisis')
def analisis():
    """Página de análisis"""
    if 'data_loaded' not in session or not session['data_loaded']:
        flash('Por favor, carga o genera datos primero.', 'warning')
        return redirect(url_for('datos'))
    return render_template('analisis.html')

@app.route('/resultados')
def resultados():
    """Página de resultados"""
    if 'analysis_complete' not in session or not session['analysis_complete']:
        flash('Por favor, ejecuta el análisis primero.', 'warning')
        return redirect(url_for('analisis'))
    return render_template('resultados.html')

@app.route('/interpretacion')
def interpretacion():
    """Página de interpretación"""
    if 'analysis_complete' not in session or not session['analysis_complete']:
        flash('Por favor, ejecuta el análisis primero.', 'warning')
        return redirect(url_for('analisis'))
    return render_template('interpretacion.html')

@app.route('/api/educational_content/<topic>')
def get_educational_content_api(topic):
    """API para obtener contenido educativo"""
    try:
        content = get_educational_content(topic)
        return jsonify({'content': content})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/upload_data', methods=['POST'])
def upload_data():
    """API para cargar datos desde CSV"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No se encontró archivo'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No se seleccionó archivo'}), 400
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Leer el archivo CSV
            df = pd.read_csv(filepath)
            
            # Obtener información del dataset
            info = {
                'columns': df.columns.tolist(),
                'shape': df.shape,
                'head': df.head().to_dict('records'),
                'describe': df.describe().to_dict(),
                'missing_values': df.isnull().sum().to_dict()
            }
            
            # Guardar DataFrame en session
            session['uploaded_data'] = df.to_json()
            
            return jsonify({
                'success': True,
                'message': 'Archivo cargado exitosamente',
                'info': info
            })
        else:
            return jsonify({'error': 'Tipo de archivo no permitido'}), 400
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/select_variables', methods=['POST'])
def select_variables():
    """API para seleccionar variables X e Y"""
    try:
        data = request.json
        x_vars = data.get('x_vars', [])
        y_vars = data.get('y_vars', [])
        
        if not x_vars or not y_vars:
            return jsonify({'error': 'Debe seleccionar al menos una variable X e Y'}), 400
        
        # Obtener datos cargados
        df = pd.read_json(session.get('uploaded_data', '{}'))
        
        # Extraer variables seleccionadas
        X = df[x_vars]
        Y = df[y_vars]
        
        # Guardar en session
        session['X_data'] = X.to_json()
        session['Y_data'] = Y.to_json()
        session['data_loaded'] = True
        session['x_columns'] = x_vars
        session['y_columns'] = y_vars
        
        return jsonify({
            'success': True,
            'message': 'Variables seleccionadas correctamente',
            'x_shape': X.shape,
            'y_shape': Y.shape
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/generate_data', methods=['POST'])
def generate_data():
    """API para generar datos sintéticos"""
    try:
        data = request.json
        
        # Parámetros de generación
        n_samples = data.get('n_samples', 200)
        n_features_x = data.get('n_features_x', 4)
        n_features_y = data.get('n_features_y', 3)
        correlation_strength = data.get('correlation_strength', 0.6)
        noise_level = data.get('noise_level', 0.1)
        dataset_type = data.get('dataset_type', 'Correlación lineal')
        
        # Generar datos
        X, Y = generate_synthetic_data(
            n_samples=n_samples,
            n_features_x=n_features_x,
            n_features_y=n_features_y,
            correlation_strength=correlation_strength,
            noise_level=noise_level,
            dataset_type=dataset_type
        )
        
        # Guardar en session
        session['X_data'] = X.to_json()
        session['Y_data'] = Y.to_json()
        session['data_loaded'] = True
        session['x_columns'] = X.columns.tolist()
        session['y_columns'] = Y.columns.tolist()
        
        return jsonify({
            'success': True,
            'message': 'Datos generados exitosamente',
            'x_shape': X.shape,
            'y_shape': Y.shape,
            'x_head': X.head().to_dict('records'),
            'y_head': Y.head().to_dict('records')
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/load_example_dataset', methods=['POST'])
def load_example_dataset():
    """API para cargar dataset de ejemplo"""
    try:
        data = request.json
        dataset_name = data.get('dataset_name')
        
        if not dataset_name:
            return jsonify({'error': 'Debe especificar el nombre del dataset'}), 400
        
        # Obtener datasets de ejemplo
        example_datasets = get_example_datasets()
        
        if dataset_name not in example_datasets:
            return jsonify({'error': 'Dataset no encontrado'}), 404
        
        # Cargar dataset
        X, Y = example_datasets[dataset_name]()
        
        # Guardar en session
        session['X_data'] = X.to_json()
        session['Y_data'] = Y.to_json()
        session['data_loaded'] = True
        session['x_columns'] = X.columns.tolist()
        session['y_columns'] = Y.columns.tolist()
        
        return jsonify({
            'success': True,
            'message': f'Dataset "{dataset_name}" cargado exitosamente',
            'x_shape': X.shape,
            'y_shape': Y.shape,
            'x_head': X.head().to_dict('records'),
            'y_head': Y.head().to_dict('records')
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/get_data_info')
def get_data_info():
    """API para obtener información de los datos cargados"""
    try:
        if not session.get('data_loaded', False):
            return jsonify({'error': 'No hay datos cargados'}), 400
        
        X = pd.read_json(session['X_data'])
        Y = pd.read_json(session['Y_data'])
        
        return jsonify({
            'success': True,
            'x_info': {
                'columns': X.columns.tolist(),
                'shape': X.shape,
                'describe': X.describe().to_dict(),
                'head': X.head().to_dict('records')
            },
            'y_info': {
                'columns': Y.columns.tolist(),
                'shape': Y.shape,
                'describe': Y.describe().to_dict(),
                'head': Y.head().to_dict('records')
            }
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/run_analysis', methods=['POST'])
def run_analysis():
    """API para ejecutar análisis canónico"""
    try:
        if not session.get('data_loaded', False):
            return jsonify({'error': 'No hay datos cargados'}), 400
        
        data = request.json
        n_components = data.get('n_components', 3)
        standardize = data.get('standardize', True)
        significance_level = data.get('significance_level', 0.05)
        
        # Obtener datos
        X = pd.read_json(session['X_data'])
        Y = pd.read_json(session['Y_data'])
        
        # Realizar análisis
        results = perform_canonical_analysis(
            X, Y, 
            n_components=n_components, 
            standardize=standardize
        )
        
        # Pruebas de significancia
        significance_results = calculate_significance_tests(
            X, Y, results, alpha=significance_level
        )
        
        # Análisis de redundancia
        redundancy_results = calculate_redundancy_analysis(X, Y, results)
        
        # Interpretación
        interpretation = interpret_canonical_analysis(
            results, significance_results, 
            X.columns.tolist(), Y.columns.tolist()
        )
        
        # Guardar resultados en session
        session['analysis_results'] = {
            'canonical_correlations': results['canonical_correlations'].tolist(),
            'X_loadings': results['X_loadings'].tolist(),
            'Y_loadings': results['Y_loadings'].tolist(),
            'X_canonical': results['X_canonical'].tolist(),
            'Y_canonical': results['Y_canonical'].tolist(),
            'n_components': results['n_components']
        }
        
        session['significance_results'] = {
            'wilks_lambda': significance_results['wilks_lambda'],
            'chi2_stats': significance_results['chi2_stats'].tolist(),
            'p_values': significance_results['p_values'].tolist(),
            'f_statistic': significance_results['f_statistic'],
            'f_p_value': significance_results['f_p_value']
        }
        
        session['redundancy_results'] = {
            'var_explained_x': redundancy_results['var_explained_x'].tolist(),
            'var_explained_y': redundancy_results['var_explained_y'].tolist(),
            'redundancy_x_to_y': redundancy_results['redundancy_x_to_y'].tolist(),
            'redundancy_y_to_x': redundancy_results['redundancy_y_to_x'].tolist(),
            'total_redundancy_x_to_y': redundancy_results['total_redundancy_x_to_y'],
            'total_redundancy_y_to_x': redundancy_results['total_redundancy_y_to_x']
        }
        
        session['interpretation'] = interpretation
        session['analysis_complete'] = True
        
        return jsonify({
            'success': True,
            'message': 'Análisis completado exitosamente',
            'results': {
                'canonical_correlations': results['canonical_correlations'].tolist(),
                'significant_pairs': sum(significance_results['p_values'] < significance_level)
            }
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/get_visualizations')
def get_visualizations():
    """API para obtener visualizaciones"""
    try:
        if not session.get('analysis_complete', False):
            return jsonify({'error': 'Análisis no completado'}), 400
        
        # Reconstruir objetos de resultados
        X = pd.read_json(session['X_data'])
        Y = pd.read_json(session['Y_data'])
        
        results = {
            'canonical_correlations': np.array(session['analysis_results']['canonical_correlations']),
            'X_loadings': np.array(session['analysis_results']['X_loadings']),
            'Y_loadings': np.array(session['analysis_results']['Y_loadings']),
            'X_canonical': np.array(session['analysis_results']['X_canonical']),
            'Y_canonical': np.array(session['analysis_results']['Y_canonical']),
            'n_components': session['analysis_results']['n_components']
        }
        
        significance_results = {
            'p_values': np.array(session['significance_results']['p_values']),
            'wilks_lambda': session['significance_results']['wilks_lambda'],
            'chi2_stats': np.array(session['significance_results']['chi2_stats']),
            'f_statistic': session['significance_results']['f_statistic'],
            'f_p_value': session['significance_results']['f_p_value']
        }
        
        # Generar visualizaciones
        visualizations = {}
        
        # Correlaciones canónicas
        fig_correlations = plot_canonical_correlations(results, significance_results)
        visualizations['correlations'] = plot_to_html(fig_correlations)
        
        # Variables canónicas
        fig_variates = plot_canonical_variates(results)
        visualizations['variates'] = plot_to_html(fig_variates)
        
        # Cargas canónicas
        fig_loadings = plot_canonical_loadings(results)
        visualizations['loadings'] = plot_to_html(fig_loadings)
        
        # Mapa de calor de cargas
        fig_heatmap = plot_loadings_heatmap(results, X.columns.tolist(), Y.columns.tolist())
        visualizations['heatmap'] = plot_to_html(fig_heatmap)
        
        # Varianza explicada
        fig_variance = plot_variance_explained(results)
        visualizations['variance'] = plot_to_html(fig_variance)
        
        # Biplot
        fig_biplot = plot_biplot(results, X.columns.tolist(), Y.columns.tolist())
        visualizations['biplot'] = plot_to_html(fig_biplot)
        
        return jsonify({
            'success': True,
            'visualizations': visualizations
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/get_interpretation')
def get_interpretation():
    """API para obtener interpretación de resultados"""
    try:
        if not session.get('analysis_complete', False):
            return jsonify({'error': 'Análisis no completado'}), 400
        
        interpretation = session.get('interpretation', {})
        significance_results = session.get('significance_results', {})
        redundancy_results = session.get('redundancy_results', {})
        
        return jsonify({
            'success': True,
            'interpretation': interpretation,
            'significance_results': significance_results,
            'redundancy_results': redundancy_results
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/clear_session')
def clear_session():
    """API para limpiar la sesión"""
    try:
        session.clear()
        return jsonify({'success': True, 'message': 'Sesión limpiada'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/example_datasets')
def get_example_datasets_api():
    """API para obtener lista de datasets de ejemplo"""
    try:
        example_datasets = get_example_datasets()
        return jsonify({
            'success': True,
            'datasets': list(example_datasets.keys())
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)