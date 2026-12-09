import numpy as np
import pandas as pd
from sklearn.datasets import make_regression
from scipy.stats import multivariate_normal

def generate_synthetic_data(n_samples=200, n_features_x=4, n_features_y=3, 
                          correlation_strength=0.6, noise_level=0.1, 
                          dataset_type="Correlación lineal"):
    """
    Genera datos sintéticos para análisis de regresión canónica
    
    Parameters:
    -----------
    n_samples : int
        Número de muestras
    n_features_x : int
        Número de variables X
    n_features_y : int
        Número de variables Y
    correlation_strength : float
        Fuerza de correlación entre X e Y
    noise_level : float
        Nivel de ruido
    dataset_type : str
        Tipo de dataset a generar
    
    Returns:
    --------
    X : DataFrame
        Variables X
    Y : DataFrame
        Variables Y
    """
    
    np.random.seed(42)  # Para reproducibilidad
    
    if dataset_type == "Correlación lineal":
        # Generar datos con correlación lineal
        X = np.random.randn(n_samples, n_features_x)
        
        # Crear Y con correlación controlada
        Y = np.zeros((n_samples, n_features_y))
        
        for i in range(n_features_y):
            # Combinar variables X con pesos aleatorios
            weights = np.random.randn(n_features_x)
            Y[:, i] = correlation_strength * (X @ weights) + \
                     (1 - correlation_strength) * np.random.randn(n_samples)
        
        # Añadir ruido
        Y += noise_level * np.random.randn(n_samples, n_features_y)
        
    elif dataset_type == "Correlación no lineal":
        # Generar datos con correlación no lineal
        X = np.random.randn(n_samples, n_features_x)
        Y = np.zeros((n_samples, n_features_y))
        
        for i in range(n_features_y):
            # Relaciones no lineales
            Y[:, i] = correlation_strength * (X[:, i % n_features_x]**2 + 
                                            np.sin(X[:, (i+1) % n_features_x])) + \
                     (1 - correlation_strength) * np.random.randn(n_samples)
        
        Y += noise_level * np.random.randn(n_samples, n_features_y)
        
    elif dataset_type == "Múltiples factores":
        # Generar datos con múltiples factores latentes
        n_factors = min(3, min(n_features_x, n_features_y))
        
        # Factores latentes
        factors = np.random.randn(n_samples, n_factors)
        
        # Cargas para X
        loadings_x = np.random.randn(n_features_x, n_factors)
        X = factors @ loadings_x.T + noise_level * np.random.randn(n_samples, n_features_x)
        
        # Cargas para Y (correlacionadas con X)
        loadings_y = correlation_strength * loadings_x[:n_features_y, :] + \
                    (1 - correlation_strength) * np.random.randn(n_features_y, n_factors)
        Y = factors @ loadings_y.T + noise_level * np.random.randn(n_samples, n_features_y)
        
    else:  # Dataset ejemplo
        # Datos con estructura conocida
        X = np.random.randn(n_samples, n_features_x)
        
        # Y con relaciones específicas
        Y = np.zeros((n_samples, n_features_y))
        Y[:, 0] = 0.8 * X[:, 0] + 0.6 * X[:, 1] + 0.3 * np.random.randn(n_samples)
        
        if n_features_y > 1:
            Y[:, 1] = 0.7 * X[:, 1] + 0.5 * X[:, 2] + 0.3 * np.random.randn(n_samples)
        
        if n_features_y > 2:
            Y[:, 2] = 0.6 * X[:, 0] + 0.4 * X[:, 3] + 0.4 * np.random.randn(n_samples)
    
    # Convertir a DataFrames
    X_df = pd.DataFrame(X, columns=[f'X{i+1}' for i in range(n_features_x)])
    Y_df = pd.DataFrame(Y, columns=[f'Y{i+1}' for i in range(n_features_y)])
    
    return X_df, Y_df

def get_example_datasets():
    """
    Retorna un diccionario con datasets de ejemplo
    """
    
    def marketing_dataset():
        """Dataset de marketing: características del producto vs satisfacción"""
        np.random.seed(42)
        n_samples = 150
        
        # Variables X: características del producto
        precio = np.random.normal(100, 20, n_samples)
        calidad = np.random.normal(7, 1.5, n_samples)
        servicio = np.random.normal(6, 1.2, n_samples)
        marca = np.random.normal(5, 1, n_samples)
        
        X = pd.DataFrame({
            'Precio': precio,
            'Calidad': calidad,
            'Servicio': servicio,
            'Marca': marca
        })
        
        # Variables Y: satisfacción del cliente
        satisfaccion_general = 0.3 * calidad + 0.4 * servicio + 0.2 * marca - 0.1 * (precio/100) + np.random.normal(0, 0.5, n_samples)
        lealtad = 0.5 * satisfaccion_general + 0.3 * marca + np.random.normal(0, 0.3, n_samples)
        recomendacion = 0.4 * satisfaccion_general + 0.3 * servicio + np.random.normal(0, 0.4, n_samples)
        
        Y = pd.DataFrame({
            'Satisfacción_General': satisfaccion_general,
            'Lealtad': lealtad,
            'Recomendación': recomendacion
        })
        
        return X, Y
    
    def educacion_dataset():
        """Dataset educativo: métodos de enseñanza vs rendimiento"""
        np.random.seed(123)
        n_samples = 200
        
        # Variables X: métodos de enseñanza
        clases_magistrales = np.random.normal(5, 1.5, n_samples)
        trabajo_grupal = np.random.normal(4, 1.2, n_samples)
        tecnologia = np.random.normal(3, 1, n_samples)
        
        X = pd.DataFrame({
            'Clases_Magistrales': clases_magistrales,
            'Trabajo_Grupal': trabajo_grupal,
            'Uso_Tecnología': tecnologia
        })
        
        # Variables Y: rendimiento académico
        calificaciones = 0.4 * clases_magistrales + 0.5 * trabajo_grupal + 0.3 * tecnologia + np.random.normal(0, 0.8, n_samples)
        participacion = 0.3 * trabajo_grupal + 0.4 * tecnologia + np.random.normal(0, 0.6, n_samples)
        motivacion = 0.2 * clases_magistrales + 0.6 * trabajo_grupal + 0.4 * tecnologia + np.random.normal(0, 0.7, n_samples)
        
        Y = pd.DataFrame({
            'Calificaciones': calificaciones,
            'Participación': participacion,
            'Motivación': motivacion
        })
        
        return X, Y
    
    def salud_dataset():
        """Dataset de salud: factores de estilo de vida vs indicadores de salud"""
        np.random.seed(456)
        n_samples = 180
        
        # Variables X: estilo de vida
        ejercicio = np.random.normal(3, 1.2, n_samples)
        dieta = np.random.normal(6, 1.5, n_samples)
        sueno = np.random.normal(7, 1, n_samples)
        estres = np.random.normal(5, 1.3, n_samples)
        
        X = pd.DataFrame({
            'Ejercicio_Semanal': ejercicio,
            'Calidad_Dieta': dieta,
            'Horas_Sueño': sueno,
            'Nivel_Estrés': estres
        })
        
        # Variables Y: indicadores de salud
        energia = 0.5 * ejercicio + 0.4 * dieta + 0.3 * sueno - 0.4 * estres + np.random.normal(0, 0.8, n_samples)
        estado_animo = 0.3 * ejercicio + 0.2 * dieta + 0.4 * sueno - 0.5 * estres + np.random.normal(0, 0.6, n_samples)
        salud_general = 0.4 * ejercicio + 0.5 * dieta + 0.3 * sueno - 0.3 * estres + np.random.normal(0, 0.7, n_samples)
        
        Y = pd.DataFrame({
            'Nivel_Energía': energia,
            'Estado_Ánimo': estado_animo,
            'Salud_General': salud_general
        })
        
        return X, Y
    
    return {
        "Marketing - Producto vs Satisfacción": marketing_dataset,
        "Educación - Métodos vs Rendimiento": educacion_dataset,
        "Salud - Estilo de Vida vs Bienestar": salud_dataset
    }
