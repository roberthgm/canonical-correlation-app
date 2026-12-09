import numpy as np
import pandas as pd
from sklearn.cross_decomposition import CCA
from sklearn.preprocessing import StandardScaler
from scipy import stats
from scipy.stats import chi2
import warnings
warnings.filterwarnings('ignore')

def perform_canonical_analysis(X, Y, n_components=None, standardize=True):
    """
    Realiza análisis de regresión canónica
    
    Parameters:
    -----------
    X : DataFrame
        Variables X (predictoras)
    Y : DataFrame
        Variables Y (respuesta)
    n_components : int
        Número de componentes canónicos
    standardize : bool
        Si estandarizar las variables
    
    Returns:
    --------
    dict : Diccionario con resultados del análisis
    """
    
    # Convertir a numpy arrays
    X_array = X.values
    Y_array = Y.values
    
    # Determinar número de componentes
    if n_components is None:
        n_components = min(X_array.shape[1], Y_array.shape[1])
    
    # Estandarizar si es necesario
    if standardize:
        scaler_x = StandardScaler()
        scaler_y = StandardScaler()
        X_scaled = scaler_x.fit_transform(X_array)
        Y_scaled = scaler_y.fit_transform(Y_array)
    else:
        X_scaled = X_array
        Y_scaled = Y_array
    
    # Realizar análisis canónico usando CCA
    cca = CCA(n_components=n_components)
    cca.fit(X_scaled, Y_scaled)
    
    # Obtener variables canónicas
    X_canonical, Y_canonical = cca.transform(X_scaled, Y_scaled)
    
    # Calcular correlaciones canónicas
    canonical_correlations = []
    for i in range(n_components):
        corr = np.corrcoef(X_canonical[:, i], Y_canonical[:, i])[0, 1]
        canonical_correlations.append(abs(corr))
    
    canonical_correlations = np.array(canonical_correlations)
    
    # Calcular cargas canónicas (correlaciones entre variables originales y canónicas)
    X_loadings = np.zeros((X_scaled.shape[1], n_components))
    Y_loadings = np.zeros((Y_scaled.shape[1], n_components))
    
    for i in range(n_components):
        for j in range(X_scaled.shape[1]):
            X_loadings[j, i] = np.corrcoef(X_scaled[:, j], X_canonical[:, i])[0, 1]
        
        for j in range(Y_scaled.shape[1]):
            Y_loadings[j, i] = np.corrcoef(Y_scaled[:, j], Y_canonical[:, i])[0, 1]
    
    # Calcular coeficientes canónicos
    X_weights = cca.x_weights_
    Y_weights = cca.y_weights_
    
    return {
        'canonical_correlations': canonical_correlations,
        'X_canonical': X_canonical,
        'Y_canonical': Y_canonical,
        'X_loadings': X_loadings,
        'Y_loadings': Y_loadings,
        'X_weights': X_weights,
        'Y_weights': Y_weights,
        'n_components': n_components,
        'cca_model': cca
    }

def calculate_significance_tests(X, Y, results, alpha=0.05):
    """
    Calcula pruebas de significancia para el análisis canónico
    
    Parameters:
    -----------
    X : DataFrame
        Variables X
    Y : DataFrame
        Variables Y
    results : dict
        Resultados del análisis canónico
    alpha : float
        Nivel de significancia
    
    Returns:
    --------
    dict : Diccionario con resultados de las pruebas
    """
    
    n = X.shape[0]  # número de observaciones
    p = X.shape[1]  # número de variables X
    q = Y.shape[1]  # número de variables Y
    
    canonical_correlations = results['canonical_correlations']
    n_components = len(canonical_correlations)
    
    # Calcular Wilks' Lambda
    wilks_lambda = 1.0
    for corr in canonical_correlations:
        wilks_lambda *= (1 - corr**2)
    
    # Calcular estadístico chi-cuadrado para cada par canónico
    chi2_stats = []
    p_values = []
    
    for i in range(n_components):
        # Wilks' Lambda para los pares restantes
        lambda_i = 1.0
        for j in range(i, n_components):
            lambda_i *= (1 - canonical_correlations[j]**2)
        
        # Estadístico chi-cuadrado
        chi2_stat = -(n - 1 - 0.5 * (p + q + 1)) * np.log(lambda_i)
        chi2_stats.append(chi2_stat)
        
        # Grados de libertad
        df = (p - i) * (q - i)
        
        # p-valor
        p_value = 1 - chi2.cdf(chi2_stat, df)
        p_values.append(p_value)
    
    # Estadístico F para el modelo completo
    f_statistic = ((1 - wilks_lambda) / wilks_lambda) * ((n - p - q - 1) / (p * q))
    
    # Grados de libertad para F
    df1 = p * q
    df2 = n - p - q - 1
    
    # p-valor para F
    f_p_value = 1 - stats.f.cdf(f_statistic, df1, df2)
    
    return {
        'wilks_lambda': wilks_lambda,
        'chi2_stats': np.array(chi2_stats),
        'p_values': np.array(p_values),
        'f_statistic': f_statistic,
        'f_p_value': f_p_value,
        'alpha': alpha,
        'degrees_freedom': [((p - i) * (q - i)) for i in range(n_components)]
    }

def calculate_redundancy_analysis(X, Y, results):
    """
    Calcula análisis de redundancia
    
    Parameters:
    -----------
    X : DataFrame
        Variables X
    Y : DataFrame
        Variables Y
    results : dict
        Resultados del análisis canónico
    
    Returns:
    --------
    dict : Diccionario con análisis de redundancia
    """
    
    canonical_correlations = results['canonical_correlations']
    X_canonical = results['X_canonical']
    Y_canonical = results['Y_canonical']
    X_loadings = results['X_loadings']
    Y_loadings = results['Y_loadings']
    
    n_components = len(canonical_correlations)
    
    # Calcular varianza explicada por cada variable canónica
    var_explained_x = []
    var_explained_y = []
    
    for i in range(n_components):
        # Varianza explicada en X por la i-ésima variable canónica X
        var_x = np.mean(X_loadings[:, i]**2)
        var_explained_x.append(var_x)
        
        # Varianza explicada en Y por la i-ésima variable canónica Y
        var_y = np.mean(Y_loadings[:, i]**2)
        var_explained_y.append(var_y)
    
    # Redundancia: proporción de varianza de Y explicada por X
    redundancy_x_to_y = np.array(var_explained_y) * (canonical_correlations**2)
    
    # Redundancia: proporción de varianza de X explicada por Y
    redundancy_y_to_x = np.array(var_explained_x) * (canonical_correlations**2)
    
    return {
        'var_explained_x': np.array(var_explained_x),
        'var_explained_y': np.array(var_explained_y),
        'redundancy_x_to_y': redundancy_x_to_y,
        'redundancy_y_to_x': redundancy_y_to_x,
        'total_redundancy_x_to_y': np.sum(redundancy_x_to_y),
        'total_redundancy_y_to_x': np.sum(redundancy_y_to_x)
    }

def interpret_canonical_analysis(results, significance_results, X_columns, Y_columns):
    """
    Genera interpretación automática de los resultados
    
    Parameters:
    -----------
    results : dict
        Resultados del análisis canónico
    significance_results : dict
        Resultados de las pruebas de significancia
    X_columns : list
        Nombres de las variables X
    Y_columns : list
        Nombres de las variables Y
    
    Returns:
    --------
    dict : Diccionario con interpretación
    """
    
    canonical_correlations = results['canonical_correlations']
    p_values = significance_results['p_values']
    X_loadings = results['X_loadings']
    Y_loadings = results['Y_loadings']
    
    interpretation = {}
    
    # Interpretación general
    max_corr = canonical_correlations[0]
    significant_pairs = sum(p_values < 0.05)
    
    if significant_pairs > 0:
        interpretation['general'] = f"Se encontraron {significant_pairs} pares canónicos significativos. "
        
        if max_corr > 0.7:
            interpretation['general'] += "La relación entre los conjuntos de variables es muy fuerte."
        elif max_corr > 0.5:
            interpretation['general'] += "La relación entre los conjuntos de variables es moderada."
        elif max_corr > 0.3:
            interpretation['general'] += "La relación entre los conjuntos de variables es débil pero detectable."
        else:
            interpretation['general'] += "La relación entre los conjuntos de variables es muy débil."
    else:
        interpretation['general'] = "No se encontraron relaciones significativas entre los conjuntos de variables."
    
    # Interpretación por par canónico
    interpretation['pairs'] = []
    
    for i in range(len(canonical_correlations)):
        pair_interpretation = {
            'pair': i + 1,
            'correlation': canonical_correlations[i],
            'p_value': p_values[i],
            'significant': p_values[i] < 0.05,
            'variance_explained': canonical_correlations[i]**2
        }
        
        if pair_interpretation['significant']:
            # Variables más importantes para X
            x_importance = [(X_columns[j], abs(X_loadings[j, i])) for j in range(len(X_columns))]
            x_importance.sort(key=lambda x: x[1], reverse=True)
            pair_interpretation['important_x_vars'] = x_importance[:3]
            
            # Variables más importantes para Y
            y_importance = [(Y_columns[j], abs(Y_loadings[j, i])) for j in range(len(Y_columns))]
            y_importance.sort(key=lambda x: x[1], reverse=True)
            pair_interpretation['important_y_vars'] = y_importance[:3]
        
        interpretation['pairs'].append(pair_interpretation)
    
    return interpretation
