import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns

def plot_canonical_correlations(results, significance_results):
    """
    Crea gráfico de correlaciones canónicas
    
    Parameters:
    -----------
    results : dict
        Resultados del análisis canónico
    significance_results : dict
        Resultados de las pruebas de significancia
    
    Returns:
    --------
    plotly.graph_objects.Figure : Gráfico de correlaciones
    """
    
    canonical_correlations = results['canonical_correlations']
    p_values = significance_results['p_values']
    
    # Crear colores basados en significancia
    colors = ['#2E86AB' if p < 0.05 else '#A23B72' for p in p_values]
    
    # Crear gráfico de barras
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=[f'Par {i+1}' for i in range(len(canonical_correlations))],
        y=canonical_correlations,
        marker_color=colors,
        text=[f'{corr:.3f}' for corr in canonical_correlations],
        textposition='auto',
        name='Correlación Canónica'
    ))
    
    # Añadir línea de referencia
    fig.add_hline(y=0.5, line_dash="dash", line_color="gray", 
                  annotation_text="Correlación Moderada (0.5)")
    
    fig.update_layout(
        title='Correlaciones Canónicas por Par',
        xaxis_title='Par Canónico',
        yaxis_title='Correlación Canónica',
        yaxis=dict(range=[0, 1]),
        showlegend=False,
        height=400
    )
    
    # Añadir anotaciones de significancia
    for i, (corr, p_val) in enumerate(zip(canonical_correlations, p_values)):
        if p_val < 0.05:
            fig.add_annotation(
                x=i,
                y=corr + 0.05,
                text="***" if p_val < 0.001 else "**" if p_val < 0.01 else "*",
                showarrow=False,
                font=dict(size=16, color='red')
            )
    
    return fig

def plot_canonical_variates(results):
    """
    Crea gráfico de variables canónicas
    
    Parameters:
    -----------
    results : dict
        Resultados del análisis canónico
    
    Returns:
    --------
    plotly.graph_objects.Figure : Gráfico de variables canónicas
    """
    
    X_canonical = results['X_canonical']
    Y_canonical = results['Y_canonical']
    canonical_correlations = results['canonical_correlations']
    
    # Crear subgráficos
    n_components = min(3, len(canonical_correlations))  # Mostrar máximo 3 pares
    
    fig = make_subplots(
        rows=1, cols=n_components,
        subplot_titles=[f'Par {i+1} (r={canonical_correlations[i]:.3f})' 
                       for i in range(n_components)],
        horizontal_spacing=0.1
    )
    
    # Colores para cada par
    colors = ['#2E86AB', '#A23B72', '#F18F01']
    
    for i in range(n_components):
        fig.add_trace(
            go.Scatter(
                x=X_canonical[:, i],
                y=Y_canonical[:, i],
                mode='markers',
                marker=dict(
                    color=colors[i % len(colors)],
                    size=6,
                    opacity=0.7
                ),
                name=f'Par {i+1}',
                showlegend=False
            ),
            row=1, col=i+1
        )
        
        # Añadir línea de regresión
        z = np.polyfit(X_canonical[:, i], Y_canonical[:, i], 1)
        p = np.poly1d(z)
        x_line = np.linspace(X_canonical[:, i].min(), X_canonical[:, i].max(), 100)
        
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=p(x_line),
                mode='lines',
                line=dict(color='red', dash='dash'),
                name='Línea de Regresión',
                showlegend=False
            ),
            row=1, col=i+1
        )
    
    fig.update_layout(
        title='Diagramas de Dispersión de Variables Canónicas',
        height=400,
        showlegend=False
    )
    
    # Actualizar ejes
    for i in range(n_components):
        fig.update_xaxes(title_text=f'Variable Canónica X{i+1}', row=1, col=i+1)
        fig.update_yaxes(title_text=f'Variable Canónica Y{i+1}', row=1, col=i+1)
    
    return fig

def plot_canonical_loadings(results):
    """
    Crea gráfico de cargas canónicas
    
    Parameters:
    -----------
    results : dict
        Resultados del análisis canónico
    
    Returns:
    --------
    plotly.graph_objects.Figure : Gráfico de cargas canónicas
    """
    
    X_loadings = results['X_loadings']
    Y_loadings = results['Y_loadings']
    n_components = results['n_components']
    
    # Crear subgráficos
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=['Cargas Canónicas - Variables X', 'Cargas Canónicas - Variables Y'],
        vertical_spacing=0.15
    )
    
    # Mostrar máximo 3 componentes
    n_comp_to_show = min(3, n_components)
    
    # Cargas X
    for i in range(n_comp_to_show):
        fig.add_trace(
            go.Bar(
                x=[f'X{j+1}' for j in range(X_loadings.shape[0])],
                y=X_loadings[:, i],
                name=f'Componente {i+1}',
                marker_color=px.colors.qualitative.Set1[i]
            ),
            row=1, col=1
        )
    
    # Cargas Y
    for i in range(n_comp_to_show):
        fig.add_trace(
            go.Bar(
                x=[f'Y{j+1}' for j in range(Y_loadings.shape[0])],
                y=Y_loadings[:, i],
                name=f'Componente {i+1}',
                marker_color=px.colors.qualitative.Set1[i],
                showlegend=False
            ),
            row=2, col=1
        )
    
    fig.update_layout(
        title='Cargas Canónicas por Variable',
        height=600,
        barmode='group'
    )
    
    fig.update_yaxes(title_text='Carga Canónica', row=1, col=1)
    fig.update_yaxes(title_text='Carga Canónica', row=2, col=1)
    fig.update_xaxes(title_text='Variables X', row=1, col=1)
    fig.update_xaxes(title_text='Variables Y', row=2, col=1)
    
    return fig

def plot_loadings_heatmap(results, X_columns, Y_columns):
    """
    Crea mapa de calor de cargas canónicas
    
    Parameters:
    -----------
    results : dict
        Resultados del análisis canónico
    X_columns : list
        Nombres de las variables X
    Y_columns : list
        Nombres de las variables Y
    
    Returns:
    --------
    plotly.graph_objects.Figure : Mapa de calor de cargas
    """
    
    X_loadings = results['X_loadings']
    Y_loadings = results['Y_loadings']
    n_components = results['n_components']
    
    # Crear subgráficos
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=['Cargas X', 'Cargas Y'],
        horizontal_spacing=0.1
    )
    
    # Mapa de calor para X
    fig.add_trace(
        go.Heatmap(
            z=X_loadings,
            x=[f'CV{i+1}' for i in range(n_components)],
            y=X_columns,
            colorscale='RdBu',
            zmid=0,
            showscale=False,
            text=np.round(X_loadings, 2),
            texttemplate="%{text}",
            textfont={"size": 10}
        ),
        row=1, col=1
    )
    
    # Mapa de calor para Y
    fig.add_trace(
        go.Heatmap(
            z=Y_loadings,
            x=[f'CV{i+1}' for i in range(n_components)],
            y=Y_columns,
            colorscale='RdBu',
            zmid=0,
            showscale=True,
            text=np.round(Y_loadings, 2),
            texttemplate="%{text}",
            textfont={"size": 10}
        ),
        row=1, col=2
    )
    
    fig.update_layout(
        title='Mapa de Calor de Cargas Canónicas',
        height=400
    )
    
    return fig

def plot_variance_explained(results):
    """
    Crea gráfico de varianza explicada
    
    Parameters:
    -----------
    results : dict
        Resultados del análisis canónico
    
    Returns:
    --------
    plotly.graph_objects.Figure : Gráfico de varianza explicada
    """
    
    canonical_correlations = results['canonical_correlations']
    variance_explained = canonical_correlations**2
    cumulative_variance = np.cumsum(variance_explained)
    
    fig = go.Figure()
    
    # Barras de varianza explicada
    fig.add_trace(go.Bar(
        x=[f'Par {i+1}' for i in range(len(variance_explained))],
        y=variance_explained,
        name='Varianza Explicada',
        marker_color='lightblue',
        yaxis='y'
    ))
    
    # Línea de varianza acumulada
    fig.add_trace(go.Scatter(
        x=[f'Par {i+1}' for i in range(len(cumulative_variance))],
        y=cumulative_variance,
        mode='lines+markers',
        name='Varianza Acumulada',
        line=dict(color='red', width=2),
        marker=dict(size=8),
        yaxis='y2'
    ))
    
    fig.update_layout(
        title='Varianza Explicada por Par Canónico',
        xaxis_title='Par Canónico',
        yaxis=dict(
            title='Varianza Explicada',
            side='left'
        ),
        yaxis2=dict(
            title='Varianza Acumulada',
            side='right',
            overlaying='y'
        ),
        height=400,
        legend=dict(x=0.7, y=0.9)
    )
    
    return fig

def plot_biplot(results, X_columns, Y_columns):
    """
    Crea biplot de las variables canónicas
    
    Parameters:
    -----------
    results : dict
        Resultados del análisis canónico
    X_columns : list
        Nombres de las variables X
    Y_columns : list
        Nombres de las variables Y
    
    Returns:
    --------
    plotly.graph_objects.Figure : Biplot
    """
    
    X_canonical = results['X_canonical']
    Y_canonical = results['Y_canonical']
    X_loadings = results['X_loadings']
    Y_loadings = results['Y_loadings']
    
    # Usar los dos primeros componentes
    fig = go.Figure()
    
    # Puntos de observaciones
    fig.add_trace(go.Scatter(
        x=X_canonical[:, 0],
        y=X_canonical[:, 1],
        mode='markers',
        marker=dict(
            color='lightblue',
            size=4,
            opacity=0.6
        ),
        name='Variables X',
        showlegend=True
    ))
    
    fig.add_trace(go.Scatter(
        x=Y_canonical[:, 0],
        y=Y_canonical[:, 1],
        mode='markers',
        marker=dict(
            color='lightcoral',
            size=4,
            opacity=0.6
        ),
        name='Variables Y',
        showlegend=True
    ))
    
    # Vectores de cargas X
    scale_factor = 3
    for i, var in enumerate(X_columns):
        fig.add_trace(go.Scatter(
            x=[0, X_loadings[i, 0] * scale_factor],
            y=[0, X_loadings[i, 1] * scale_factor],
            mode='lines+text',
            line=dict(color='blue', width=2),
            text=['', var],
            textposition='top center',
            name=f'X: {var}',
            showlegend=False
        ))
    
    # Vectores de cargas Y
    for i, var in enumerate(Y_columns):
        fig.add_trace(go.Scatter(
            x=[0, Y_loadings[i, 0] * scale_factor],
            y=[0, Y_loadings[i, 1] * scale_factor],
            mode='lines+text',
            line=dict(color='red', width=2),
            text=['', var],
            textposition='top center',
            name=f'Y: {var}',
            showlegend=False
        ))
    
    fig.update_layout(
        title='Biplot de Variables Canónicas',
        xaxis_title='Primera Variable Canónica',
        yaxis_title='Segunda Variable Canónica',
        height=500,
        showlegend=True
    )
    
    return fig
