def get_educational_content(topic):
    """
    Retorna contenido educativo para diferentes temas
    
    Parameters:
    -----------
    topic : str
        Tema del contenido educativo
    
    Returns:
    --------
    str : Contenido educativo en formato markdown
    """
    
    content = {
        "conceptos_basicos": """
        La **Regresión Canónica** es una técnica estadística que permite analizar la relación entre dos conjuntos de variables multivariadas.

        ### Conceptos Clave:

        - **Variables Canónicas**: Combinaciones lineales de las variables originales que maximizan la correlación entre los dos conjuntos
        - **Correlación Canónica**: Medida de la fuerza de la relación entre las variables canónicas (0 a 1)
        - **Cargas Canónicas**: Correlaciones entre las variables originales y las variables canónicas
        - **Pares Canónicos**: Cada par de variables canónicas (una de X, una de Y)

        ### Objetivos:
        
        1. **Reducir dimensionalidad** manteniendo la máxima información
        2. **Identificar patrones** de relación entre conjuntos de variables
        3. **Interpretar relaciones complejas** en términos más simples
        4. **Predecir** un conjunto de variables a partir del otro
        """,
        
        "matematicas": """
        ### Formulación Matemática

        Dado dos conjuntos de variables X (p variables) e Y (q variables), buscamos combinaciones lineales:

        **Variables Canónicas:**
        - U = a₁X₁ + a₂X₂ + ... + aₚXₚ
        - V = b₁Y₁ + b₂Y₂ + ... + bₑYₑ

        **Objetivo:** Maximizar la correlación entre U y V

        **Correlación Canónica:**
        r = corr(U, V) = (aᵀSxy b) / √((aᵀSxx a)(bᵀSyy b))

        donde:
        - Sxx = matriz de covarianza de X
        - Syy = matriz de covarianza de Y  
        - Sxy = matriz de covarianza cruzada entre X e Y

        ### Problema de Optimización

        Maximizar: corr(U, V)
        Sujeto a: Var(U) = Var(V) = 1

        **Solución mediante eigenvalores:**
        
        (Sxx⁻¹Sxy Syy⁻¹Syx)a = λa
        
        Los eigenvalores λ son los cuadrados de las correlaciones canónicas.
        """,
        
        "interpretacion": """
        ### ¿Cómo Interpretar los Resultados?

        #### Correlaciones Canónicas
        - **r > 0.7**: Relación muy fuerte entre los conjuntos
        - **r = 0.5-0.7**: Relación moderada  
        - **r = 0.3-0.5**: Relación débil
        - **r < 0.3**: Relación muy débil o inexistente

        #### Cargas Canónicas
        Las cargas indican qué variables contribuyen más a cada variable canónica:
        - **|carga| > 0.7**: Variable muy importante
        - **|carga| = 0.5-0.7**: Variable importante
        - **|carga| = 0.3-0.5**: Variable moderadamente importante  
        - **|carga| < 0.3**: Variable poco importante

        #### Pruebas de Significancia
        - **Wilks' Lambda**: Prueba la significancia general del modelo
        - **p < 0.05**: Los resultados son estadísticamente significativos
        - **p ≥ 0.05**: No hay evidencia de relación significativa

        #### Varianza Explicada
        Indica qué proporción de la varianza original es capturada por cada par canónico.
        
        #### Análisis de Redundancia
        Mide cuánta varianza de un conjunto puede predecirse desde el otro conjunto.
        """,
        
        "aplicaciones": """
        ### Aplicaciones en Diferentes Campos

        #### 1. Marketing y Negocios
        **Ejemplo**: Relación entre características del producto y satisfacción del cliente
        - **Variables X**: Precio, Calidad, Servicio al cliente, Diseño
        - **Variables Y**: Satisfacción general, Intención de compra, Recomendación

        #### 2. Psicología y Educación  
        **Ejemplo**: Relación entre métodos de enseñanza y rendimiento académico
        - **Variables X**: Horas de clase magistral, Trabajo en grupo, Uso de tecnología
        - **Variables Y**: Calificaciones, Participación, Motivación del estudiante

        #### 3. Medicina y Salud
        **Ejemplo**: Relación entre factores de estilo de vida e indicadores de salud
        - **Variables X**: Ejercicio semanal, Calidad del sueño, Dieta balanceada
        - **Variables Y**: Presión arterial, Índice de masa corporal, Niveles de estrés

        #### 4. Recursos Humanos
        **Ejemplo**: Relación entre habilidades del empleado y rendimiento laboral
        - **Variables X**: Experiencia, Habilidades técnicas, Formación académica
        - **Variables Y**: Productividad, Satisfacción laboral, Evaluaciones de desempeño

        ### Ventajas de la Regresión Canónica
        - Analiza relaciones entre **múltiples variables** simultáneamente
        - **Reduce dimensionalidad** preservando información importante
        - Proporciona una **interpretación clara** de patrones complejos
        - Útil para **predicción** y **clasificación**

        ### Limitaciones
        - Solo detecta **relaciones lineales**
        - Sensible a **outliers**
        - Requiere **variables numéricas**
        - Necesita **muestras grandes** para resultados estables
        """
    }
    
    return content.get(topic, "Contenido no disponible para este tema.")