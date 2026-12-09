# Herramienta educativa de correlación canónica

Aplicación web en Flask para aprender y aplicar el **análisis de correlación canónica (CCA)**: carga de datos,
generación de datos de ejemplo, cálculo de las correlaciones canónicas, pruebas de significancia y gráficos interactivos.

## Estructura
| Ruta | Descripción |
|---|---|
| `app.py` | Aplicación Flask y rutas |
| `utils/canonical_analysis.py` | Cálculo de CCA (scikit-learn) y pruebas estadísticas (SciPy) |
| `utils/data_generator.py` | Datos sintéticos de ejemplo |
| `utils/visualizations.py` | Gráficos Plotly / Matplotlib |
| `utils/educational_content.py` | Contenido teórico paso a paso |
| `templates/` | Vistas HTML con Bootstrap 5 |

## Ejecutar
```bash
pip install -r requirements.txt
export SECRET_KEY="una-clave-larga"   # opcional en local
python app.py
```

**Stack:** Python · Flask · scikit-learn · SciPy · Plotly · Bootstrap
