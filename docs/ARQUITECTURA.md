> Notas técnicas generadas durante el desarrollo (en inglés).

# Canonical Correlation Analysis Educational Tool

## Overview

This is an educational web application built with Flask that provides an interactive platform for learning and performing Canonical Correlation Analysis (CCA). The application is designed to help users understand the statistical technique through theory, hands-on data analysis, and interactive visualizations.

## System Architecture

### Frontend Architecture
- **Framework**: Flask web application with Bootstrap UI
- **UI Structure**: Multi-page application with navigation tabs
- **Visualization**: Plotly for interactive charts and Matplotlib/Seaborn for static plots
- **State Management**: Flask session state for maintaining data and analysis results across pages
- **Styling**: Bootstrap 5 with custom CSS for modern, educational-focused design

### Backend Architecture
- **Core Logic**: Modular Python architecture with specialized utility modules
- **Data Processing**: Pandas and NumPy for data manipulation
- **Statistical Analysis**: Scikit-learn CCA implementation with scipy for statistical tests
- **Code Organization**: Separated concerns across utility modules
- **API Design**: RESTful endpoints for frontend-backend communication

## Key Components

### 1. Main Application (app.py)
- **Purpose**: Main application entry point and navigation controller
- **Features**: 
  - Multi-page navigation system
  - Session state management
  - Page routing and rendering
- **Design Decision**: Streamlit's native page system chosen for simplicity and educational focus

### 2. Canonical Analysis Module (utils/canonical_analysis.py)
- **Purpose**: Core statistical analysis functionality
- **Features**:
  - CCA implementation using sklearn
  - Data standardization options
  - Statistical significance testing
- **Design Decision**: Scikit-learn CCA chosen for reliability and educational transparency

### 3. Data Generation Module (utils/data_generator.py)
- **Purpose**: Synthetic data generation for educational examples
- **Features**:
  - Multiple dataset types (linear correlation, non-linear patterns)
  - Configurable correlation strength and noise levels
  - Example datasets for learning
- **Design Decision**: Synthetic data generation enables controlled learning environments

### 4. Visualization Module (utils/visualizations.py)
- **Purpose**: Interactive and static visualization creation
- **Features**:
  - Canonical correlation plots
  - Loading plots for variable interpretation
  - Variate scatter plots
- **Design Decision**: Plotly chosen for interactivity, supporting educational exploration

### 5. Educational Content Module (utils/educational_content.py)
- **Purpose**: Structured educational content delivery
- **Features**:
  - Conceptual explanations
  - Mathematical formulations
  - Step-by-step guidance
- **Design Decision**: Separated content from logic for easy maintenance and translation

## Data Flow

1. **Data Input**: Users can upload data or generate synthetic datasets
2. **Data Processing**: Standardization and validation of input data
3. **Analysis Execution**: CCA computation with configurable parameters
4. **Results Generation**: Statistical results, correlations, and loadings
5. **Visualization**: Interactive charts and plots for interpretation
6. **Educational Context**: Explanations and guidance throughout the process

## External Dependencies

### Core Libraries
- **Streamlit**: Web application framework
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Scikit-learn**: Machine learning algorithms (CCA implementation)
- **SciPy**: Statistical functions and tests

### Visualization Libraries
- **Plotly**: Interactive plotting
- **Matplotlib**: Static plotting
- **Seaborn**: Statistical visualizations

### Rationale
- Libraries chosen for educational clarity and reliability
- Mainstream packages ensure good documentation and community support
- Interactive visualizations enhance learning experience

## Deployment Strategy

### Current Setup
- **Platform**: Designed for Replit deployment
- **Requirements**: Python environment with scientific computing stack
- **Configuration**: Streamlit configuration for web deployment

### Deployment Considerations
- No database required (uses session state)
- Self-contained application with all dependencies
- Suitable for educational environments and cloud deployment

## Changelog

- July 07, 2025. Initial setup

