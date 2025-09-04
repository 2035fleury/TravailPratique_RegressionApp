import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Utiliser le backend non interactif
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
import scipy.stats as stats
import joblib
from io import BytesIO
import base64
from flask import Flask, render_template, request, redirect, url_for, flash, send_file, session
from datetime import datetime
import traceback

app = Flask(__name__)
app.secret_key = 'votre_cle_secrete_ici_12345'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MODEL_FOLDER'] = 'models'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Assurez-vous que les dossiers existent
for folder in [app.config['UPLOAD_FOLDER'], app.config['MODEL_FOLDER']]:
    if not os.path.exists(folder):
        os.makedirs(folder)

# Fonction utilitaire pour arrondir en toute sécurité
def safe_round(value, decimals=4):
    """Arrondit une valeur de manière sécurisée, gère les None et NaN"""
    if value is None or (hasattr(value, 'dtype') and np.isnan(value)):
        return 0
    try:
        return round(float(value), decimals)
    except (ValueError, TypeError):
        return 0

# Routes principales
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload_dataset')
def upload_dataset():
    return render_template('upload.html')

@app.route('/simple_regression')
def simple_regression():
    return render_template('simple.html')

@app.route('/multiple_regression')
def multiple_regression():
    return render_template('multiple.html')

@app.route('/data_analysis')
def data_analysis():
    return render_template('analysis.html')

# Fonction pour lire les datasets
def read_dataset(filepath):
    if filepath.endswith('.csv'):
        return pd.read_csv(filepath)
    elif filepath.endswith(('.xls', '.xlsx')):
        return pd.read_excel(filepath)
    else:
        raise ValueError("Format de fichier non supporté")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ['csv', 'xls', 'xlsx']

# Route pour uploader le dataset
@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        flash('Aucun fichier sélectionné', 'error')
        return redirect(url_for('upload_dataset'))
    
    file = request.files['file']
    if file.filename == '':
        flash('Aucun fichier sélectionné', 'error')
        return redirect(url_for('upload_dataset'))
    
    if file and allowed_file(file.filename):
        try:
            # Lire le fichier
            filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Lire le dataset
            df = read_dataset(filepath)
            
            # Stocker les informations du dataset dans la session
            session['current_dataset'] = {
                'filename': filename,
                'filepath': filepath,
                'columns': list(df.columns),
                'shape': df.shape,
                'preview': df.head(10).to_dict('records'),
                'dtypes': df.dtypes.astype(str).to_dict(),
                'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
                'categorical_columns': df.select_dtypes(include=['object']).columns.tolist()
            }
            
            flash('Dataset uploadé avec succès!', 'success')
            return render_template('dataset.html', 
                                 data=session['current_dataset'],
                                 df_preview=df.head(10).to_html(classes='table table-striped', index=False))
        
        except Exception as e:
            flash(f"Erreur lors de la lecture du fichier: {str(e)}", "error")
            return redirect(url_for('upload_dataset'))
    else:
        flash('Type de fichier non autorisé. Veuillez uploader un CSV ou Excel.', 'error')
        return redirect(url_for('upload_dataset'))

# Route pour analyser le dataset uploadé
@app.route('/analyze', methods=['POST'])
def analyze_dataset():
    try:
        if 'current_dataset' not in session:
            flash('Aucun dataset chargé. Veuillez uploader un dataset d\'abord.', 'error')
            return redirect(url_for('upload_dataset'))
        
        data = session['current_dataset']
        target_var = request.form['target_var']
        test_size = float(request.form.get('test_size', 20)) / 100.0
        model_type = request.form.get('model_type', 'linear')
        
        filepath = data['filepath']
        df = read_dataset(filepath)
        
        # Vérifier que la variable cible existe
        if target_var not in df.columns:
            flash(f"La variable cible '{target_var}' n'existe pas dans le dataset", "error")
            return redirect(url_for('upload_dataset'))
        
        # Préparation des données
        X, y, preprocessing_info = prepare_data(df, target_var)
        
        if X.shape[1] == 0:
            flash("Aucune variable numérique trouvée pour l'analyse. Veuillez vérifier votre dataset.", "error")
            return redirect(url_for('upload_dataset'))
        
        # Séparation en train/test
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        
        # Standardisation des features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Sélection du modèle
        if model_type == 'ridge':
            model = Ridge(alpha=1.0)
        elif model_type == 'lasso':
            model = Lasso(alpha=0.1)
        else:
            model = LinearRegression()
        
        # Entraînement du modèle
        model.fit(X_train_scaled, y_train)
        
        # Validation croisée
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
        
        # Prédictions
        y_pred_train = model.predict(X_train_scaled)
        y_pred_test = model.predict(X_test_scaled)
        
        # Métriques d'évaluation avec safe_round
        metrics = {
            'train': {
                'r2': safe_round(r2_score(y_train, y_pred_train)),
                'mse': safe_round(mean_squared_error(y_train, y_pred_train)),
                'rmse': safe_round(np.sqrt(mean_squared_error(y_train, y_pred_train))),
                'mae': safe_round(mean_absolute_error(y_train, y_pred_train))
            },
            'test': {
                'r2': safe_round(r2_score(y_test, y_pred_test)),
                'mse': safe_round(mean_squared_error(y_test, y_pred_test)),
                'rmse': safe_round(np.sqrt(mean_squared_error(y_test, y_pred_test))),
                'mae': safe_round(mean_absolute_error(y_test, y_pred_test))
            },
            'cv': {
                'mean_r2': safe_round(cv_scores.mean()),
                'std_r2': safe_round(cv_scores.std())
            }
        }
        
        # Coefficients du modèle avec safe_round
        coefficients = {}
        for feature, coef in zip(X.columns, model.coef_):
            coefficients[feature] = safe_round(coef)
        
        intercept = safe_round(model.intercept_)
        
        # Statistiques descriptives
        descriptive_stats = df.describe().round(2).to_dict()
        
        # Analyse des résidus
        residuals_train = y_train - y_pred_train
        residuals_test = y_test - y_pred_test
        
        # Création de graphiques
        plots = create_plots(df, X, y, target_var, y_test, y_pred_test, residuals_test, model)
        
        # Feature importance
        feature_importance = get_feature_importance(X.columns, model.coef_)
        
        # Sauvegarder le modèle et le scaler
        model_data = {
            'model': model,
            'scaler': scaler,
            'features': X.columns.tolist(),
            'target': target_var,
            'preprocessing_info': preprocessing_info
        }
        model_filename = f"model_{data['filename'].split('.')[0]}.joblib"
        model_path = os.path.join(app.config['MODEL_FOLDER'], model_filename)
        joblib.dump(model_data, model_path)
        
        return render_template('results.html', 
                             filename=data['filename'],
                             target_var=target_var,
                             metrics=metrics,
                             coefficients=coefficients,
                             intercept=intercept,
                             descriptive_stats=descriptive_stats,
                             plots=plots,
                             model_filename=model_filename,
                             features=list(X.columns),
                             test_size=test_size*100,
                             feature_importance=feature_importance,
                             model_type=model_type,
                             preprocessing_info=preprocessing_info)
    
    except Exception as e:
        flash(f"Erreur lors de l'analyse: {str(e)}", "error")
        return redirect(url_for('upload_dataset'))

def prepare_data(df, target_var):
    """Prépare les données pour la modélisation"""
    X = df.drop(target_var, axis=1)
    y = df[target_var]
    
    preprocessing_info = {
        'original_columns': X.columns.tolist(),
        'dropped_columns': [],
        'encoded_columns': {}
    }
    
    # Gestion des variables catégorielles
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns
    for col in categorical_cols:
        if X[col].nunique() <= 10:  # Encoder seulement les variables avec peu de catégories
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            preprocessing_info['encoded_columns'][col] = dict(zip(le.classes_, le.transform(le.classes_)))
        else:
            # Supprimer les variables avec trop de catégories
            X = X.drop(col, axis=1)
            preprocessing_info['dropped_columns'].append(col)
    
    # Ne garder que les colonnes numériques
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    X = X[numeric_cols]
    
    # Gestion des valeurs manquantes
    for col in X.columns:
        if X[col].isnull().sum() > 0:
            X[col] = X[col].fillna(X[col].mean())
    
    return X, y, preprocessing_info

def get_feature_importance(feature_names, coefficients):
    """Calcule l'importance des features"""
    importance = pd.DataFrame({
        'feature': feature_names,
        'coefficient': coefficients,
        'abs_coefficient': [abs(float(coef)) if not np.isnan(coef) and coef is not None else 0 for coef in coefficients]
    }).sort_values('abs_coefficient', ascending=False)
    
    return importance.to_dict('records')

@app.route('/download-model/<model_filename>')
def download_model(model_filename):
    model_path = os.path.join(app.config['MODEL_FOLDER'], model_filename)
    return send_file(model_path, as_attachment=True)

def save_plot_to_base64():
    img = BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight', dpi=100)
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode('utf8')
    plt.close()
    return plot_url

def create_plots(df, X, y, target_var, y_test, y_pred_test, residuals_test, model):
    plots = {}
    
    # 1. Distribution de la variable cible
    plt.figure(figsize=(10, 6))
    sns.histplot(y, kde=True)
    plt.title(f'Distribution de la variable cible: {target_var}')
    plt.xlabel(target_var)
    plots['target_dist'] = save_plot_to_base64()
    
    # 2. Matrice de corrélation
    plt.figure(figsize=(12, 10))
    numeric_df = df.select_dtypes(include=[np.number])
    correlation_matrix = numeric_df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
    plt.title('Matrice de corrélation')
    plots['correlation_matrix'] = save_plot_to_base64()
    
    # 3. Prédictions vs valeurs réelles
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred_test, alpha=0.7)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel('Valeurs réelles')
    plt.ylabel('Valeurs prédites')
    plt.title('Prédictions vs Valeurs réelles')
    plots['predictions_vs_actual'] = save_plot_to_base64()
    
    # 4. Analyse des résidus
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Résidus vs prédictions
    axes[0].scatter(y_pred_test, residuals_test, alpha=0.7)
    axes[0].axhline(y=0, color='r', linestyle='--')
    axes[0].set_xlabel('Valeurs prédites')
    axes[0].set_ylabel('Résidus')
    axes[0].set_title('Résidus vs Prédictions')
    
    # Distribution des résidus
    axes[1].hist(residuals_test, bins=30, edgecolor='black', alpha=0.7)
    axes[1].axvline(x=0, color='r', linestyle='--')
    axes[1].set_xlabel('Résidus')
    axes[1].set_ylabel('Fréquence')
    axes[1].set_title('Distribution des résidus')
    
    plt.tight_layout()
    plots['residuals_analysis'] = save_plot_to_base64()
    
    # 5. Importance des caractéristiques
    if hasattr(model, 'coef_'):
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'coefficient': [abs(float(coef)) if not np.isnan(coef) and coef is not None else 0 for coef in model.coef_]
        }).sort_values('coefficient', ascending=False).head(10)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x='coefficient', y='feature', data=feature_importance)
        plt.title('Top 10 des caractéristiques les plus importantes')
        plt.xlabel('Valeur absolue du coefficient')
        plt.ylabel('Caractéristique')
        plots['feature_importance'] = save_plot_to_base64()
    
    return plots

# Régression linéaire simple - CORRIGÉE
@app.route('/simple', methods=['POST'])
def simple_regression_analysis():
    try:
        # Vérifier si un fichier a été uploadé
        if 'file' in request.files and request.files['file'].filename != '':
            file = request.files['file']
            if file and allowed_file(file.filename):
                if file.filename.endswith('.csv'):
                    df = pd.read_csv(file)
                elif file.filename.endswith(('.xls', '.xlsx')):
                    df = pd.read_excel(file)
                else:
                    flash("Format de fichier non supporté", "error")
                    return redirect(url_for('simple_regression'))
                    
                x_column = request.form.get('x_column')
                y_column = request.form.get('y_column')
                
                if not x_column or not y_column:
                    flash("Veuillez sélectionner les colonnes X et Y", "error")
                    return redirect(url_for('simple_regression'))
                
                if x_column not in df.columns or y_column not in df.columns:
                    flash("Les colonnes spécifiées n'existent pas", "error")
                    return redirect(url_for('simple_regression'))
                
                # Nettoyer les données
                df_clean = df[[x_column, y_column]].dropna()
                x_values = df_clean[x_column].values
                y_values = df_clean[y_column].values
                
                if len(x_values) < 2:
                    flash("Pas assez de données pour l'analyse", "error")
                    return redirect(url_for('simple_regression'))
            else:
                flash("Fichier non valide", "error")
                return redirect(url_for('simple_regression'))
        else:
            # Données manuelles
            x_values_str = request.form.get('x_values', '')
            y_values_str = request.form.get('y_values', '')
            
            if not x_values_str or not y_values_str:
                flash("Veuillez entrer des valeurs pour X et Y", "error")
                return redirect(url_for('simple_regression'))
            
            try:
                x_values = list(map(float, x_values_str.split(',')))
                y_values = list(map(float, y_values_str.split(',')))
            except ValueError:
                flash("Les valeurs doivent être numériques et séparées par des virgules", "error")
                return redirect(url_for('simple_regression'))
            
            if len(x_values) != len(y_values):
                flash("Les listes X et Y doivent avoir la même longueur", "error")
                return redirect(url_for('simple_regression'))
            
            if len(x_values) < 2:
                flash("Au moins 2 points de données sont nécessaires", "error")
                return redirect(url_for('simple_regression'))
        
        # Conversion en array numpy
        X = np.array(x_values).reshape(-1, 1)
        y = np.array(y_values)
        
        # Vérifier qu'il n'y a pas de valeurs NaN
        if np.any(np.isnan(X)) or np.any(np.isnan(y)):
            flash("Les données contiennent des valeurs non numériques", "error")
            return redirect(url_for('simple_regression'))
        
        # Entraînement du modèle
        model = LinearRegression()
        model.fit(X, y)
        
        # Prédictions
        y_pred = model.predict(X)
        
        # Métriques avec safe_round
        r2 = safe_round(r2_score(y, y_pred))
        mse = safe_round(mean_squared_error(y, y_pred))
        rmse = safe_round(np.sqrt(mse))
        mae = safe_round(mean_absolute_error(y, y_pred))
        
        # Statistiques
        try:
            correlation = np.corrcoef(x_values, y_values)[0, 1]
        except:
            correlation = 0
        
        n = len(x_values)
        df_degrees = n - 2
        slope = safe_round(model.coef_[0])
        intercept_val = safe_round(model.intercept_)
        
        # Calcul des erreurs standard
        try:
            y_mean = np.mean(y)
            sse = np.sum((y - y_pred) ** 2)
            slope_std_err = np.sqrt(sse / (df_degrees * np.sum((x_values - np.mean(x_values))**2)))
            t_statistic = slope / slope_std_err if slope_std_err != 0 else 0
            p_value = 2 * (1 - stats.t.cdf(abs(t_statistic), df_degrees)) if df_degrees > 0 else 1
            conf_int = stats.t.interval(0.95, df_degrees, loc=slope, scale=slope_std_err) if df_degrees > 0 else (0, 0)
        except:
            t_statistic = 0
            p_value = 1
            conf_int = (0, 0)
        
        # Graphique
        plt.figure(figsize=(10, 6))
        plt.scatter(X, y, color='blue', alpha=0.7, label='Données')
        plt.plot(X, y_pred, color='red', label='Régression')
        plt.xlabel('Variable indépendante (X)')
        plt.ylabel('Variable dépendante (Y)')
        plt.title('Régression Linéaire Simple')
        plt.legend()
        plt.grid(True)
        
        plot_url = save_plot_to_base64()
        
        results = {
            'equation': f"y = {slope:.4f}x + {intercept_val:.4f}",
            'r2': r2, 
            'mse': mse, 
            'rmse': rmse, 
            'mae': mae,
            'correlation': safe_round(correlation), 
            't_statistic': safe_round(t_statistic),
            'p_value': safe_round(p_value), 
            'confidence_interval': [safe_round(conf_int[0]), safe_round(conf_int[1])],
            'plot_url': plot_url, 
            'x_values': x_values,
            'y_values': y_values, 
            'y_pred': y_pred.tolist(),
            'n_observations': n
        }
        
        return render_template('simple.html', results=results)
        
    except Exception as e:
        flash(f"Erreur: {str(e)}", "error")
        return redirect(url_for('simple_regression'))

# Régression linéaire multiple - CORRIGÉE
@app.route('/multiple_analysis', methods=['POST'])
def multiple_regression_analysis():
    try:
        if 'file' not in request.files:
            flash('Aucun fichier sélectionné', 'error')
            return redirect(url_for('multiple_regression'))
        
        file = request.files['file']
        if file.filename == '':
            flash('Aucun fichier sélectionné', 'error')
            return redirect(url_for('multiple_regression'))
        
        # Lire le fichier selon son format
        if file.filename.endswith('.csv'):
            df = pd.read_csv(file)
        elif file.filename.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(file)
        else:
            flash('Format de fichier non supporté', 'error')
            return redirect(url_for('multiple_regression'))
        
        # Stocker les colonnes disponibles dans la session
        session['dataset_columns'] = df.columns.tolist()
        
        # Vérifier si c'est la première soumission (sans sélection de variables)
        target_var = request.form.get('target_var')
        selected_features = request.form.getlist('features')
        
        if not target_var:
            # Première soumission - afficher les colonnes disponibles
            return render_template('multiple.html', 
                                 available_columns=df.columns.tolist(),
                                 df_preview=df.head(5).to_dict('records'))
        
        if target_var not in df.columns:
            flash("Veuillez sélectionner une variable cible valide", "error")
            return render_template('multiple.html', 
                                 available_columns=df.columns.tolist())
        
        if not selected_features:
            flash("Veuillez sélectionner au moins une variable indépendante", "error")
            return render_template('multiple.html', 
                                 available_columns=df.columns.tolist())
        
        # Préparation des données
        X = df[selected_features].copy()
        y = df[target_var].copy()
        
        # Conversion des variables catégorielles si nécessaire
        preprocessing_info = {'encoded_columns': {}}
        for col in X.columns:
            if X[col].dtype == 'object':
                try:
                    le = LabelEncoder()
                    X[col] = le.fit_transform(X[col].ast(str))
                    preprocessing_info['encoded_columns'][col] = dict(zip(le.classes_, le.transform(le.classes_)))
                except Exception as e:
                    flash(f"Erreur lors de l'encodage de la colonne {col}: {str(e)}", "error")
                    return render_template('multiple.html', available_columns=df.columns.tolist())
        
        # Vérifier que toutes les colonnes sont numériques après encodage
        for col in X.columns:
            if not pd.api.types.is_numeric_dtype(X[col]):
                flash(f"La colonne {col} n'est pas numérique après encodage", "error")
                return render_template('multiple.html', available_columns=df.columns.tolist())
        
        # Gestion des valeurs manquantes
        for col in X.columns:
            if X[col].isnull().sum() > 0:
                # Vérifier que la colonne est numérique
                if pd.api.types.is_numeric_dtype(X[col]):
                    X[col] = X[col].fillna(X[col].mean())
                else:
                    # Si ce n'est pas numérique, essayer de convertir en numérique
                    try:
                        X[col] = pd.to_numeric(X[col], errors='coerce')
                        X[col] = X[col].fillna(X[col].mean())
                    except:
                        flash(f"Impossible de convertir la colonne {col} en valeurs numériques", "error")
                        return render_template('multiple.html', available_columns=df.columns.tolist())
        
        # Vérifier que la variable cible est numérique
        if not pd.api.types.is_numeric_dtype(y):
            try:
                y = pd.to_numeric(y, errors='coerce')
                # Supprimer les valeurs NaN créées par la conversion
                valid_indices = ~y.isnull()
                X = X[valid_indices]
                y = y[valid_indices]
            except:
                flash("La variable cible doit être numérique ou convertible en numérique", "error")
                return render_template('multiple.html', available_columns=df.columns.tolist())
        
        # Vérifier qu'il reste des données après le nettoyage
        if len(X) == 0 or len(y) == 0:
            flash("Aucune donnée valide après le nettoyage", "error")
            return render_template('multiple.html', available_columns=df.columns.tolist())
        
        # Standardisation
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Entraînement du modèle
        model = LinearRegression()
        model.fit(X_scaled, y)
        
        # Prédictions et métriques
        y_pred = model.predict(X_scaled)
        
        # Vérifier que les prédictions sont valides
        if np.any(np.isnan(y_pred)) or np.any(np.isinf(y_pred)):
            y_pred = np.nan_to_num(y_pred, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Métriques avec safe_round
        metrics = {
            'r2': safe_round(r2_score(y, y_pred)),
            'mse': safe_round(mean_squared_error(y, y_pred)),
            'rmse': safe_round(np.sqrt(mean_squared_error(y, y_pred))),
            'mae': safe_round(mean_absolute_error(y, y_pred))
        }
        
        # Coefficients avec noms et safe_round
        coefficients = {}
        for i, col in enumerate(selected_features):
            coefficients[col] = safe_round(model.coef_[i])
        
        # Intercept avec safe_round
        intercept_value = safe_round(model.intercept_)
        
        # Créer l'équation
        equation = f"y = {intercept_value}"
        for col, coef in coefficients.items():
            sign = " + " if coef >= 0 else " - "
            equation += f"{sign}{abs(coef):.4f}×{col}"
        
        # Créer des graphiques
        plots = {}
        
        # Prédictions vs valeurs réelles
        plt.figure(figsize=(10, 6))
        plt.scatter(y, y_pred, alpha=0.7)
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
        plt.xlabel('Valeurs réelles')
        plt.ylabel('Valeurs prédites')
        plt.title('Prédictions vs Valeurs réelles')
        plots['predictions_vs_actual'] = save_plot_to_base64()
        
        # Importance des caractéristiques
        if hasattr(model, 'coef_'):
            importance_data = pd.DataFrame({
                'feature': selected_features,
                'importance': [abs(float(coef)) if not np.isnan(coef) and coef is not None else 0 for coef in model.coef_]
            }).sort_values('importance', ascending=False)
            
            plt.figure(f极 size=(10, 6))
            plt.barh(importance_data['feature'], importance_data['importance'])
            plt.xlabel('Importance (valeur absolue du coefficient)')
            plt.title('Importance des caractéristiques')
            plots['feature_importance'] = save_plot_to_base64()
        
        results = {
            'metrics': metrics,
            'coefficients': coefficients,
            'intercept': intercept_value,
            'equation': equation,
            'features': selected_features,
            'target_var': target_var,
            'n_observations': len(y),
            'plot_urls': plots
        }
        
        return render_template('multiple.html', results=results, available_columns=df.columns.tolist())
        
    except Exception as e:
        flash(f"Erreur lors de l'analyse: {str(e)}", "error")
        return redirect(url_for('multiple_regression'))

# Analyse exploratoire des données
@app.route('/analysis', methods=['POST'])
def exploratory_analysis():
    try:
        if 'file' not in request.files:
            flash('Aucun fichier sélectionné', 'error')
            return redirect(url_for('data_analysis'))
        
        file = request.files['file']
        if file.filename == '':
            flash('Aucun fichier sélectionné', 'error')
            return redirect(url_for('data_analysis'))
        
        # Lire le fichier selon son format
        if file.filename.endswith('.csv'):
            df = pd.read_csv(file)
        elif file.filename.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(file)
        else:
            flash('Format de fichier non supporté', 'error')
            return redirect(url_for('data_analysis'))
        
        # Analyse exploratoire
        analysis = {
            'shape': df.shape,
            'dtypes': df.dtypes.astype(str).to_dict(),
            'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_columns': df.select_dtypes(include=['object']).columns.tolist(),
            'descriptive_stats': df.describe().round(2).to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'missing_total': df.isnull().sum().sum(),
            'duplicated': df.duplicated().sum(),
            'unique_values': df.nunique().to_dict()
        }
        
        # Visualisations
        plots = create_analysis_plots(df)
        analysis['plots'] = plots
        
        return render_template('analysis.html', analysis=analysis)
        
    except Exception as e:
        flash(f"Erreur: {str(e)}", "error")
        return redirect(url_for('data_analysis'))

def create_analysis_plots(df):
    plots = {}
    
    # Matrice de corrélation
    numeric_df = df.select_dtypes(include=[np.number])
    if not numeric_df.empty and len(numeric_df.columns) > 1:
        plt.figure(figsize=(10, 8))
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', center=0, fmt='.2f')
        plt.title('Matrice de corrélation')
        plots['correlation'] = save_plot_to_base64()
    
    # Distributions numériques
    if not numeric_df.empty:
        plt.figure(figsize=(12, 8))
        numeric_df.hist(bins=15, figsize=(12, 8), edgecolor='black')
        plt.suptitle('Distributions des variables numériques')
        plt.tight_layout()
        plots['distributions'] = save_plot_to_base64()
    
    # Diagrammes en boîte
    if not numeric_df.empty:
        plt.figure(figsize=(12, 6))
        numeric_df.boxplot()
        plt.title('Diagrammes en boîte des variables numériques')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plots['boxplots'] = save_plot_to_base64()
    
    return plots

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)