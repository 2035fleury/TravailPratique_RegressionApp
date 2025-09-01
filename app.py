import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import Pipeline
import scipy.stats as stats
import joblib
from io import BytesIO
import base64
from flask import Flask, render_template, request, redirect, url_for, flash, send_file, session
import missingno as msno
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'votre_cle_secrete_ici'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MODEL_FOLDER'] = 'models'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Assurez-vous que les dossiers existent
for folder in [app.config['UPLOAD_FOLDER'], app.config['MODEL_FOLDER']]:
    if not os.path.exists(folder):
        os.makedirs(folder)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload_dataset():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('Aucun fichier sélectionné', 'error')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash('Aucun fichier sélectionné', 'error')
            return redirect(request.url)
        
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
                    'dtypes': df.dtypes.astype(str).to_dict()
                }
                
                flash('Dataset uploadé avec succès!', 'success')
                return render_template('dataset.html', 
                                     data=session['current_dataset'],
                                     df_preview=df.head(10).to_html(classes='table table-striped'))
            
            except Exception as e:
                flash(f"Erreur lors de la lecture du fichier: {str(e)}", "error")
                return redirect(request.url)
        else:
            flash('Type de fichier non autorisé. Veuillez uploader un CSV ou Excel.', 'error')
            return redirect(request.url)
    
    return render_template('upload.html')

@app.route('/analyze', methods=['POST'])
def analyze_uploaded_dataset():
    try:
        if 'current_dataset' not in session:
            flash('Aucun dataset chargé. Veuillez uploader un dataset d\'abord.', 'error')
            return redirect(url_for('upload_dataset'))
        
        data = session['current_dataset']
        filename = data['filename']
        target_var = request.form['target_var']
        test_size = float(request.form['test_size']) / 100.0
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
        
        # Métriques d'évaluation
        metrics = {
            'train': {
                'r2': r2_score(y_train, y_pred_train),
                'mse': mean_squared_error(y_train, y_pred_train),
                'rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
                'mae': mean_absolute_error(y_train, y_pred_train)
            },
            'test': {
                'r2': r2_score(y_test, y_pred_test),
                'mse': mean_squared_error(y_test, y_pred_test),
                'rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
                'mae': mean_absolute_error(y_test, y_pred_test)
            },
            'cv': {
                'mean_r2': cv_scores.mean(),
                'std_r2': cv_scores.std()
            }
        }
        
        # Coefficients du modèle
        coefficients = dict(zip(X.columns, model.coef_))
        intercept = model.intercept_
        
        # Statistiques descriptives
        descriptive_stats = df.describe().to_dict()
        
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
        model_filename = f"model_{filename.split('.')[0]}.joblib"
        model_path = os.path.join(app.config['MODEL_FOLDER'], model_filename)
        joblib.dump(model_data, model_path)
        
        return render_template('results.html', 
                             filename=filename,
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
        'abs_coefficient': abs(coefficients)
    }).sort_values('abs_coefficient', ascending=False)
    
    return importance.to_dict('records')

@app.route('/download-model/<model_filename>')
def download_model(model_filename):
    model_path = os.path.join(app.config['MODEL_FOLDER'], model_filename)
    return send_file(model_path, as_attachment=True)

def read_dataset(filepath):
    if filepath.endswith('.csv'):
        return pd.read_csv(filepath)
    elif filepath.endswith(('.xls', '.xlsx')):
        return pd.read_excel(filepath)
    else:
        raise ValueError("Format de fichier non supporté")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ['csv', 'xls', 'xlsx']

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
            'coefficient': abs(model.coef_)
        }).sort_values('coefficient', ascending=False).head(10)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x='coefficient', y='feature', data=feature_importance)
        plt.title('Top 10 des caractéristiques les plus importantes')
        plt.xlabel('Valeur absolue du coefficient')
        plt.ylabel('Caractéristique')
        plots['feature_importance'] = save_plot_to_base64()
    
    return plots

@app.route('/simple', methods=['GET', 'POST'])
def simple_regression():
    if request.method == 'POST':
        try:
            # Vérifier si un fichier a été uploadé
            if 'file' in request.files and request.files['file'].filename != '':
                file = request.files['file']
                if file and allowed_file(file.filename):
                    df = pd.read_csv(file)
                    x_column = request.form['x_column']
                    y_column = request.form['y_column']
                    
                    if x_column not in df.columns or y_column not in df.columns:
                        flash("Les colonnes spécifiées n'existent pas", "error")
                        return redirect(url_for('simple_regression'))
                    
                    x_values = df[x_column].dropna().values
                    y_values = df[y_column].dropna().values
                    
                    if len(x_values) != len(y_values):
                        min_len = min(len(x_values), len(y_values))
                        x_values = x_values[:min_len]
                        y_values = y_values[:min_len]
                else:
                    flash("Fichier non valide", "error")
                    return redirect(url_for('simple_regression'))
            else:
                # Données manuelles
                x_values = list(map(float, request.form['x_values'].split(',')))
                y_values = list(map(float, request.form['y_values'].split(',')))
                
                if len(x_values) != len(y_values):
                    flash("Les listes X et Y doivent avoir la même longueur", "error")
                    return redirect(url_for('simple_regression'))
            
            # Conversion en array numpy
            X = np.array(x_values).reshape(-1, 1)
            y = np.array(y_values)
            
            # Entraînement du modèle
            model = LinearRegression()
            model.fit(X, y)
            
            # Prédictions
            y_pred = model.predict(X)
            
            # Métriques
            r2 = r2_score(y, y_pred)
            mse = mean_squared_error(y, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y, y_pred)
            
            # Statistiques
            correlation = np.corrcoef(x_values, y_values)[0, 1]
            n = len(x_values)
            df_degrees = n - 2
            slope = model.coef_[0]
            slope_std_err = np.sqrt(mse / np.sum((x_values - np.mean(x_values))**2))
            t_statistic = slope / slope_std_err
            p_value = 2 * (1 - stats.t.cdf(abs(t_statistic), df_degrees))
            conf_int = stats.t.interval(0.95, df_degrees, loc=slope, scale=slope_std_err)
            
            # Graphique
            plt.figure(figsize=(10, 6))
            plt.scatter(X, y, color='blue', alpha=0.7, label='Données')
            plt.plot(X, y_pred, color='red', label='Régression')
            plt.xlabel('Variable indépendante')
            plt.ylabel('Variable dépendante')
            plt.title('Régression Linéaire Simple')
            plt.legend()
            plt.grid(True)
            
            plot_url = save_plot_to_base64()
            
            results = {
                'equation': f"y = {slope:.4f}x + {model.intercept_:.4f}",
                'r2': r2, 'mse': mse, 'rmse': rmse, 'mae': mae,
                'correlation': correlation, 't_statistic': t_statistic,
                'p_value': p_value, 'confidence_interval': conf_int,
                'plot_url': plot_url, 'x_values': x_values,
                'y_values': y_values, 'y_pred': y_pred.tolist()
            }
            
            return render_template('simple.html', results=results)
            
        except Exception as e:
            flash(f"Erreur: {str(e)}", "error")
            return redirect(url_for('simple_regression'))
    
    return render_template('simple.html')



@app.route('/multiple', methods=['GET', 'POST'])
def multiple_regression():
    if request.method == 'POST':
        try:
            if 'file' not in request.files:
                flash('Aucun fichier sélectionné', 'error')
                return redirect(request.url)
            
            file = request.files['file']
            if file.filename == '':
                flash('Aucun fichier sélectionné', 'error')
                return redirect(request.url)
            
            df = pd.read_csv(file)
            target_var = request.form.get('target_var')
            
            if not target_var or target_var not in df.columns:
                flash("Veuillez sélectionner une variable cible valide", "error")
                return redirect(request.url)
            
            # Préparation des données
            X, y, preprocessing_info = prepare_data(df, target_var)
            
            if X.empty:
                flash("Aucune variable indépendante numérique trouvée", "error")
                return redirect(request.url)
            
            # Entraînement du modèle
            model = LinearRegression()
            model.fit(X, y)
            
            # Prédictions et métriques
            y_pred = model.predict(X)
            cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2')
            
            metrics = {
                'r2': r2_score(y, y_pred),
                'mse': mean_squared_error(y, y_pred),
                'rmse': np.sqrt(mean_squared_error(y, y_pred)),
                'mae': mean_absolute_error(y, y_pred),
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
            
            coefficients = dict(zip(X.columns, model.coef_))
            
            results = {
                'metrics': metrics,
                'coefficients': coefficients,
                'intercept': model.intercept_,
                'equation': f"y = {model.intercept_:.4f} + " + 
                           " + ".join([f"{coef:.4f}*{col}" for col, coef in coefficients.items()]),
                'features': X.columns.tolist(),
                'preprocessing_info': preprocessing_info
            }
            
            return render_template('multiple.html', results=results)
            
        except Exception as e:
            flash(f"Erreur: {str(e)}", "error")
            return redirect(request.url)
    
    return render_template('multiple.html')

@app.route('/analysis', methods=['GET', 'POST'])
def analyze_dataset():
    if request.method == 'POST':
        try:
            if 'file' not in request.files:
                flash('Aucun fichier sélectionné', 'error')
                return redirect(request.url)
            
            file = request.files['file']
            if file.filename == '':
                flash('Aucun fichier sélectionné', 'error')
                return redirect(request.url)
            
            df = pd.read_csv(file)
            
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
            return redirect(request.url)
    
    return render_template('analysis.html')

def create_analysis_plots(df):
    plots = {}
    
    # Matrice de corrélation
    numeric_df = df.select_dtypes(include=[np.number])
    if not numeric_df.empty:
        plt.figure(figsize=(10, 8))
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', center=0, fmt='.2f')
        plt.title('Matrice de corrélation')
        plots['correlation'] = save_plot_to_base64()
    
    # Distributions numériques
    if not numeric_df.empty:
        plt.figure(figsize=(12, 8))
        numeric_df.hist(bins=15, layout=(-1, 3), edgecolor='black')
        plt.suptitle('Distributions des variables numériques')
        plt.tight_layout()
        plots['distributions'] = save_plot_to_base64()
    
    return plots

if __name__ == '__main__':
    app.run(debug=True)