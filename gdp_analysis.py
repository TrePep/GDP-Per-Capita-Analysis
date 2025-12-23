#Add bayseian.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from scipy import stats
import os
import warnings
warnings.filterwarnings('ignore') #Needed for clean output

plt.style.use('seaborn-v0_8') 
sns.set_palette("husl")

# ML imports for non-linear regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LassoCV, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from linearmodels.panel import PanelOLS, FirstDifferenceOLS


class GDPLongTermAnalysis:
    def __init__(self, data_folder):
        self.data_folder = data_folder
        self.datasets = {}
        self.merged_data = None
        self.correlation_matrix = None
        self.spearman_correlation_matrix = None
        self.gdp_correlations = None
        self.gdp_spearman_correlations = None
        # Random Forest artifacts
        self.rf_model = None
        self.rf_features = None
        self.rf_metrics = None
        self.rf_importances = None
        self._rf_y_test = None
        self._rf_y_pred = None
        self._rf_X_test = None
        self._rf_X_train = None
        # Importance artifacts
        self.rf_permutation_importance = None
        self.lasso_importance = None
        # Matching artifacts
        self.match_results = {}
        # Governance (WGI) and Fixed-Effects artifacts
        self.wgi_wide = None
        self.fe_results = None
        self.fe_features = None
        # First-Difference artifacts
        self.fd_results = None
        self.fd_features = None
        # Lagged Fixed-Effects artifacts
        self.lag_fe_results = None
        self.lag_fe_features = None
        # Plot directory
        self.plot_dir = None

    def _ensure_plot_dir(self):
        """Create and cache the plots directory inside the Data folder."""
        if self.plot_dir is None:
            plot_dir = os.path.join(self.data_folder, "plots")
            try:
                os.makedirs(plot_dir, exist_ok=True)
            except Exception:
                # Fallback: current working directory plots folder
                plot_dir = os.path.join(os.getcwd(), "plots")
                os.makedirs(plot_dir, exist_ok=True)
            self.plot_dir = plot_dir
        return self.plot_dir
        
    def loadData(self):
        print("Loading datasets (1960-2024)...")
        
        files = { #Define the files
            'GDP': 'GDP.csv',
            'Population': 'Population.csv',
            'Life_Expectancy': 'life-expectancy.csv',
            'Education': 'average-years-of-schooling.csv',
            'Energy': 'EneryConsumptionPerCapita.csv',
            'Expenditure': 'Expenditure.csv',
            'Exports': 'Exports.csv',
            'Imports': 'Imports.csv',
            'Poverty': 'Poverty.csv'
        }
        
        for name, filename in files.items(): #Load each file
            try:
                filepath = f"{self.data_folder}\\{filename}"
                df = pd.read_csv(filepath)
                self.datasets[name] = df
                print(f"Loaded {name}: {df.shape}")
            except FileNotFoundError:
                print(f"Could not find {filename}")
            except Exception as e:
                print(f"Error loading {filename}: {e}")
        # Try to load WGI_long.csv (governance) if present and pivot to wide by indicator
        try:
            wgi_path = f"{self.data_folder}\\WGI_long.csv"
            wgi = pd.read_csv(wgi_path)
            if all(col in wgi.columns for col in ['Country', 'Year', 'Indicator', 'Estimate']):
                # Keep only the six core indicators if present
                core = ['cc', 'ge', 'rl', 'rq', 'pv', 'va']
                wgi = wgi[wgi['Indicator'].isin(core)] if 'Indicator' in wgi.columns else wgi
                wgi_pivot = (
                    wgi
                    .dropna(subset=['Country', 'Year', 'Indicator'])
                    .pivot_table(index=['Country', 'Year'], columns='Indicator', values='Estimate', aggfunc='mean')
                    .reset_index()
                )
                # Ensure Year is int
                wgi_pivot['Year'] = pd.to_numeric(wgi_pivot['Year'], errors='coerce').astype('Int64')
                self.wgi_wide = wgi_pivot
                print(f"Loaded WGI_long.csv and pivoted to wide: {self.wgi_wide.shape}")
            else:
                print("WGI_long.csv found but missing required columns; skipping governance merge.")
        except FileNotFoundError:
            print("WGI_long.csv not found (governance indicators optional).")
        except Exception as e:
            print(f"Error loading WGI_long.csv: {e}")
        
        print(f"\nSuccessfully loaded {len(self.datasets)} datasets")
        
    def prepareData(self, start_year=1960, end_year=2024):
        print(f"\nPreparing data ({start_year}-{end_year})...")
        
        year_cols = [str(year) for year in range(start_year, end_year + 1)] #Select year columns for the analysis period
        available_years = []
        
        #Check which years are available across datasets
        allPossibleYears = set()
        for df in self.datasets.values():
            year_columns = [col for col in df.columns if col.isdigit() and int(col) >= start_year and int(col) <= end_year]
            allPossibleYears.update(year_columns)
        
        available_years = sorted([year for year in allPossibleYears]) #Sort the years
        print(f"Available years for analysis: {len(available_years)} years ({available_years[0] if available_years else 'None'}-{available_years[-1] if available_years else 'None'})")
        
        merged_list = []
        
        for country_idx in range(len(self.datasets['GDP'])): #Iterate through each country in the GDP dataset
            country = self.datasets['GDP'].iloc[country_idx]['Country']
            
            for year in available_years: #Iterate through each available year
                row_data = {'Country': country, 'Year': int(year)} #Initialize row data
                
                for var_name, df in self.datasets.items(): #Iterate through each dataset
                    country_row = df[df['Country'] == country] #Match the country in this dataset
                    if not country_row.empty and year in df.columns:
                        value = country_row.iloc[0][year] #Get the value for this year
                        try:
                            value = pd.to_numeric(value, errors='coerce')
                            row_data[var_name] = value
                        except:
                            row_data[var_name] = np.nan
                    else:
                        row_data[var_name] = np.nan
                
                merged_list.append(row_data)
        
        self.merged_data = pd.DataFrame(merged_list) #Create the merged DataFrame
        
        self.merged_data = self.merged_data.dropna(subset=['GDP', 'Population']) #Remove rows where GDP or Population is missing (needed for GDP per capita calculation)
        
        self.merged_data['GDP_per_capita'] = self.merged_data['GDP'] / self.merged_data['Population']#Calculate GDP per capita (GDP / Population)
        
        threshold = len(self.datasets) * 0.4  #At least 40% of variables should have data (more lenient for longer timeframe)
        original_count = len(self.merged_data) 
        self.merged_data = self.merged_data.dropna(thresh=threshold) #Drop rows with insufficient data
        dropped_count = original_count - len(self.merged_data)
        
        # Merge governance indicators if available
        if self.wgi_wide is not None and not self.wgi_wide.empty:
            before_cols = set(self.merged_data.columns)
            self.merged_data = self.merged_data.merge(self.wgi_wide, how='left', on=['Country', 'Year'])
            new_cols = [c for c in self.merged_data.columns if c not in before_cols]
            if new_cols:
                print(f"Added governance columns from WGI: {new_cols}")
        
        print(f"Final dataset shape: {self.merged_data.shape}")
        print(f"Countries with data: {self.merged_data['Country'].nunique()}")
        print(f"Years covered: {self.merged_data['Year'].min()}-{self.merged_data['Year'].max()}")
        print(f"Dropped {dropped_count} rows due to insufficient data")
        
    def descriptiveStatistics(self):
        print("\n" + "="*60)
        print("DESCRIPTIVE STATISTICS (1960-2024)")
        print("="*60)
        
        numeric_cols = self.merged_data.select_dtypes(include=[np.number]).columns #Select numeric columns (excluding Country and Year)
        numeric_cols = [col for col in numeric_cols if col not in ['Year']]
        
        desc_stats = self.merged_data[numeric_cols].describe() #Calculate descriptive statistics
        print("\nBasic Statistics:")
        print(desc_stats.round(2))
        
        additional_stats = pd.DataFrame({ #Calculate additional statistics
            'Variance': self.merged_data[numeric_cols].var(),
            'Skewness': self.merged_data[numeric_cols].skew(),
            'Missing_Count': self.merged_data[numeric_cols].isnull().sum(),
            'Missing_Percent': (self.merged_data[numeric_cols].isnull().sum() / len(self.merged_data) * 100).round(2)
        })
        
        print("\nAdditional Statistics:")
        print(additional_stats)
        
        self.analyzeTrends() #Analyze trends for each variable
        
    def analyzeTrends(self):
        print("\n" + "="*60)
        print("TREND ANALYSIS (1960-2024)")
        print("="*60)
        
        numeric_cols = [col for col in self.merged_data.columns if col not in ['Country', 'Year']] #Select numeric columns (excluding Country and Year)
        
        yearly_stats = self.merged_data.groupby('Year')[numeric_cols].mean() #Calculate yearly averages
        
        trends = {} #Calculate trend slopes
        for col in numeric_cols:
            years = yearly_stats.index.values
            values = yearly_stats[col].values
            
            valid_idx = ~np.isnan(values) #Remove NaN values
            if np.sum(valid_idx) > 10:  
                slope, intercept, r_value, p_value, std_err = stats.linregress(years[valid_idx], values[valid_idx]) #Perform linear regression
                trends[col] = {
                    'slope': slope,
                    'r_squared': r_value**2,
                    'p_value': p_value,
                    'trend': 'Increasing' if slope > 0 else 'Decreasing',
                    'significance': 'Significant' if p_value < 0.05 else 'Not Significant'
                }
        
        trend_df = pd.DataFrame(trends).T #Convert trends to DataFrame
        print("\nGDP per Capita Trend Analysis (Global Averages Over Time):") 
        print(trend_df.round(6))
        
        print("\nSIGNIFICANT M TRENDS:")
        significant_trends = trend_df[trend_df['p_value'] < 0.05].sort_values('r_squared', ascending=False) #show significant trends
        for var, row in significant_trends.iterrows():
            direction = "Rising" if row['slope'] > 0 else "Declining"
            print(f"{direction} {var}: R² = {row['r_squared']:.3f}, p < {row['p_value']:.3f}") #Print significant trends
        
    def createCorrelationAnalysis(self):
        print("\n" + "="*60)
        print("LGDP PER CAPITA CORRELATION ANALYSIS")
        print("="*60)
        
        #Select numeric feature columns (exclude Country, Year, GDP, and GDP_per_capita itself)
        numeric_cols = [col for col in self.merged_data.select_dtypes(include=[np.number]).columns 
                       if col not in ['Year', 'GDP', 'GDP_per_capita']] #Exclude non-numeric and GDP columns
        
        #Calculate correlation
        gdp_correlations = {}
        gdp_spearman = {}
        correlation_details = {}
        
        for col in numeric_cols:
            valid_data = self.merged_data[['GDP_per_capita', col]].dropna() #Remove rows with NaN values for this variable
            if len(valid_data) > 50:  
                correlation, p_value = pearsonr(valid_data['GDP_per_capita'], valid_data[col]) #Calculate Pearson correlation
                gdp_correlations[col] = correlation
                # Spearman (rank) correlation
                s_corr, s_p = spearmanr(valid_data['GDP_per_capita'], valid_data[col])
                gdp_spearman[col] = s_corr
                correlation_details[col] = {
                    'correlation': correlation,
                    'p_value': p_value,
                    'n_observations': len(valid_data),
                    'significance': 'Significant' if p_value < 0.05 else 'Not Significant',
                    'spearman_corr': s_corr,
                    'spearman_p': s_p
                }
            else:
                gdp_correlations[col] = np.nan #Not enough data
                gdp_spearman[col] = np.nan
        
        self.gdp_correlations = pd.Series(gdp_correlations).dropna().sort_values(key=abs, ascending=False) #Convert to Series and sort by absolute correlation strength
        self.gdp_spearman_correlations = pd.Series(gdp_spearman).dropna().sort_values(key=abs, ascending=False)
        
        top_factors = self.gdp_correlations.head(6).index.tolist() #Get top 6 correlated factors
        self.correlation_matrix = self.merged_data[['GDP_per_capita'] + top_factors].corr() #Small correlation matrix
        # Spearman small matrix using top Spearman factors
        top_s = self.gdp_spearman_correlations.head(6).index.tolist()
        try:
            self.spearman_correlation_matrix = self.merged_data[['GDP_per_capita'] + top_s].corr(method='spearman')
        except Exception:
            self.spearman_correlation_matrix = None
        
        return self.gdp_correlations

    def plotSpearmanCorrelations(self):
        if self.gdp_spearman_correlations is None or self.gdp_spearman_correlations.empty:
            return
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
        # Bar chart of Spearman correlations
        sp_vals = self.gdp_spearman_correlations
        colors = ["#369acc" if x >= 0 else "#d3181b" for x in sp_vals.values]
        bars = ax1.bar(range(len(sp_vals)), sp_vals.values, color=colors)
        ax1.set_xticks(range(len(sp_vals)))
        ax1.set_xticklabels(sp_vals.index, rotation=45, ha='right')
        ax1.axhline(0, color='black', linewidth=0.8)
        ax1.set_ylabel('Spearman correlation with GDP per Capita')
        ax1.set_title('Monotonic Association (Spearman rank) with GDP per Capita', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        for bar, corr in zip(bars, sp_vals.values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + (0.01 if height >= 0 else -0.03),
                     f'{corr:.3f}', ha='center', va='bottom' if height >= 0 else 'top', fontsize=9)
        # Heatmap of Spearman for top 6 by Spearman
        if self.spearman_correlation_matrix is not None:
            sns.heatmap(self.spearman_correlation_matrix, annot=True, cmap='RdBu_r', center=0, fmt='.2f', ax=ax2, cbar_kws={"shrink": .8})
            ax2.set_title('Spearman Correlation Matrix (Top Rank Factors)', fontsize=14, fontweight='bold')
        else:
            ax2.axis('off')
        plt.suptitle('Spearman Rank Correlation Analysis (1960-2024)', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plot_dir = self._ensure_plot_dir()
        fig.savefig(os.path.join(plot_dir, 'spearman_correlations_and_heatmap.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
    def createVisualizations(self):
        print("\n" + "="*60)
        print("CREATING VISUALIZATIONS")
        print("="*60)
        
        plt.rcParams['figure.figsize'] = (15, 10) #Set up the plotting parameters
        # Ensure plot directory exists
        self._ensure_plot_dir()
        
        self.plotCorrelationHeatmap() #Heatmap and bar chart (Pearson)
        self.plotSpearmanCorrelations() #Bar + heatmap (Spearman)
        self.plotGdpScatterPlots() #Scatter plots
        self.plotTimeSeries() #Time series plots
        self.plotDistributions() #Distribution plots
        
        print("All visualizations created successfully!")
    
    # --- Random Forest Regression additions ---
    def runRandomForestRegression(self, test_size=0.2, random_state=42, n_estimators=300, max_depth=None, cv_folds=3, cv_max_samples=5000):
        print("\n" + "="*60)
        print("RANDOM FOREST REGRESSION: Predict GDP per Capita")
        print("="*60)
        
        if self.merged_data is None or len(self.merged_data) == 0:
            print("Data not prepared. Call prepareData() first.")
            return None
        
        # Target and feature selection
        target = 'GDP_per_capita'
        # Exclude direct determinants to avoid leakage and trivial predictions
        exclude_cols = {'Country', 'Year', 'GDP', 'Population', target}
        numeric_cols = self.merged_data.select_dtypes(include=[np.number]).columns
        features = [c for c in numeric_cols if c not in exclude_cols]
        
        df = self.merged_data.dropna(subset=[target]).copy()
        if len(df) < 200:
            print(f"Warning: Limited samples after filtering target (n={len(df)}). Results may be unstable.")
        
        X = df[features]
        y = df[target]
        
        # Pipeline: impute missing values -> RandomForest
        model = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('rf', RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
                n_jobs=-1,
                oob_score=False
            ))
        ])
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        # Cross-validated RMSE for stability (subsample for speed if dataset is large)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if len(X) > cv_max_samples:
                sample_idx = np.random.RandomState(random_state).choice(len(X), size=cv_max_samples, replace=False)
                X_cv = X.iloc[sample_idx]
                y_cv = y.iloc[sample_idx]
            else:
                X_cv, y_cv = X, y
            cv_neg_mse = cross_val_score(model, X_cv, y_cv, cv=cv_folds, scoring='neg_mean_squared_error', n_jobs=-1)
        cv_rmse = np.sqrt(-cv_neg_mse).mean()
        
        # Store artifacts
        self.rf_model = model
        self.rf_features = features
        # Extract feature importances from trained RF inside the pipeline
        rf_step = model.named_steps['rf']
        self.rf_importances = pd.Series(rf_step.feature_importances_, index=features).sort_values(ascending=False)
        self.rf_metrics = {"R2": r2, "MAE": mae, "RMSE": rmse, "CV_RMSE_5fold": cv_rmse, "n_features": len(features), "n_samples": len(df)}
        self._rf_y_test = y_test
        self._rf_y_pred = y_pred
        self._rf_X_test = X_test
        self._rf_X_train = X_train
        
        print(f"Model trained on {len(df)} samples, {len(features)} features")
        print("Performance on hold-out test set:")
        print(f"  R2:   {r2:.3f}")
        print(f"  MAE:  {mae:,.2f}")
        print(f"  RMSE: {rmse:,.2f}")
        print(f"  5-fold CV RMSE (mean): {cv_rmse:,.2f}")
        
        # Plot results
        self.plotRandomForestResults()
        
        return self.rf_metrics
    
    def plotRandomForestResults(self, top_k_importances=15):
        if self._rf_y_test is None or self._rf_y_pred is None or self.rf_importances is None:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        
        # Predicted vs Actual
        ax = axes[0]
        ax.scatter(self._rf_y_test, self._rf_y_pred, alpha=0.35, s=20, color="#369acc")
        min_val = min(self._rf_y_test.min(), self._rf_y_pred.min())
        max_val = max(self._rf_y_test.max(), self._rf_y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ideal')
        ax.set_title('Random Forest: Predicted vs Actual (GDP per Capita)', fontsize=13, fontweight='bold')
        ax.set_xlabel('Actual GDP per Capita (US$)')
        ax.set_ylabel('Predicted GDP per Capita (US$)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.ticklabel_format(style='plain', axis='both')
        
        # Feature Importances
        ax2 = axes[1]
        importances_to_plot = self.rf_importances.head(top_k_importances)[::-1]
        ax2.barh(importances_to_plot.index, importances_to_plot.values, color='mediumseagreen')
        ax2.set_title(f'Top {len(importances_to_plot)} Feature Importances (Random Forest)', fontsize=13, fontweight='bold')
        ax2.set_xlabel('Importance (Gini-based)')
        ax2.grid(True, axis='x', alpha=0.3)
        
        plt.suptitle('Random Forest Regression for GDP per Capita (Non-linear Patterns)', fontsize=15, fontweight='bold')
        plt.tight_layout()
        # Save figure
        plot_dir = self._ensure_plot_dir()
        fig.savefig(os.path.join(plot_dir, 'rf_pred_vs_actual_and_importances.png'), dpi=300, bbox_inches='tight')
        plt.show()

    # Permutation importance
    def computePermutationImportance(self, n_repeats=10, random_state=42):
        if self.rf_model is None or self._rf_X_test is None or self._rf_y_test is None:
            print("Random Forest not trained or test split not available.")
            return None
        print("\nComputing permutation importance on RF test set...")
        result = permutation_importance(
            self.rf_model, self._rf_X_test, self._rf_y_test,
            n_repeats=n_repeats, random_state=random_state, n_jobs=-1
        )
        perm_series = pd.Series(result.importances_mean, index=self.rf_features).sort_values(ascending=False)
        self.rf_permutation_importance = perm_series
        print("Top permutation importances (mean drop in score):")
        print(perm_series.head(10).round(5))
        return perm_series

    # LASSO for sparse linear importance
    def runLassoImportance(self, cv=5, random_state=42):
        print("\nRunning LASSO for sparse linear importance...")
        target = 'GDP_per_capita'
        exclude_cols = {'Country', 'Year', 'GDP', 'Population', target}
        numeric_cols = self.merged_data.select_dtypes(include=[np.number]).columns
        features = [c for c in numeric_cols if c not in exclude_cols]
        df = self.merged_data.dropna(subset=[target]).copy()
        X = df[features]
        y = df[target]

        pipe = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler(with_mean=True, with_std=True)),
            ('lasso', LassoCV(cv=cv, random_state=random_state, n_jobs=-1))
        ])
        pipe.fit(X, y)
        coef = pipe.named_steps['lasso'].coef_
        coef_series = pd.Series(coef, index=features)
        nonzero = coef_series[coef_series != 0].sort_values(key=lambda s: np.abs(s), ascending=False)
        self.lasso_importance = nonzero
        print("Top LASSO coefficients (|magnitude|):")
        print(nonzero.head(10).round(5))
        return nonzero

    # Causal Matching Analysis
    def matchCountriesOnFactor(self, factor, high_quantile=0.7, low_quantile=0.3, caliper=0.05, within_year=True):
        print("\n" + "="*60)
        print(f"MATCHING ANALYSIS for factor: {factor}")
        print("="*60)
        target = 'GDP_per_capita'
        if factor not in self.merged_data.columns:
            print(f"Factor '{factor}' not found.")
            return None
        df = self.merged_data.dropna(subset=[target, factor]).copy()
        if within_year:
            # Ensure enough years
            years = sorted(df['Year'].unique())
        else:
            years = [None]

        # Define covariates excluding direct leakage and the target factor itself
        exclude = {'Country', 'Year', 'GDP', 'Population', target, factor}
        covariates = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]
        if len(covariates) == 0:
            print("No covariates available for matching.")
            return None

        matched_diffs = []
        used_pairs = 0

        for yr in years:
            if yr is not None:
                sub = df[df['Year'] == yr].copy()
                if len(sub) < 50:
                    continue
                high_thr = sub[factor].quantile(high_quantile)
                low_thr = sub[factor].quantile(low_quantile)
            else:
                sub = df.copy()
                high_thr = sub[factor].quantile(high_quantile)
                low_thr = sub[factor].quantile(low_quantile)

            treated = sub[sub[factor] >= high_thr].copy()
            control = sub[sub[factor] <= low_thr].copy()
            if len(treated) == 0 or len(control) == 0:
                continue

            imp = SimpleImputer(strategy='median')
            X_t = imp.fit_transform(treated[covariates])

            imp_full = SimpleImputer(strategy='median').fit(sub[covariates])
            X_t = imp_full.transform(treated[covariates])
            X_c = imp_full.transform(control[covariates])

            X_all = np.vstack([X_t, X_c])
            z = np.hstack([np.ones(len(X_t)), np.zeros(len(X_c))])
            try:
                lr = LogisticRegression(max_iter=200, solver='lbfgs')
                lr.fit(X_all, z)
                ps_t = lr.predict_proba(X_t)[:, 1]
                ps_c = lr.predict_proba(X_c)[:, 1]
            except Exception:
                scaler = StandardScaler().fit(X_all)
                X_t_scaled = scaler.transform(X_t)
                X_c_scaled = scaler.transform(X_c)
                ps_t = np.zeros(len(X_t))
                ps_c = np.zeros(len(X_c))

            #nearest neighbor matching with caliper
            matched_control_flags = np.zeros(len(control), dtype=bool)
            if 'ps_t' in locals() and 'ps_c' in locals() and ps_c is not None:
                order = np.argsort(ps_c)
                ps_c_sorted = ps_c[order]
                for i in range(len(treated)):
                    p = ps_t[i]
                    pos = np.searchsorted(ps_c_sorted, p)
                    candidates = []
                    if pos < len(ps_c_sorted):
                        candidates.append((abs(ps_c_sorted[pos] - p), pos))
                    if pos > 0:
                        candidates.append((abs(ps_c_sorted[pos-1] - p), pos-1))
                    candidates.sort(key=lambda x: x[0])
                    chosen = None
                    for dist, sorted_idx in candidates:
                        if dist <= caliper:
                            orig_idx = order[sorted_idx]
                            if not matched_control_flags[orig_idx]:
                                chosen = orig_idx
                                break
                    if chosen is None:
                        continue
                    matched_control_flags[chosen] = True
                    y_t = treated.iloc[i][target]
                    y_c = control.iloc[chosen][target]
                    matched_diffs.append(y_t - y_c)
                    used_pairs += 1
            else:
                from numpy.linalg import norm
                for i in range(len(treated)):
                    dists = norm(X_c_scaled - X_t_scaled[i], axis=1)
                    order = np.argsort(dists)
                    chosen = None
                    for idx in order[:5]: 
                        if not matched_control_flags[idx] and dists[idx] <= 1.0:
                            chosen = idx
                            break
                    if chosen is None:
                        continue
                    matched_control_flags[chosen] = True
                    y_t = treated.iloc[i][target]
                    y_c = control.iloc[chosen][target]
                    matched_diffs.append(y_t - y_c)
                    used_pairs += 1

        if used_pairs == 0:
            print("No matched pairs found under current settings (try relaxing caliper or quantiles).")
            return None

        diffs = np.array(matched_diffs)
        att = diffs.mean()
        se = diffs.std(ddof=1) / np.sqrt(len(diffs)) if len(diffs) > 1 else np.nan
        ci_low, ci_high = att - 1.96*se, att + 1.96*se if not np.isnan(se) else (np.nan, np.nan)
        result = {
            'factor': factor,
            'ATT_high_vs_low': att,
            '95%_CI': (ci_low, ci_high),
            'n_pairs': used_pairs,
            'high_quantile': high_quantile,
            'low_quantile': low_quantile,
            'caliper': caliper,
            'within_year': within_year
        }
        self.match_results[factor] = result
        print(f"ATT (High {factor} vs Low): {att:,.2f} USD per capita (n_pairs={used_pairs})")
        if not np.isnan(se):
            print(f"Approx. 95% CI: [{ci_low:,.2f}, {ci_high:,.2f}]")
        return result

    def runCausalMatchingForTopFactors(self, top_k=3, **kwargs):
        if self.gdp_correlations is None or len(self.gdp_correlations) == 0:
            print("Correlations not computed; run createCorrelationAnalysis() first.")
            return {}
        top = [f for f in self.gdp_correlations.index if f not in ['GDP','Population']][:top_k]
        summary = {}
        for f in top:
            res = self.matchCountriesOnFactor(f, **kwargs)
            if res is not None:
                summary[f] = res
        print("\nMatching summary (top factors):")
        for k, v in summary.items():
            print(f"- {k}: ATT={v['ATT_high_vs_low']:,.2f}, pairs={v['n_pairs']}")
        return summary

    # Consolidate feature importances
    def consolidateImportances(self, top_n=12, make_plot=True):
        print("\nConsolidating feature rankings across methods...")
        frames = []
        colnames = []
        if isinstance(self.rf_importances, pd.Series) and not self.rf_importances.empty:
            frames.append(self.rf_importances.rename('RF_Gini'))
            colnames.append('RF_Gini')
        if isinstance(self.rf_permutation_importance, pd.Series) and not self.rf_permutation_importance.empty:
            frames.append(self.rf_permutation_importance.rename('RF_Permutation'))
            colnames.append('RF_Permutation')
        if isinstance(self.lasso_importance, pd.Series) and not self.lasso_importance.empty:
            frames.append(self.lasso_importance.abs().rename('LASSO_AbsCoef'))
            colnames.append('LASSO_AbsCoef')
        if isinstance(self.match_results, dict) and len(self.match_results) > 0:
            att_series = pd.Series({k: abs(v.get('ATT_high_vs_low', np.nan)) for k, v in self.match_results.items()})
            att_series = att_series.dropna()
            if not att_series.empty:
                frames.append(att_series.rename('Matching_ATT_abs'))
                colnames.append('Matching_ATT_abs')

        if not frames:
            print("No importance artifacts available to consolidate.")
            return None

        combined = pd.concat(frames, axis=1)
        # Lower rank = more important
        rank_df = combined.rank(ascending=False, method='average')
        combined['ConsensusRank'] = rank_df.mean(axis=1)
        scores = []
        for col in combined.columns:
            if col == 'ConsensusRank':
                continue
            r = rank_df[col]
            n = r.count()
            if n <= 1:
                col_score = r * 0.0
            else:
                col_score = 1 - (r - 1) / (n - 1)
            scores.append(col_score)
        if scores:
            score_df = pd.concat(scores, axis=1)
            combined['ConsensusScore'] = score_df.mean(axis=1)
        else:
            combined['ConsensusScore'] = np.nan

        combined_sorted = combined.sort_values(['ConsensusRank', 'ConsensusScore'], ascending=[True, False])
        self.consensus_importance = combined_sorted

        print("Top features by consensus:")
        print(combined_sorted.head(top_n).round(4))

        if make_plot:
            self.plotConsolidatedImportances(top_n=top_n)
        return combined_sorted

    def plotConsolidatedImportances(self, top_n=12):
        if not hasattr(self, 'consensus_importance') or self.consensus_importance is None:
            return
        table = self.consensus_importance.head(top_n)
        if 'ConsensusScore' in table.columns and table['ConsensusScore'].notna().any():
            bar_vals = table['ConsensusScore']
            xlabel = 'Consensus Score (0-1, higher is better)'
        else:
            bar_vals = -table['ConsensusRank']
            xlabel = 'Inverse Consensus Rank (higher is better)'

        fig, ax = plt.subplots(figsize=(12, 7))
        bar_vals = bar_vals.iloc[::-1]
        ax.barh(bar_vals.index, bar_vals.values, color='#6a8caf')
        ax.set_xlabel(xlabel)
        ax.set_title('Consolidated Feature Importance Ranking')
        ax.grid(True, axis='x', alpha=0.3)
        plt.tight_layout()
        plot_dir = self._ensure_plot_dir()
        fig.savefig(os.path.join(plot_dir, 'consolidated_feature_importances.png'), dpi=300, bbox_inches='tight') #Save
        plt.show()
        
    def plotCorrelationHeatmap(self):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
        
        colors = ["#369acc" if x >= 0 else "#d3181b" for x in self.gdp_correlations.values]
        bars = ax1.bar(range(len(self.gdp_correlations)), self.gdp_correlations.values, color=colors)
        ax1.set_xticks(range(len(self.gdp_correlations)))
        ax1.set_xticklabels(self.gdp_correlations.index, rotation=45, ha='right')
        ax1.axhline(0, color='black', linewidth=0.8)
        ax1.set_ylabel('Correlation with GDP per Capita')
        ax1.set_title('How Each Factor Correlates with GDP per Capita (1960-2024)', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        for bar, corr in zip(bars, self.gdp_correlations.values): 
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + (0.01 if height >= 0 else -0.03),
                    f'{corr:.3f}', ha='center', va='bottom' if height >= 0 else 'top', fontsize=10)
        
        sns.heatmap(self.correlation_matrix, 
                   annot=True, 
                   cmap='RdBu_r', 
                   center=0,
                   fmt='.2f',
                   ax=ax2,
                   cbar_kws={"shrink": .8})
        ax2.set_title('GDP per Capita and Top Factors Correlation Matrix', fontsize=14, fontweight='bold')
        
        plt.suptitle('GDP per Capita Correlation Analysis (1960-2024)', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plot_dir = self._ensure_plot_dir()
        fig.savefig(os.path.join(plot_dir, 'correlations_and_heatmap.png'), dpi=300, bbox_inches='tight')
        plt.show()

    def plotGdpScatterPlots(self):
        top_factors = self.gdp_correlations.head(6).index.tolist()  
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, factor in enumerate(top_factors): 
            ax = axes[i]
            
            data_clean = self.merged_data.dropna(subset=['GDP_per_capita', factor])
            
            if len(data_clean) > 50:  
                ax.scatter(data_clean[factor], data_clean['GDP_per_capita'], alpha=0.4, s=20) 
                
                z = np.polyfit(data_clean[factor], data_clean['GDP_per_capita'], 1) 
                p = np.poly1d(z)
                ax.plot(data_clean[factor], p(data_clean[factor]), "r--", alpha=0.8, linewidth=2)
                
                ax.set_xlabel(factor, fontsize=12)
                ax.set_ylabel('GDP per Capita (US$)', fontsize=12)
                corr_val = self.gdp_correlations[factor]
                ax.set_title(f'{factor} vs GDP per Capita\n(r = {corr_val:.3f}, 1960-2024)', fontsize=12, fontweight='bold')
                
                ax.ticklabel_format(style='plain', axis='y')
                

                ax.grid(True, alpha=0.3)
        
        plt.suptitle(' GDP per Capita vs Key Economic Factors (1960-2024)', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plot_dir = self._ensure_plot_dir()
        fig.savefig(os.path.join(plot_dir, 'scatter_top_factors.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
    def plotTimeSeries(self):
        preferred_countries = ['United States', 'China', 'India', 'Germany', 'Brazil', 'Japan', 'United Kingdom', 'France', 'Italy', 'Canada']  # Preferred countries
        available_countries = self.merged_data['Country'].unique()
        selected_countries = [c for c in preferred_countries if c in available_countries]
        if len(selected_countries) < 5:
            countries_data = self.merged_data.groupby('Country')['GDP_per_capita'].count().sort_values(ascending=False)
            additional = [c for c in countries_data.index if c not in selected_countries]
            selected_countries.extend(additional[:5 - len(selected_countries)])
        selected_countries = selected_countries[:6]

        fig = plt.figure(figsize=(15, 10))

        # GDP per Capita
        plt.subplot(2, 2, 1)
        for country in selected_countries:
            country_data = self.merged_data[self.merged_data['Country'] == country].sort_values('Year')
            if len(country_data) > 10:
                plt.plot(country_data['Year'], country_data['GDP_per_capita'], marker='o', label=country, linewidth=2, markersize=3)
        plt.title('GDP per Capita Trends (1960-2024)', fontsize=14, fontweight='bold')
        plt.xlabel('Year'); plt.ylabel('GDP per Capita (US$)')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left'); plt.ticklabel_format(style='plain', axis='y'); plt.grid(True, alpha=0.3)

        # Life Expectancy
        plt.subplot(2, 2, 2)
        for country in selected_countries:
            country_data = self.merged_data[self.merged_data['Country'] == country].sort_values('Year')
            if len(country_data) > 10 and 'Life_Expectancy' in country_data.columns:
                valid = country_data.dropna(subset=['Life_Expectancy'])
                if len(valid) > 5:
                    plt.plot(valid['Year'], valid['Life_Expectancy'], marker='o', label=country, linewidth=2, markersize=3)
        plt.title('Life Expectancy Trends Over Time (1960-2024)', fontsize=14, fontweight='bold')
        plt.xlabel('Year'); plt.ylabel('Life Expectancy (Years)'); plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left'); plt.grid(True, alpha=0.3)

        # Education
        plt.subplot(2, 2, 3)
        for country in selected_countries:
            country_data = self.merged_data[self.merged_data['Country'] == country].sort_values('Year')
            if len(country_data) > 10 and 'Education' in country_data.columns:
                valid = country_data.dropna(subset=['Education'])
                if len(valid) > 5:
                    plt.plot(valid['Year'], valid['Education'], marker='o', label=country, linewidth=2, markersize=3)
        plt.title('Education (Years of Schooling) Trends', fontsize=14, fontweight='bold')
        plt.xlabel('Year'); plt.ylabel('Average Years of Schooling'); plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left'); plt.grid(True, alpha=0.3)

        # Energy
        plt.subplot(2, 2, 4)
        for country in selected_countries:
            country_data = self.merged_data[self.merged_data['Country'] == country].sort_values('Year')
            if len(country_data) > 10 and 'Energy' in country_data.columns:
                valid = country_data.dropna(subset=['Energy'])
                if len(valid) > 5:
                    plt.plot(valid['Year'], valid['Energy'], marker='o', label=country, linewidth=2, markersize=3)
        plt.title('Energy Consumption Per Capita Trends', fontsize=14, fontweight='bold')
        plt.xlabel('Year'); plt.ylabel('Energy Consumption (kWh/person)'); plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left'); plt.grid(True, alpha=0.3)

        plt.suptitle('Time Series Analysis (1960-2024) - Selected Countries: ' + ", ".join(selected_countries), fontsize=16, fontweight='bold')
        plt.tight_layout()
        plot_dir = self._ensure_plot_dir()
        fig.savefig(os.path.join(plot_dir, 'time_series_selected_countries.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
    def plotDistributions(self):
        fig, axes = plt.subplots(2, 3, figsize=(18, 12)) #Distribution plots for key variables
        axes = axes.flatten()
        
        key_vars = ['GDP_per_capita', 'Life_Expectancy', 'Education', 'Energy', 'Population', 'Exports']
        
        for i, var in enumerate(key_vars):
            if var in self.merged_data.columns:
                ax = axes[i]
                
                data = self.merged_data[var].dropna()
                Q1 = data.quantile(0.25)
                Q3 = data.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                data_filtered = data[(data >= lower_bound) & (data <= upper_bound)]
                
                ax.hist(data_filtered, bins=30, alpha=0.7, color='lightcoral', edgecolor='black') #Histogram
                ax.set_title(f'Distribution of {var} (1960-2024)', fontsize=12, fontweight='bold')
                ax.set_xlabel(var)
                ax.set_ylabel('Frequency')
                ax.grid(True, alpha=0.3)
                
                mean_val = data_filtered.mean()
                std_val = data_filtered.std()
                ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2e}')
                ax.legend()
        
        plt.suptitle('Distribution Analysis of Key Variables (1960-2024)', fontsize=16, fontweight='bold')
        plt.tight_layout()
        # Save figure
        plot_dir = self._ensure_plot_dir()
        fig.savefig(os.path.join(plot_dir, 'distributions_key_variables.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
    def generateInsights(self):
        print("\n" + "="*60)
        print("KEY INSIGHTS - GDP PER CAPITA CORRELATIONS (1960-2024)")
        print("="*60)
        
        print("\nTOP FACTORS CORRELATING WITH GDP PER CAPITA:")
        print("-" * 60)
        for i, (factor, corr) in enumerate(self.gdp_correlations.head(5).items(), 1):
            strength = "Very Strong" if abs(corr) > 0.8 else "Strong" if abs(corr) > 0.6 else "Moderate" if abs(corr) > 0.4 else "Weak"
            direction = "Positive" if corr > 0 else "Negative"
            print(f"{i}. {factor}")
            print(f"   Correlation: {corr:.3f} ({strength} {direction})")
            if abs(corr) > 0.7:
                print(f"    This is a STRONG predictor of GDP per capita!")
            elif abs(corr) > 0.5:
                print(f"    This is a MODERATE predictor of GDP per capita")
            print()
        
        print("   LECONOMIC INTERPRETATION:")
        print("-" * 60)
        
        strongest_positive = self.gdp_correlations[self.gdp_correlations > 0].iloc[0] if len(self.gdp_correlations[self.gdp_correlations > 0]) > 0 else None #Most positive correlation
        strongest_negative = self.gdp_correlations[self.gdp_correlations < 0].iloc[-1] if len(self.gdp_correlations[self.gdp_correlations < 0]) > 0 else None #Most negative correlation
        
        if strongest_positive is not None:
            factor_name = strongest_positive.name if hasattr(strongest_positive, 'name') else self.gdp_correlations[self.gdp_correlations > 0].index[0]
            corr_value = strongest_positive if isinstance(strongest_positive, (int, float)) else self.gdp_correlations[factor_name]
            print(f"   Strongest positive driver: {factor_name} (r = {corr_value:.3f})")
            print(f"   Over 60+ years, higher {factor_name} strongly associates with higher GDP per capita")
            print()
        
        if strongest_negative is not None:
            factor_name = strongest_negative.name if hasattr(strongest_negative, 'name') else self.gdp_correlations[self.gdp_correlations < 0].index[-1]
            corr_value = strongest_negative if isinstance(strongest_negative, (int, float)) else self.gdp_correlations[factor_name]
            print(f"  Strongest  negative factor: {factor_name} (r = {corr_value:.3f})")
            print(f"   Over 60+ years, higher {factor_name} associates with lower GDP per capita")
            print()
        
        top_3_positive = self.gdp_correlations[self.gdp_correlations > 0].head(3)
        
        #Data quality 
        print("  DATA QUALITY SUMMARY:")
        print("-" * 60)
        missing_pct = (self.merged_data.isnull().sum() / len(self.merged_data) * 100).sort_values(ascending=False)
        print(f"• Total observations: {len(self.merged_data):,}")
        print(f"• Countries analyzed: {self.merged_data['Country'].nunique()}")
        print(f"• Years covered: {self.merged_data['Year'].min()}-{self.merged_data['Year'].max()}")
        print(f"• Time span: {self.merged_data['Year'].max() - self.merged_data['Year'].min() + 1} years")
        print(f"• Variable with most missing data: {missing_pct.index[0]} ({missing_pct.iloc[0]:.1f}% missing)")
        
    def runCompleteAnalysis(self, start_year=1960, end_year=2024):
        print("="*80)
        print("COMPREHENSIVE GDP PER CAPITA ANALYSIS (1960-2024)")
        print("="*80)
        
        #Load and prep data
        self.loadData()
        self.prepareData(start_year, end_year)
        
        #Run analyses
        self.descriptiveStatistics()
        gdp_correlations = self.createCorrelationAnalysis()
        self.createVisualizations()
        # Train and evaluate a Random Forest regressor
        self.runRandomForestRegression()
        self.computePermutationImportance()
        self.runLassoImportance()
        # Causal-style matching 
        self.runCausalMatchingForTopFactors(top_k=3, high_quantile=0.7, low_quantile=0.3, caliper=0.05, within_year=True)
        self.consolidateImportances(top_n=12, make_plot=True)
        self.generateInsights()
        # Fixed-Effects Panel Regression
        self.runFixedEffectsPanelRegression(add_year_fe=True)
        # First-Difference 
        self.runFirstDifferenceRegression(add_year_fe=True)
        # Lagged Fixed-Effects (single lag, estimable set): log GDPpc_t ~ X_{t-1}
        self.runLaggedFixedEffects(lags=1, add_year_fe=True) #Not completed

        print("\n" + "="*80)
        print("ANALYSIS COMPLETE!")
        print("="*80)
        try:
            if self.fe_results is not None:
                fe_sig = [f for f in self.fe_features if f in self.fe_results.pvalues.index and self.fe_results.pvalues[f] < 0.05]
                print(f"\n[FE] Significant within-country/year predictors (log GDPpc): {fe_sig if fe_sig else 'None at 5% threshold'}")
            if self.fd_results is not None:
                fd_sig = [f for f in self.fd_features if f in self.fd_results.pvalues.index and self.fd_results.pvalues[f] < 0.05]
                print(f"[FD] Significant change predictors (Δlog GDPpc): {fd_sig if fd_sig else 'None at 5% threshold'}")
            if self.lag_fe_results is not None:
                lag_sig = [f for f in self.lag_fe_features if f in self.lag_fe_results.pvalues.index and self.lag_fe_results.pvalues[f] < 0.05]
                print(f"[Lag FE] Significant predictors using lagged regressors (log GDPpc_t ~ X_(t-1)): {lag_sig if lag_sig else 'None at 5% threshold'}")
        except Exception:
            pass

        return gdp_correlations
    # Fixed Effects panel regression
    def runFixedEffectsPanelRegression(self, features=None, add_year_fe=True, cluster_entity=True):
        print("\n" + "="*60)
        print("FIXED-EFFECTS PANEL REGRESSION (Country and Year FE)")
        print("="*60)
        if self.merged_data is None or len(self.merged_data) == 0:
            print("Data not prepared. Call prepareData() first.")
            return None
        target = 'GDP_per_capita'

        if features is None:
            exclude = {'GDP', 'Population', 'Year', target}
            features = [c for c in self.merged_data.select_dtypes(include=[np.number]).columns if c not in exclude]

        cols_needed = ['Country', 'Year', target] + features
        df = self.merged_data[cols_needed].dropna()
        if df.empty or df['Country'].nunique() < 2:
            print("Insufficient data for panel regression after dropping NAs.")
            return None
        df = df.copy()

        df['log_GDP_pc'] = np.log1p(df[target])

        variances = df[features].var()
        zero_var_feats = variances[variances <= 0].index.tolist()
        if zero_var_feats:
            print(f"Dropping zero-variance features: {zero_var_feats}")
            features = [f for f in features if f not in zero_var_feats]

        if len(features) > 1:
            corr_matrix = df[features].corr().abs()
            upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            to_drop = []
            for col in upper.columns:
                highly = upper.index[upper[col] > 0.98].tolist()

                for h in highly:

                    if h not in to_drop and col not in to_drop:
                        mean_corr_h = corr_matrix[h].mean()
                        mean_corr_col = corr_matrix[col].mean()
                        drop_candidate = h if mean_corr_h >= mean_corr_col else col
                        to_drop.append(drop_candidate)
            if to_drop:
                to_drop_unique = sorted(set(to_drop))
                print(f"Dropping highly collinear features (|corr|>0.98): {to_drop_unique}")
                features = [f for f in features if f not in to_drop_unique]
        if len(features) == 0:
            print("No features remain after cleaning.")
            return None

        reg_df = df[['Country', 'Year', 'log_GDP_pc'] + features].dropna()
        reg_df['Year'] = reg_df['Year'].astype(int)
        reg_df = reg_df.set_index(['Country', 'Year']).sort_index()
        y = reg_df['log_GDP_pc']
        X = reg_df[features]

        try:
            model = PanelOLS(y, X, entity_effects=True, time_effects=add_year_fe)
            res = model.fit(cov_type='clustered', cluster_entity=cluster_entity, cluster_time=False)
        except Exception as e:
            print(f"Initial PanelOLS failed (rank or other issue): {e}. Retrying with check_rank=False...")
            try:
                model = PanelOLS(y, X, entity_effects=True, time_effects=add_year_fe, check_rank=False)
                res = model.fit(cov_type='clustered', cluster_entity=cluster_entity, cluster_time=False)
            except Exception as e2:
                print(f"PanelOLS retry failed: {e2}")
                return None
        self.fe_results = res
        self.fe_features = features
        params = res.params.rename('coef')
        se = res.std_errors.rename('std_err') if hasattr(res, 'std_errors') else res.std_errors.rename('std_err')
        tstats = res.tstats.rename('t_stat') if hasattr(res, 'tstats') else res.tvalues.rename('t_stat')
        pvals = res.pvalues.rename('p_value')
        summary_df = pd.concat([params, se, tstats, pvals], axis=1)
        summary_df = summary_df.sort_values('p_value')
        print(f"Final feature set ({len(features)}): {features}")
        print("Top fixed-effects coefficients (by significance, log GDP per capita):")
        print(summary_df.head(12).round(5))
        sig = summary_df[summary_df['p_value'] < 0.05]
        print(f"\nSignificant predictors at 5%: {len(sig)} / {len(summary_df)}")
        return res

    # First-Difference Regression
    def runFirstDifferenceRegression(self, features=None, add_year_fe=True, cluster_entity=True):
        print("\n" + "="*60)
        print("FIRST-DIFFERENCE REGRESSION (Within-country changes)")
        print("="*60)
        if self.merged_data is None or len(self.merged_data) == 0:
            print("Data not prepared. Call prepareData() first.")
            return None
        target = 'GDP_per_capita'
        if features is None:
            exclude = {'GDP', 'Population', 'Year', target}
            features = [c for c in self.merged_data.select_dtypes(include=[np.number]).columns if c not in exclude]
        cols_needed = ['Country', 'Year', target] + features
        df = self.merged_data[cols_needed].dropna().copy()
        if df.empty or df['Country'].nunique() < 2:
            print("Insufficient data for first-difference regression after dropping NAs.")
            return None
        df['log_GDP_pc'] = np.log1p(df[target])

        invariant = []
        for f in features:
            v = df.groupby('Country')[f].var()
            if v.fillna(0).eq(0).all():
                invariant.append(f)
        if invariant:
            print(f"Dropping time-invariant features (no within-country variation): {invariant}")
            features = [f for f in features if f not in invariant]
        if len(features) == 0:
            print("No varying features remain for first-difference.")
            return None
        df['Year'] = df['Year'].astype(int)
        df = df.set_index(['Country', 'Year']).sort_index()
        y = df['log_GDP_pc']
        if len(features) > 1:
            corr_matrix = df[features].corr().abs()
            upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            to_drop = []
            for col in upper.columns:
                highly = upper.index[upper[col] > 0.98].tolist()
                for h in highly:
                    if h not in to_drop and col not in to_drop:
                        mean_corr_h = corr_matrix[h].mean()
                        mean_corr_col = corr_matrix[col].mean()
                        drop_candidate = h if mean_corr_h >= mean_corr_col else col
                        to_drop.append(drop_candidate)
            if to_drop:
                to_drop_unique = sorted(set(to_drop))
                print(f"Dropping highly collinear features for FD (|corr|>0.98): {to_drop_unique}")
                features = [f for f in features if f not in to_drop_unique]
        X = df[features]
        if add_year_fe:
            years = X.index.get_level_values('Year')
            year_dummies = pd.get_dummies(years, prefix='yr', drop_first=True)
            year_dummies.index = X.index
            X = pd.concat([X, year_dummies], axis=1)

        fd_model = None
        try:
            fd_model = FirstDifferenceOLS(y, X)
            res = fd_model.fit(cov_type='clustered', cluster_entity=cluster_entity, cluster_time=False)
        except Exception as e:
            print(f"FirstDifferenceOLS failed with clustered covariance ({e}); retrying with robust covariance...")
            try:
                if fd_model is None:
                    fd_model = FirstDifferenceOLS(y, X)
                res = fd_model.fit(cov_type='robust')
            except Exception as e2:
                print(f"FirstDifferenceOLS robust fit failed: {e2}")
                return None
        self.fd_results = res
        self.fd_features = features
        params = res.params.rename('coef')
        se = res.std_errors.rename('std_err') if hasattr(res, 'std_errors') else res.std_errors.rename('std_err')
        pvals = res.pvalues.rename('p_value')
        summary_df = pd.concat([params, se, pvals], axis=1)
        summary_df = summary_df.loc[[ix for ix in summary_df.index if not str(ix).startswith('yr_')]]
        summary_df = summary_df.sort_values('p_value')
        print(f"Final FD feature set ({len(self.fd_features)}): {self.fd_features}")
        print("Top first-difference coefficients (by significance, Δlog GDP per capita):")
        print(summary_df.head(12).round(5))
        sig = summary_df[summary_df['p_value'] < 0.05]
        print(f"\nSignificant Δ predictors at 5%: {len(sig)} / {len(summary_df)}")
        return res

    # Lagged Fixed-Effects Regression  (NOT COMPLETE) - ERRORS
    def runLaggedFixedEffects(self, features=None, lags=1, add_year_fe=True, cluster_entity=True):
        print("\n" + "="*60)
        print(f"LAGGED FIXED-EFFECTS REGRESSION (log GDPpc_t ~ X_(t-L)))")
        print("="*60)
        if self.merged_data is None or len(self.merged_data) == 0:
            print("Data not prepared. Call prepareData() first.")
            return None
        target = 'GDP_per_capita'

        if features is None:
            exclude = {'GDP', 'Population', 'Year', target}
            features = [c for c in self.merged_data.select_dtypes(include=[np.number]).columns if c not in exclude]
        df = self.merged_data[['Country', 'Year', target] + features].copy()
        if df.empty or df['Country'].nunique() < 2:
            print("Insufficient data for lagged FE regression.")
            return None

        df['log_GDP_pc'] = np.log1p(df[target])

        if isinstance(lags, int):
            lag_list = [lags]
        else:
            lag_list = sorted(set(int(l) for l in lags if int(l) >= 1))
        if not lag_list:
            print("No valid lags provided.")
            return None


        lagged_cols = {}
        df = df.sort_values(['Country', 'Year'])
        for L in lag_list:
            for f in features:
                lag_name = f"{f}_lag{L}"
                df[lag_name] = df.groupby('Country')[f].shift(L)
                lagged_cols.setdefault(f, []).append(lag_name)

        lag_features = [name for names in lagged_cols.values() for name in names]

        reg_df = df.dropna(subset=['log_GDP_pc'] + lag_features).copy()
        if reg_df.empty:
            print("No rows available after applying lag; try a smaller lag or ensure time coverage.")
            return None

        variances = reg_df[lag_features].var()
        zero_var = variances[variances <= 0].index.tolist()
        if zero_var:
            print(f"Dropping zero-variance lagged features: {zero_var}")
            lag_features = [f for f in lag_features if f not in zero_var]
        if len(lag_features) == 0:
            print("No lagged features remain after cleaning.")
            return None

        reg_df['Year'] = reg_df['Year'].astype(int)
        reg_df = reg_df.set_index(['Country', 'Year']).sort_index()
        y = reg_df['log_GDP_pc']
        X = reg_df[lag_features]

        try:
            model = PanelOLS(y, X, entity_effects=True, time_effects=add_year_fe)
            res = model.fit(cov_type='clustered', cluster_entity=cluster_entity, cluster_time=False, drop_absorbed=True)
        except Exception as e:
            print(f"Lagged PanelOLS failed: {e}. Retrying with check_rank=False...")
            try:
                model = PanelOLS(y, X, entity_effects=True, time_effects=add_year_fe, check_rank=False)
                res = model.fit(cov_type='clustered', cluster_entity=cluster_entity, cluster_time=False, drop_absorbed=True)
            except Exception as e2:
                print(f"Lagged PanelOLS retry failed: {e2}")
                return None
        self.lag_fe_results = res
        self.lag_fe_features = lag_features
        params = res.params.rename('coef')
        se = res.std_errors.rename('std_err') if hasattr(res, 'std_errors') else res.std_errors.rename('std_err')
        pvals = res.pvalues.rename('p_value')
        summary_df = pd.concat([params, se, pvals], axis=1).sort_values('p_value')
        print(f"Final lagged feature set ({len(self.lag_fe_features)}): {self.lag_fe_features[:20]}{'...' if len(self.lag_fe_features) > 20 else ''}")
        print("Top lagged FE coefficients (by significance, log GDP per capita):")
        print(summary_df.head(12).round(5))
        sig = summary_df[summary_df['p_value'] < 0.05]
        print(f"\nSignificant lagged predictors at 5%: {len(sig)} / {len(summary_df)}")
        return res

    # Lagged Difference Fixed-Effects Regression (NOT COMPLETE) - ERRORS
    def runLaggedDifferenceFE(self, features=None, add_year_fe=True, cluster_entity=True):
        print("\n" + "="*60)
        print("LAGGED DIFFERENCE FIXED-EFFECTS REGRESSION (log GDPpc_t ~ ΔX_{t-1})")
        print("="*60)
        if self.merged_data is None or len(self.merged_data) == 0:
            print("Data not prepared. Call prepareData() first.")
            return None
        target = 'GDP_per_capita'
        if features is None:
            exclude = {'GDP', 'Population', 'Year', target}
            features = [c for c in self.merged_data.select_dtypes(include=[np.number]).columns if c not in exclude]
        base = self.merged_data[['Country', 'Year', target] + features].copy()
        base = base.sort_values(['Country', 'Year'])
        base['log_GDP_pc'] = np.log1p(base[target])

        diff_features = []
        for f in features:
            lag1 = base.groupby('Country')[f].shift(1)
            lag2 = base.groupby('Country')[f].shift(2)
            diff_prev = lag1 - lag2
            name = f"{f}_diff_prev"
            base[name] = diff_prev
            diff_features.append(name)

        reg_df = base.dropna(subset=['log_GDP_pc'])

        variances = reg_df[diff_features].var()
        zero_var = variances[variances <= 0].index.tolist()
        if zero_var:
            print(f"Dropping zero-variance lag-diff features: {zero_var}")
            diff_features = [f for f in diff_features if f not in zero_var]

        sparse = [f for f in diff_features if reg_df[f].notna().sum() < 200]
        if sparse:
            print(f"Dropping sparse lag-diff features (<200 obs): {sparse}")
            diff_features = [f for f in diff_features if f not in sparse]
        if not diff_features:
            print("No lag-difference features available after pruning.")
            return None

        panel = reg_df[['Country', 'Year', 'log_GDP_pc'] + diff_features].dropna()
        if panel.empty:
            print("Panel empty after dropping missing lag differences.")
            return None
        panel['Year'] = panel['Year'].astype(int)
        panel = panel.set_index(['Country', 'Year']).sort_index()
        y = panel['log_GDP_pc']
        X = panel[diff_features]
        try:
            model = PanelOLS(y, X, entity_effects=True, time_effects=add_year_fe)
            res = model.fit(cov_type='clustered', cluster_entity=cluster_entity, cluster_time=False, drop_absorbed=True)
        except Exception as e:
            print(f"Lagged-diff PanelOLS failed: {e}. Retrying with check_rank=False...")
            try:
                model = PanelOLS(y, X, entity_effects=True, time_effects=add_year_fe, check_rank=False)
                res = model.fit(cov_type='clustered', cluster_entity=cluster_entity, cluster_time=False, drop_absorbed=True)
            except Exception as e2:
                print(f"Lagged-diff PanelOLS retry failed: {e2}")
                return None
        self.lag_diff_fe_results = res
        self.lag_diff_fe_features = diff_features
        params = res.params.rename('coef')
        se = res.std_errors.rename('std_err') if hasattr(res, 'std_errors') else res.std_errors.rename('std_err')
        pvals = res.pvalues.rename('p_value')
        summary_df = pd.concat([params, se, pvals], axis=1).sort_values('p_value')
        print(f"Final lag-diff feature set ({len(diff_features)}): {diff_features[:20]}{'...' if len(diff_features) > 20 else ''}")
        print("Top lagged-difference FE coefficients (by significance, log GDP per capita):")
        print(summary_df.head(12).round(5))
        sig = summary_df[summary_df['p_value'] < 0.05]
        print(f"\nSignificant lag-diff predictors at 5%: {len(sig)} / {len(summary_df)}")
        return res

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_folder = os.path.join(current_dir, "Data")
    
    analysis = GDPLongTermAnalysis(data_folder)
    correlations = analysis.runCompleteAnalysis(start_year=1960, end_year=2024) 
    
    return analysis, correlations

if __name__ == "__main__":
    analysis, correlations = main()
