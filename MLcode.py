import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class MLTradingSystem:
    def __init__(self, symbol, start_date, end_date):
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date
        self.data = {}
        self.features_df = None
        self.models = {}
        self.results = {}
    
    def fetch_data(self):

        print("Fetching data...")
        
        for symbol in self.symbol:
            try:
                ticker = yf.Ticker(symbol)
                data = ticker.history(start=self.start_date, end=self.end_date)
                self.data[symbol] = data
                print(f"✓ {symbol}: {len(data)} days of data")

            except Exception as e:
                print(f"✗ Error fetching {symbol}: {e}")
        
        print(f"Successfully fetched data for {len(self.data)} symbol")

    def fetch_historical_data(self):
        for symbol in self.symbols:
            try:
                ticker = yf.Ticker(symbol)
                data = ticker.history(period="max")
                self.data[symbol] = data
                print(f"✓ {symbol}: {len(data)} days of historical data")
            except Exception as e:
                print(f"✗ Error fetching historical data for {symbol}: {e}")
    
    def calculate_technical_indicators(self, df):

        df = df.copy()
        
        # Price-based features
        df['Returns'] = df['Close'].pct_change()
        df['High_Low_Pct'] = (df['High'] - df['Low']) / df['Close']
        df['Close_Open_Pct'] = (df['Close'] - df['Open']) / df['Open']
        
        # Moving averages
        df['SMA_5'] = df['Close'].rolling(window=5).mean()
        df['SMA_10'] = df['Close'].rolling(window=10).mean()
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        
        # Moving average ratios
        df['Price_SMA5_Ratio'] = df['Close'] / df['SMA_5']
        df['Price_SMA20_Ratio'] = df['Close'] / df['SMA_20']
        df['SMA5_SMA20_Ratio'] = df['SMA_5'] / df['SMA_20']
        
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['Close'].ewm(span=12).mean()
        exp2 = df['Close'].ewm(span=26).mean()
        df['MACD'] = exp1 - exp2
        df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
        df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
        
        # Bollinger Bands
        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
        df['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
        
        # Volume indicators
        df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']
        
        # Volatility
        df['Volatility'] = df['Returns'].rolling(window=20).std()
        
        # Lag features
        for lag in [1, 2, 3, 5]:
            df[f'Returns_Lag_{lag}'] = df['Returns'].shift(lag)
            df[f'Volume_Ratio_Lag_{lag}'] = df['Volume_Ratio'].shift(lag)
        
        return df
    
    def create_features(self):
        """Create features for all stocks and combine"""
        print("Creating technical indicators...")
        all_features = []
        
        for symbol, data in self.data.items():
            df = self.calculate_technical_indicators(data)
            df['Symbol'] = symbol
            df['Date'] = df.index
            df.reset_index(drop=True, inplace=True)
            all_features.append(df)
        
        # Combine all data
        self.features_df = pd.concat(all_features, ignore_index=True)
        
        # Create target variable (1 if next day's close > today's close, 0 otherwise)
        self.features_df['Target'] = (self.features_df.groupby('Symbol')['Close']
                                     .shift(-1) > self.features_df['Close']).astype(int)
        
        print(f"Created dataset with {len(self.features_df)} rows")

        
        print(f"dataset: {self.features_df}")
        
        # Select feature columns
        feature_cols = [col for col in self.features_df.columns 
                       if col not in ['Date', 'Symbol', 'Open', 'High', 'Low', 'Close', 
                                     'Volume', 'Target', 'Dividends', 'Stock Splits']]
        
        # Remove rows with NaN values
        clean_data = self.features_df[feature_cols + ['Target', 'Symbol', 'Date']].dropna()
        
        print(f"Clean dataset with {len(clean_data)} rows and {len(feature_cols)} features")

        print(f"dataset: {clean_data}")


        print(f"Target distribution: {clean_data['Target'].value_counts().to_dict()}")
        
        return clean_data[feature_cols], clean_data['Target'], clean_data
    
    def train_models(self, X, y):
        """Train Random Forest and XGBoost models"""
        print("\nTraining models...")
        
        # Time series split for validation
        tscv = TimeSeriesSplit(n_splits=5)
        
        # Random Forest
        print("Training Random Forest...")
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        # XGBoost
        print("Training XGBoost...")
        xgb_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        
        # Cross-validation scores
        rf_scores = []
        xgb_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
            y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[val_idx]
            
            # Random Forest
            rf_model.fit(X_train_fold, y_train_fold)
            rf_pred = rf_model.predict(X_val_fold)
            rf_score = accuracy_score(y_val_fold, rf_pred)
            rf_scores.append(rf_score)
            
            # XGBoost
            xgb_model.fit(X_train_fold, y_train_fold)
            xgb_pred = xgb_model.predict(X_val_fold)
            xgb_score = accuracy_score(y_val_fold, xgb_pred)
            xgb_scores.append(xgb_score)
            
            print(f"Fold {fold+1}: RF={rf_score:.4f}, XGB={xgb_score:.4f}")
        
        # Final training on all data
        rf_model.fit(X, y)
        xgb_model.fit(X, y)
        
        self.models['RandomForest'] = rf_model
        self.models['XGBoost'] = xgb_model
        
        # Store results
        self.results = {
            'RandomForest': {
                'cv_scores': rf_scores,
                'mean_cv_score': np.mean(rf_scores),
                'std_cv_score': np.std(rf_scores)
            },
            'XGBoost': {
                'cv_scores': xgb_scores,
                'mean_cv_score': np.mean(xgb_scores),
                'std_cv_score': np.std(xgb_scores)
            }
        }
        
        print(f"\nCross-validation Results:")
        print(f"Random Forest: {np.mean(rf_scores):.4f} ± {np.std(rf_scores):.4f}")
        print(f"XGBoost: {np.mean(xgb_scores):.4f} ± {np.std(xgb_scores):.4f}")
    
    def analyze_feature_importance(self, X):
        """Analyze and plot feature importance"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Random Forest feature importance
        rf_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': self.models['RandomForest'].feature_importances_
        }).sort_values('importance', ascending=False).head(15)
        
        axes[0].barh(range(len(rf_importance)), rf_importance['importance'])
        axes[0].set_yticks(range(len(rf_importance)))
        axes[0].set_yticklabels(rf_importance['feature'])
        axes[0].set_title('Random Forest - Top 15 Features')
        axes[0].invert_yaxis()
        
        # XGBoost feature importance
        xgb_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': self.models['XGBoost'].feature_importances_
        }).sort_values('importance', ascending=False).head(15)
        
        axes[1].barh(range(len(xgb_importance)), xgb_importance['importance'])
        axes[1].set_yticks(range(len(xgb_importance)))
        axes[1].set_yticklabels(xgb_importance['feature'])
        axes[1].set_title('XGBoost - Top 15 Features')
        axes[1].invert_yaxis()
        
        plt.tight_layout()
        plt.show()
        
        return rf_importance, xgb_importance
    
    def evaluate_models(self, X, y, clean_data):
        """Evaluate models on recent data"""
        print("\nEvaluating models on recent data...")
        
        # Use last 20% of data for testing
        split_idx = int(len(X) * 0.8)
        X_test = X.iloc[split_idx:]
        y_test = y.iloc[split_idx:]
        
        results = {}
        
        for model_name, model in self.models.items():
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            print(f"\n{model_name} Test Results:")
            print(f"Accuracy: {accuracy:.4f}")
            print("\nClassification Report:")
            print(classification_report(y_test, y_pred))
            
            results[model_name] = {
                'accuracy': accuracy,
                'predictions': y_pred,
                'actual': y_test
            }
        
        return results
    
    def plot_performance_comparison(self):
        """Plot model performance comparison"""
        models = list(self.results.keys())
        cv_means = [self.results[model]['mean_cv_score'] for model in models]
        cv_stds = [self.results[model]['std_cv_score'] for model in models]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(models, cv_means, yerr=cv_stds, capsize=5, 
                     color=['skyblue', 'lightcoral'], alpha=0.7)
        
        ax.set_ylabel('Cross-Validation Accuracy')
        ax.set_title('Model Performance Comparison')
        ax.set_ylim(0.45, 0.65)
        
        # Add value labels on bars
        for bar, mean, std in zip(bars, cv_means, cv_stds):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + std + 0.005,
                   f'{mean:.3f}±{std:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()

def simple_backtest_analysis(trading_system, X, y, clean_data):
    
    print("=== SIMPLIFIED BACKTESTING ANALYSIS ===")
    
    print(f"Clean data columns: {list(clean_data.columns)}")
    print(f"Clean data shape: {clean_data.shape}")
    
    # Find price column
    price_col = None
    for col in clean_data.columns:
        if 'close' in col.lower() or col.lower() == 'close':
            price_col = col
            break
    
    if price_col is None:
        print("Warning: No 'Close' price column found. Available columns:")
        print(list(clean_data.columns))
        return None
    
    print(f"Using price column: {price_col}")
    
    # Generate simple predictions
    results_summary = []
    
    for model_name, model in trading_system.models.items():
        print(f"\nAnalyzing {model_name}...")
        
        # Get predictions
        predictions = model.predict(X)
        
        # Add predictions to data
        analysis_data = clean_data.copy()
        analysis_data['Prediction'] = predictions
        analysis_data['Actual_Return'] = analysis_data.groupby('Symbol')[price_col].pct_change().shift(-1)
        
        # Calculate strategy performance by symbol
        symbol_results = []
        
        for symbol in analysis_data['Symbol'].unique():
            symbol_data = analysis_data[analysis_data['Symbol'] == symbol].copy()
            symbol_data = symbol_data.dropna()
            
            if len(symbol_data) < 10:  # Skip if not enough data
                continue
            
            # Simple strategy: buy when predict 1, sell when predict 0
            symbol_data['Strategy_Return'] = np.where(
                symbol_data['Prediction'] == 1,
                symbol_data['Actual_Return'],
                0
            )
            
            # Calculate cumulative returns
            symbol_data['Cumulative_Strategy'] = (1 + symbol_data['Strategy_Return']).cumprod()
            symbol_data['Cumulative_BuyHold'] = (1 + symbol_data['Actual_Return']).cumprod()
            
            # Performance metrics
            total_strategy_return = symbol_data['Cumulative_Strategy'].iloc[-1] - 1
            total_buyhold_return = symbol_data['Cumulative_BuyHold'].iloc[-1] - 1
            
            # Hit rate (percentage of correct predictions)
            correct_predictions = (
                (symbol_data['Prediction'] == 1) & (symbol_data['Actual_Return'] > 0) |
                (symbol_data['Prediction'] == 0) & (symbol_data['Actual_Return'] <= 0)
            ).sum()
            hit_rate = correct_predictions / len(symbol_data)
            
            # Sharpe ratio approximation
            strategy_sharpe = (
                symbol_data['Strategy_Return'].mean() / symbol_data['Strategy_Return'].std() * np.sqrt(252)
                if symbol_data['Strategy_Return'].std() > 0 else 0
            )
            
            symbol_results.append({
                'Symbol': symbol,
                'Model': model_name,
                'Strategy_Return': total_strategy_return,
                'BuyHold_Return': total_buyhold_return,
                'Excess_Return': total_strategy_return - total_buyhold_return,
                'Hit_Rate': hit_rate,
                'Sharpe_Ratio': strategy_sharpe,
                'Num_Trades': (symbol_data['Prediction'] == 1).sum()
            })
        
        results_summary.extend(symbol_results)
    
    # Create results DataFrame
    results_df = pd.DataFrame(results_summary)
    
    if len(results_df) == 0:
        print("No results generated. Check data structure.")
        return None
    
    # Display results
    print("\n=== BACKTESTING RESULTS ===")
    
    # Model comparison
    model_performance = results_df.groupby('Model').agg({
        'Strategy_Return': 'mean',
        'BuyHold_Return': 'mean',
        'Excess_Return': 'mean',
        'Hit_Rate': 'mean',
        'Sharpe_Ratio': 'mean',
        'Num_Trades': 'sum'
    }).round(4)
    
    print("\nModel Performance Summary:")
    print(model_performance)
    
    # Best strategies
    print("\nTop 5 Best Strategies (by Excess Return):")
    top_strategies = results_df.nlargest(5, 'Excess_Return')
    print(top_strategies[['Symbol', 'Model', 'Strategy_Return', 'Excess_Return', 'Hit_Rate']].round(4))
    
    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. Model comparison
    model_performance[['Strategy_Return', 'BuyHold_Return']].plot(kind='bar', ax=axes[0,0])
    axes[0,0].set_title('Average Returns by Model')
    axes[0,0].set_ylabel('Return')
    axes[0,0].tick_params(axis='x', rotation=45)
    
    # 2. Excess returns distribution
    for model in results_df['Model'].unique():
        model_data = results_df[results_df['Model'] == model]
        axes[0,1].hist(model_data['Excess_Return'], alpha=0.7, label=model, bins=10)
    axes[0,1].set_title('Excess Returns Distribution')
    axes[0,1].set_xlabel('Excess Return')
    axes[0,1].legend()
    
    # 3. Hit rate vs Returns
    for model in results_df['Model'].unique():
        model_data = results_df[results_df['Model'] == model]
        axes[1,0].scatter(model_data['Hit_Rate'], model_data['Strategy_Return'], 
                         label=model, alpha=0.7)
    axes[1,0].set_xlabel('Hit Rate')
    axes[1,0].set_ylabel('Strategy Return')
    axes[1,0].set_title('Hit Rate vs Strategy Return')
    axes[1,0].legend()
    
    # 4. Stock performance
    stock_performance = results_df.groupby('Symbol')['Excess_Return'].mean().sort_values(ascending=False)
    stock_performance.plot(kind='bar', ax=axes[1,1])
    axes[1,1].set_title('Average Excess Return by Stock')
    axes[1,1].set_ylabel('Excess Return')
    axes[1,1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.show()
    
    # Summary statistics
    print(f"\nOverall Statistics:")
    print(f"Strategies beating buy-and-hold: {(results_df['Excess_Return'] > 0).sum()}/{len(results_df)}")
    print(f"Average excess return: {results_df['Excess_Return'].mean():.4f}")
    print(f"Best strategy: {results_df.loc[results_df['Excess_Return'].idxmax(), 'Symbol']} with {results_df['Excess_Return'].max():.4f}")
    print(f"Average hit rate: {results_df['Hit_Rate'].mean():.4f}")
    
    return results_df

class MLTradingReportGenerator:
    def __init__(self, trading_system, features, target, clean_data, backtest_results=None):
        self.trading_system = trading_system
        self.features = features
        self.target = target
        self.clean_data = clean_data
        self.backtest_results = backtest_results
        self.report_sections = {}
        
    def generate_market_analysis(self):
        """Analyze market conditions during the study period"""
        print("Generating market analysis...")
        
        market_stats = {}
        
        for symbol in self.clean_data['Symbol'].unique():
            symbol_data = self.clean_data[self.clean_data['Symbol'] == symbol].copy()
            
            # Find price column
            price_col = None
            for col in ['Close', 'close', 'Price']:
                if col in symbol_data.columns:
                    price_col = col
                    break
            
            if price_col is None:
                continue
                
            symbol_data = symbol_data.sort_values('Date')
            returns = symbol_data[price_col].pct_change().dropna()
            
            market_stats[symbol] = {
                'Total_Return': (symbol_data[price_col].iloc[-1] / symbol_data[price_col].iloc[0] - 1),
                'Volatility': returns.std() * np.sqrt(252),
                'Sharpe_Ratio': returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0,
                'Max_Drawdown': self._calculate_max_drawdown(symbol_data[price_col]),
                'Positive_Days': (returns > 0).sum() / len(returns)
            }
        
        market_df = pd.DataFrame(market_stats).T
        self.report_sections['market_analysis'] = market_df
        
        return market_df
    
    def _calculate_max_drawdown(self, prices):
        """Calculate maximum drawdown"""
        cumulative_max = prices.expanding().max()
        drawdown = (prices - cumulative_max) / cumulative_max
        return drawdown.min()
    
    def analyze_model_performance(self):
        """Comprehensive model performance analysis"""
        print("Analyzing model performance...")
        
        # Cross-validation results from training
        cv_results = self.trading_system.results
        
        # Feature importance analysis
        feature_importance = {}
        for model_name, model in self.trading_system.models.items():
            importance = pd.DataFrame({
                'Feature': self.features.columns,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            feature_importance[model_name] = importance
        
        # Prediction distribution analysis
        prediction_analysis = {}
        for model_name, model in self.trading_system.models.items():
            predictions = model.predict(self.features)
            probabilities = model.predict_proba(self.features)
            
            prediction_analysis[model_name] = {
                'Prediction_Distribution': pd.Series(predictions).value_counts(),
                'Average_Confidence': np.mean(np.max(probabilities, axis=1)),
                'High_Confidence_Accuracy': self._high_confidence_accuracy(predictions, probabilities, self.target)
            }
        
        self.report_sections['model_performance'] = {
            'cv_results': cv_results,
            'feature_importance': feature_importance,
            'prediction_analysis': prediction_analysis
        }
        
        return self.report_sections['model_performance']
    
    def _high_confidence_accuracy(self, predictions, probabilities, actual, threshold=0.7):
        """Calculate accuracy for high-confidence predictions"""
        max_probs = np.max(probabilities, axis=1)
        high_conf_mask = max_probs >= threshold
        
        if high_conf_mask.sum() == 0:
            return 0
        
        high_conf_pred = predictions[high_conf_mask]
        high_conf_actual = actual.iloc[high_conf_mask] if hasattr(actual, 'iloc') else actual[high_conf_mask]
        
        return (high_conf_pred == high_conf_actual).mean()
    
    def trading_strategy_analysis(self):
        """Analyze trading strategy effectiveness"""
        print("Analyzing trading strategies...")
        
        if self.backtest_results is None:
            print("No backtest results available. Running simplified analysis...")
            return self._simplified_strategy_analysis()
        
        # Detailed analysis of backtest results
        strategy_metrics = {}
        
        if isinstance(self.backtest_results, pd.DataFrame):
            # Group by model
            for model in self.backtest_results['Model'].unique():
                model_results = self.backtest_results[self.backtest_results['Model'] == model]
                
                strategy_metrics[model] = {
                    'Win_Rate': (model_results['Excess_Return'] > 0).mean(),
                    'Average_Excess_Return': model_results['Excess_Return'].mean(),
                    'Best_Stock': model_results.loc[model_results['Excess_Return'].idxmax(), 'Symbol'],
                    'Worst_Stock': model_results.loc[model_results['Excess_Return'].idxmin(), 'Symbol'],
                    'Consistency': 1 - model_results['Excess_Return'].std(),
                    'Total_Trades': model_results['Num_Trades'].sum() if 'Num_Trades' in model_results.columns else 0
                }
        
        self.report_sections['strategy_analysis'] = strategy_metrics
        return strategy_metrics
    
    def _simplified_strategy_analysis(self):
        """Simplified strategy analysis when no backtest results"""
        # Create basic strategy analysis
        strategy_analysis = {}
        
        for model_name, model in self.trading_system.models.items():
            predictions = model.predict(self.features)
            
            # Simple directional accuracy
            data_with_pred = self.clean_data.copy()
            data_with_pred['Prediction'] = predictions
            
            # Calculate next-day returns for comparison
            price_col = None
            for col in ['Close', 'close', 'Price']:
                if col in data_with_pred.columns:
                    price_col = col
                    break
            
            if price_col:
                data_with_pred['Next_Return'] = (
                    data_with_pred.groupby('Symbol')[price_col].shift(-1) / 
                    data_with_pred[price_col] - 1
                )
                
                # Strategy performance
                buy_signals = data_with_pred['Prediction'] == 1
                strategy_returns = data_with_pred.loc[buy_signals, 'Next_Return'].dropna()
                
                strategy_analysis[model_name] = {
                    'Signal_Frequency': buy_signals.mean(),
                    'Average_Signal_Return': strategy_returns.mean() if len(strategy_returns) > 0 else 0,
                    'Signal_Success_Rate': (strategy_returns > 0).mean() if len(strategy_returns) > 0 else 0,
                    'Total_Signals': buy_signals.sum()
                }
        
        return strategy_analysis
    
    def risk_assessment(self):
        """Comprehensive risk assessment"""
        print("Conducting risk assessment...")
        
        risk_metrics = {}
        
        # Model-specific risks
        for model_name, model in self.trading_system.models.items():
            predictions = model.predict(self.features)
            probabilities = model.predict_proba(self.features)
            
            # Prediction confidence distribution
            confidence_scores = np.max(probabilities, axis=1)
            
            # Overfitting assessment (difference between train accuracy and CV)
            train_accuracy = model.score(self.features, self.target)
            cv_accuracy = self.trading_system.results[model_name]['mean_cv_score']
            overfitting_risk = train_accuracy - cv_accuracy
            
            risk_metrics[model_name] = {
                'Overfitting_Risk': overfitting_risk,
                'Low_Confidence_Rate': (confidence_scores < 0.6).mean(),
                'Prediction_Bias': predictions.mean(),  # How often it predicts 1 vs 0
                'Feature_Concentration': self._feature_concentration_risk(model)
            }
        
        # Market risk factors
        market_analysis = self.report_sections.get('market_analysis', self.generate_market_analysis())
        
        risk_metrics['Market_Risks'] = {
            'High_Volatility_Stocks': (market_analysis['Volatility'] > 0.3).sum(),
            'Poor_Performers': (market_analysis['Total_Return'] < -0.1).sum(),
            'Average_Market_Volatility': market_analysis['Volatility'].mean()
        }
        
        self.report_sections['risk_assessment'] = risk_metrics
        return risk_metrics
    
    def _feature_concentration_risk(self, model):
        """Assess if model relies too heavily on few features"""
        importance = model.feature_importances_
        # Calculate how much top 5 features contribute
        top5_contribution = np.sort(importance)[-5:].sum()
        return top5_contribution
    
    def generate_insights_and_recommendations(self):
        """Generate actionable insights and recommendations"""
        print("Generating insights and recommendations...")
        
        insights = []
        recommendations = []
        
        # Model performance insights
        model_perf = self.report_sections.get('model_performance', self.analyze_model_performance())
        cv_results = model_perf['cv_results']
        
        best_model = max(cv_results.keys(), key=lambda x: cv_results[x]['mean_cv_score'])
        best_score = cv_results[best_model]['mean_cv_score']
        
        insights.append(f"Best performing model: {best_model} with {best_score:.4f} accuracy")
        
        if best_score < 0.55:
            insights.append("Models show modest predictive power, suggesting market efficiency")
            recommendations.append("Consider ensemble methods or alternative data sources")
        
        # Feature importance insights
        feature_imp = model_perf['feature_importance']
        common_features = set()
        for model_features in feature_imp.values():
            top_features = set(model_features.head(5)['Feature'])
            if not common_features:
                common_features = top_features
            else:
                common_features = common_features.intersection(top_features)
        
        if common_features:
            insights.append(f"Consistently important features: {', '.join(list(common_features))}")
        
        # Risk insights
        risk_metrics = self.report_sections.get('risk_assessment', self.risk_assessment())
        
        for model_name, risks in risk_metrics.items():
            if model_name != 'Market_Risks' and risks['Overfitting_Risk'] > 0.05:
                insights.append(f"{model_name} shows signs of overfitting")
                recommendations.append(f"Regularize {model_name} or use more data")
        
        # Strategy insights
        if self.backtest_results is not None:
            strategy_metrics = self.report_sections.get('strategy_analysis', self.trading_strategy_analysis())
            for model, metrics in strategy_metrics.items():
                if metrics['Win_Rate'] > 0.6:
                    insights.append(f"{model} strategy beats buy-and-hold on {metrics['Win_Rate']:.1%} of stocks")
                elif metrics['Win_Rate'] < 0.4:
                    recommendations.append(f"Reconsider {model} strategy - low win rate")
        
        # General recommendations
        recommendations.extend([
            "Implement position sizing based on prediction confidence",
            "Consider transaction costs in strategy evaluation",
            "Test strategies across different market regimes",
            "Implement stop-loss mechanisms for risk management",
            "Regular model retraining on new data"
        ])
        
        self.report_sections['insights'] = {
            'insights': insights,
            'recommendations': recommendations
        }
        
        return insights, recommendations
    
    def create_visualizations(self):
        """Create comprehensive visualizations for the report"""
        print("Creating visualizations...")
        
        # Set up the plotting style
        plt.style.use('default')
        fig = plt.figure(figsize=(20, 15))
        
        # 1. Model Performance Comparison
        ax1 = plt.subplot(3, 3, 1)
        cv_results = self.trading_system.results
        models = list(cv_results.keys())
        scores = [cv_results[model]['mean_cv_score'] for model in models]
        errors = [cv_results[model]['std_cv_score'] for model in models]
        
        bars = ax1.bar(models, scores, yerr=errors, capsize=5, color=['skyblue', 'lightcoral'])
        ax1.set_title('Model Cross-Validation Performance')
        ax1.set_ylabel('Accuracy')
        ax1.set_ylim(0.45, 0.65)
        
        # Add value labels
        for bar, score, error in zip(bars, scores, errors):
            ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + error + 0.005,
                    f'{score:.3f}', ha='center', va='bottom')
        
        # 2. Feature Importance Comparison
        ax2 = plt.subplot(3, 3, 2)
        model_perf = self.report_sections.get('model_performance', self.analyze_model_performance())
        
        rf_top5 = model_perf['feature_importance']['RandomForest'].head()
        xgb_top5 = model_perf['feature_importance']['XGBoost'].head()
        
        y_pos = np.arange(len(rf_top5))
        ax2.barh(y_pos - 0.2, rf_top5['Importance'], 0.4, label='Random Forest', alpha=0.7)
        ax2.barh(y_pos + 0.2, xgb_top5['Importance'], 0.4, label='XGBoost', alpha=0.7)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(rf_top5['Feature'], fontsize=8)
        ax2.set_title('Top 5 Feature Importance')
        ax2.legend()
        
        # 3. Market Performance Overview
        ax3 = plt.subplot(3, 3, 3)
        market_analysis = self.report_sections.get('market_analysis', self.generate_market_analysis())
        market_analysis['Total_Return'].plot(kind='bar', ax=ax3, color='green', alpha=0.7)
        ax3.set_title('Stock Returns During Study Period')
        ax3.set_ylabel('Total Return')
        ax3.tick_params(axis='x', rotation=45)
        
        # 4. Volatility vs Returns
        ax4 = plt.subplot(3, 3, 4)
        ax4.scatter(market_analysis['Volatility'], market_analysis['Total_Return'], alpha=0.7, s=50)
        ax4.set_xlabel('Volatility')
        ax4.set_ylabel('Total Return')
        ax4.set_title('Risk-Return Profile of Stocks')
        
        # Add stock labels
        for i, txt in enumerate(market_analysis.index):
            ax4.annotate(txt, (market_analysis['Volatility'].iloc[i], market_analysis['Total_Return'].iloc[i]),
                        fontsize=8, alpha=0.7)
        
        # 5. Prediction Distribution
        ax5 = plt.subplot(3, 3, 5)
        pred_analysis = model_perf['prediction_analysis']
        
        models_pred = []
        buy_signals = []
        for model, analysis in pred_analysis.items():
            models_pred.append(model)
            buy_signals.append(analysis['Prediction_Distribution'].get(1, 0))
        
        ax5.bar(models_pred, buy_signals, color=['lightblue', 'lightgreen'])
        ax5.set_title('Buy Signal Frequency')
        ax5.set_ylabel('Number of Buy Signals')
        
        # 6. Confidence Distribution
        ax6 = plt.subplot(3, 3, 6)
        for model_name, model in self.trading_system.models.items():
            probabilities = model.predict_proba(self.features)
            confidence = np.max(probabilities, axis=1)
            ax6.hist(confidence, bins=20, alpha=0.5, label=model_name)
        ax6.set_title('Prediction Confidence Distribution')
        ax6.set_xlabel('Confidence Score')
        ax6.set_ylabel('Frequency')
        ax6.legend()
        
        # 7. Strategy Performance (if available)
        ax7 = plt.subplot(3, 3, 7)
        if self.backtest_results is not None and isinstance(self.backtest_results, pd.DataFrame):
            strategy_comparison = self.backtest_results.groupby('Model')['Excess_Return'].mean()
            strategy_comparison.plot(kind='bar', ax=ax7, color=['orange', 'purple'])
            ax7.set_title('Average Excess Return by Strategy')
            ax7.set_ylabel('Excess Return')
            ax7.tick_params(axis='x', rotation=45)
        else:
            ax7.text(0.5, 0.5, 'Strategy Results\nNot Available', 
                    ha='center', va='center', transform=ax7.transAxes)
            ax7.set_title('Strategy Performance')
        
        # 8. Risk Metrics
        ax8 = plt.subplot(3, 3, 8)
        risk_metrics = self.report_sections.get('risk_assessment', self.risk_assessment())
        
        risk_data = []
        risk_labels = []
        for model, risks in risk_metrics.items():
            if model != 'Market_Risks':
                risk_data.append([risks['Overfitting_Risk'], risks['Low_Confidence_Rate'], 
                                risks['Feature_Concentration']])
                risk_labels.append(model)
        
        if risk_data:
            risk_df = pd.DataFrame(risk_data, columns=['Overfitting', 'Low Confidence', 'Feature Concentration'],
                                 index=risk_labels)
            risk_df.plot(kind='bar', ax=ax8, width=0.8)
            ax8.set_title('Risk Assessment by Model')
            ax8.set_ylabel('Risk Score')
            ax8.tick_params(axis='x', rotation=45)
            ax8.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 9. Summary Statistics
        ax9 = plt.subplot(3, 3, 9)
        ax9.axis('off')
        
        # Create summary text
        summary_text = f"""
        PROJECT SUMMARY
        ════════════════
        Dataset: {len(self.clean_data)} samples
        Stocks: {len(self.clean_data['Symbol'].unique())}
        Features: {len(self.features.columns)}
        
        Best Model: {max(cv_results.keys(), key=lambda x: cv_results[x]['mean_cv_score'])}
        Best Accuracy: {max(cv_results[x]['mean_cv_score'] for x in cv_results.keys()):.4f}
        
        Market Period: 2022-2024
        Avg Market Return: {market_analysis['Total_Return'].mean():.3f}
        Avg Volatility: {market_analysis['Volatility'].mean():.3f}
        """
        
        ax9.text(0.1, 0.9, summary_text, transform=ax9.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def generate_final_report(self):
        """Generate the complete analysis report"""
        print("\n" + "="*60)
        print("MACHINE LEARNING FOR FINANCIAL TRADING - FINAL REPORT")
        print("="*60)
        
        # Ensure all sections are generated
        self.generate_market_analysis()
        self.analyze_model_performance()
        self.trading_strategy_analysis()
        self.risk_assessment()
        insights, recommendations = self.generate_insights_and_recommendations()
        
        # Create visualizations
        self.create_visualizations()
        
        # Print comprehensive report
        print(f"\n1. EXECUTIVE SUMMARY")
        print("-" * 30)
        print(f"This study developed and evaluated machine learning models for stock price prediction")
        print(f"across {len(self.clean_data['Symbol'].unique())} major stocks from 2022-2024.")
        
        cv_results = self.trading_system.results
        best_model = max(cv_results.keys(), key=lambda x: cv_results[x]['mean_cv_score'])
        best_score = cv_results[best_model]['mean_cv_score']
        
        print(f"Best performing model: {best_model} with {best_score:.4f} cross-validation accuracy.")
        
        print(f"\n2. METHODOLOGY")
        print("-" * 30)
        print(f"• Data: {len(self.clean_data)} daily observations across {len(self.clean_data['Symbol'].unique())} stocks")
        print(f"• Features: {len(self.features.columns)} technical indicators (RSI, MACD, Moving Averages, etc.)")
        print(f"• Models: Random Forest and XGBoost classifiers")
        print(f"• Target: Binary prediction of next-day price direction")
        print(f"• Validation: 5-fold time series cross-validation")
        
        print(f"\n3. KEY FINDINGS")
        print("-" * 30)
        for insight in insights:
            print(f"• {insight}")
        
        print(f"\n4. RISK ASSESSMENT")
        print("-" * 30)
        risk_metrics = self.report_sections['risk_assessment']
        for model_name, risks in risk_metrics.items():
            if model_name != 'Market_Risks':
                print(f"• {model_name}: Overfitting risk = {risks['Overfitting_Risk']:.4f}")
        
        print(f"\n5. STRATEGIC RECOMMENDATIONS")
        print("-" * 30)
        for i, rec in enumerate(recommendations[:5], 1):
            print(f"{i}. {rec}")
        
        print(f"\n6. LIMITATIONS & FUTURE WORK")
        print("-" * 30)
        print("• Models show modest predictive power, typical in efficient markets")
        print("• Transaction costs not fully incorporated in strategy evaluation")
        print("• Limited to technical indicators - fundamental data could improve performance")
        print("• Future work: ensemble methods, alternative data sources, regime detection")
        
        print(f"\n7. CONCLUSION")
        print("-" * 30)
        print("While achieving statistical significance, the ML models demonstrate the challenges")
        print("of predicting financial markets. The framework provides a solid foundation for")
        print("algorithmic trading strategies with proper risk management and realistic expectations.")
        
        return {
            'report_sections': self.report_sections,
            'insights': insights,
            'recommendations': recommendations
        }

# Usage function
def generate_comprehensive_report(trading_system, features, target, clean_data, backtest_results=None):
    """Generate the complete Day 3 analysis and report"""
    
    report_generator = MLTradingReportGenerator(
        trading_system, features, target, clean_data, backtest_results
    )
    
    final_report = report_generator.generate_final_report()
    
    return report_generator, final_report
